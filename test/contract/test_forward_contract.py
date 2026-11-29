"""Contract tests: Liger's patched causal-LM forwards must behave like the transformers forwards they replace.

Each Liger ``lce_forward`` replaces a model's entire ``forward``, so it has to track transformers' input and
output contract: kwarg names, output dataclass fields, the ``return_dict=False`` tuple layout, and the cache
handed back to ``generate``. These tests build every mini model from the fp32 convergence suites on CPU,
record the unpatched transformers results, patch *only* the forward (no Triton kernel runs in eval mode
without labels), and require identical results on the same weights.

They need no GPU and are meant to run against the oldest supported, the latest, and the main branch of
transformers (see ``.github/workflows/cpu-contract.yml``) so upstream contract changes surface before users
hit them. Run with ``make test-contract``.
"""

import copy
import gc
import inspect
import sys

import pytest
import torch

from torch.utils.data import DataLoader
from transformers.utils import ModelOutput

from test.convergence.fp32 import test_mini_models as text_suite
from test.convergence.fp32 import test_mini_models_multimodal as multimodal_suite
from test.utils import multimodal_collate_fn

SUITES = {"text": text_suite, "multimodal": multimodal_suite}
CHECKS = ("return_dict", "tuple", "generate")
# Kernel flags a patch function may forward through ``**kwargs`` to a sub-model's patch function.
KERNEL_FLAGS = ("rope", "rms_norm", "layer_norm", "swiglu", "geglu", "cross_entropy")

# Pre-existing gaps these tests surfaced, keyed by case id. Non-strict xfails keep new breakage visible while
# letting a fixed case pass; delete the entry once its forward is fixed.
_QWEN_VL_IMAGE = "forward does not pass through `image_outputs` (transformers>=5.24), dropping it from dict and tuple"
_TUPLE_BASE = "forward passes return_dict=False to the base model, then reads `.last_hidden_state` from a tuple"
_PALIGEMMA = "forward still relies on transformers 4.x PaliGemma internals (`_update_causal_mask`)"
_MLLAMA = "apply_liger_kernel_to_mllama(model=MllamaForConditionalGeneration) installs the MllamaForCausalLM forward"
_LLAMA4 = "apply_liger_kernel_to_llama4 only patches Llama4ForCausalLM.forward, never Llama4ForConditionalGeneration"
_GLM4V = "forward does not return `rope_deltas`, which older transformers include in the output"
KNOWN_ISSUES = {
    "text-mini_deepseek_v4": ({"tuple"}, _TUPLE_BASE),
    "text-mini_gpt_oss": ({"tuple"}, _TUPLE_BASE),
    "text-mini_glm4v": ({"return_dict"}, _GLM4V),
    "multimodal-mini_mllama": (set(CHECKS), _MLLAMA),
    "image-mini_mllama": (set(CHECKS), _MLLAMA),
    "multimodal-mini_llama4": (set(CHECKS), _LLAMA4),
    "image-mini_llama4": (set(CHECKS), _LLAMA4),
    **{
        f"{kind}-{name}": (set(CHECKS), _PALIGEMMA)
        for kind in ("multimodal", "image")
        for name in ("mini_paligemma", "mini_paligemma2")
    },
    **{
        f"image-{name}": ({"return_dict", "tuple"}, _QWEN_VL_IMAGE)
        for name in (
            "mini_qwen2_vl",
            "mini_qwen2_5_vl",
            "mini_qwen3_vl",
            "mini_qwen3_vl_moe",
            "mini_qwen3_5",
            "mini_qwen3_5_moe",
        )
    },
}


def _params(cases):
    params = []
    for case_id, values in cases:
        for check in CHECKS:
            checks, reason = KNOWN_ISSUES.get(case_id, ((), ""))
            marks = [pytest.mark.xfail(reason=reason, strict=False)] if check in checks else []
            params.append(pytest.param(*values, check, id=f"{case_id}-{check}", marks=marks))
    return params


TEXT_INPUT_PARAMS = _params(
    (f"{suite}-{name}", (suite, name)) for suite, module in SUITES.items() for name in sorted(module.MINI_MODEL_SETUPS)
)
IMAGE_INPUT_PARAMS = _params((f"image-{name}", (name,)) for name in sorted(multimodal_suite.MINI_MODEL_SETUPS))


@pytest.fixture(autouse=True)
def _release_models():
    yield
    # A patched instance references itself through its bound forward; collect it before the next model is built.
    gc.collect()


def _build_model(setup):
    model = setup.model_class(copy.deepcopy(setup.mini_model_config))
    return model.to(device="cpu", dtype=torch.float32).eval()


def _patch_fn(setup):
    patch_fn = setup.liger_kernel_patch_func
    patch_name = getattr(patch_fn, "__name__", None) or getattr(patch_fn, "func", patch_fn).__name__
    if "fused_linear_cross_entropy" not in inspect.signature(patch_fn).parameters:
        pytest.skip(f"{patch_name} does not replace the forward")
    return patch_fn, patch_name


def _patch_forward_only(setup, model, monkeypatch):
    """Apply only Liger's fused-linear-cross-entropy forward to ``model``, leaving every kernel module unpatched."""
    patch_fn, patch_name = _patch_fn(setup)
    params = inspect.signature(patch_fn).parameters

    # Some patch functions replace the forward on the class even when given an instance; restore it afterwards.
    modeling = sys.modules[type(model).__module__]
    for value in list(vars(modeling).values()):
        if isinstance(value, type) and "forward" in vars(value):
            monkeypatch.setattr(value, "forward", vars(value)["forward"])

    kwargs = {name: False for name, param in params.items() if isinstance(param.default, bool)}
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()):
        kwargs.update(dict.fromkeys(KERNEL_FLAGS, False))
    kwargs.update(fused_linear_cross_entropy=True, model=model)
    try:
        patch_fn(**kwargs)
    except NotImplementedError as e:
        pytest.skip(f"{patch_name} does not support fused linear cross entropy: {e}")

    forward = getattr(model.forward, "__func__", model.forward)
    assert forward.__module__.startswith("liger_kernel."), (
        f"{patch_name} did not replace {type(model).__name__}.forward; the comparison would be vacuous"
    )


def _special_token_ids(config):
    ids = set()

    def visit(node):
        if isinstance(node, dict):
            for key, value in node.items():
                is_token_key = isinstance(key, str) and "token" in key
                if is_token_key and isinstance(value, int):
                    ids.add(value)
                elif is_token_key and isinstance(value, (list, tuple)):
                    ids.update(v for v in value if isinstance(v, int))
                else:
                    visit(value)

    visit(config.to_dict())
    return ids


def _text_batch(config, seq_len=8):
    """Random ids that avoid special tokens, so multimodal models treat the batch as text-only."""
    special = _special_token_ids(config)
    candidates = torch.tensor([i for i in range(config.get_text_config().vocab_size) if i not in special])
    generator = torch.Generator().manual_seed(0)
    input_ids = candidates[torch.randint(len(candidates), (1, seq_len), generator=generator)]
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}


def _image_batch(model_name):
    try:
        dataset = multimodal_suite.create_multimodal_dataset(model_name)
        batch = next(iter(DataLoader(dataset, batch_size=1, collate_fn=multimodal_collate_fn)))
    except ImportError as e:
        pytest.skip(f"processor dependencies unavailable: {e}")
    except ValueError as e:
        if "Processor not available" not in str(e):
            raise
        pytest.skip(f"no processor in the multimodal convergence suite: {e}")
    batch = dict(batch)
    # Without labels the eval forward takes the logits path on both sides, so no kernel runs.
    batch.pop("labels", None)
    batch.pop("shift_labels", None)
    return batch


@torch.no_grad()
def _run(model, batch, check):
    if check == "return_dict":
        return model(**batch, use_cache=True, return_dict=True)
    if check == "tuple":
        return model(**batch, use_cache=True, return_dict=False)
    return model.generate(**batch, max_new_tokens=3, do_sample=False)


def _assert_same(actual, expected, path):
    if isinstance(expected, ModelOutput):
        assert isinstance(actual, ModelOutput), f"{path}: expected a ModelOutput, got {type(actual).__name__}"
        missing = sorted(set(expected.keys()) - set(actual.keys()))
        assert not missing, f"{path}: Liger output lacks fields returned by transformers: {missing}"
        for key in expected.keys():
            _assert_same(actual[key], expected[key], f"{path}.{key}")
        return

    assert type(actual) is type(expected), f"{path}: {type(actual).__name__} != {type(expected).__name__}"
    if isinstance(expected, torch.Tensor):
        # Token ids and other integer outputs must match exactly; only floating-point values get a tolerance.
        tol = 1e-4 if expected.is_floating_point() else 0
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol, msg=lambda m: f"{path}: {m}")
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), f"{path}: length {len(actual)} != {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            _assert_same(a, e, f"{path}[{i}]")
    elif hasattr(expected, "get_seq_length"):
        assert actual.get_seq_length() == expected.get_seq_length(), f"{path}: cache length differs"


def _check_against_transformers(setup, batch, check, monkeypatch):
    try:
        model = _build_model(setup)
        expected = _run(model, batch, check)
    except Exception as e:  # noqa: BLE001 - the reference itself is out of scope for this test
        pytest.skip(f"transformers reference failed on CPU: {type(e).__name__}: {e}")

    _patch_forward_only(setup, model, monkeypatch)
    actual = _run(model, batch, check)
    _assert_same(actual, expected, check)


@pytest.mark.parametrize("suite, model_name, check", TEXT_INPUT_PARAMS)
def test_text_inputs_match_transformers(suite, model_name, check, monkeypatch):
    setup = SUITES[suite].MINI_MODEL_SETUPS[model_name]
    _patch_fn(setup)
    batch = _text_batch(setup.mini_model_config)
    _check_against_transformers(setup, batch, check, monkeypatch)


@pytest.mark.parametrize("model_name, check", IMAGE_INPUT_PARAMS)
def test_image_inputs_match_transformers(model_name, check, monkeypatch):
    setup = multimodal_suite.MINI_MODEL_SETUPS[model_name]
    _patch_fn(setup)
    batch = _image_batch(model_name)
    _check_against_transformers(setup, batch, check, monkeypatch)
