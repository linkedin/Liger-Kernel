"""Forward-level tests for the Qwen4 / Qwen4-MoE Liger forwards.

Each case runs the native model first, then a copy patched with
`apply_liger_kernel_to_qwen4_moe(model=...)`, and compares the loss and gradients.
Qwen4 (dense) shares the lm_head path (`_causal_lm_loss`) with Qwen4-MoE.
"""

import copy

import pytest
import torch

from liger_kernel.transformers import apply_liger_kernel_to_qwen4_moe
from liger_kernel.utils import infer_device
from liger_kernel.utils import is_peft_available

try:
    from transformers.models.qwen4_moe import modeling_qwen4_moe
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig

    QWEN4_MOE_AVAILABLE = True
except ImportError:
    QWEN4_MOE_AVAILABLE = False

device = infer_device()

pytestmark = [
    pytest.mark.skipif(not QWEN4_MOE_AVAILABLE, reason="Qwen4-MoE not available in this version of transformers"),
    pytest.mark.skipif(device != "cuda", reason="needs a CUDA GPU"),
]


@pytest.fixture(autouse=True)
def revert_patches():
    # Restore the module's attributes rather than reloading it: transformers' output capture keeps the classes it
    # saw first, so a reloaded module's models stop recording router logits.
    saved = dict(vars(modeling_qwen4_moe))
    yield
    vars(modeling_qwen4_moe).update(saved)


def _text_config(**overrides):
    config = dict(
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        num_experts_per_tok=2,
        num_experts=8,
        output_router_logits=True,
        router_aux_loss_coef=0.5,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        heads_per_ngram=2,
        ngram_vocab_size_base=512,
        split_ngram_parts=1,
        vocab_size=1024,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        hidden_act="silu",
        use_cache=False,
        tie_word_embeddings=False,
        head_dim=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        hc_count=4,
        hc_lowrank=16,
        indexer_n_heads=2,
        indexer_head_dim=64,
        indexer_budget=64,
        indexer_compress_ratio=4,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 3, 3],
            "mrope_interleaved": True,
        },
        eos_token_id=2,
        dtype=torch.float32,
    )
    config.update(overrides)
    return Qwen4MoeTextConfig(**config)


def _model(kind="causal", **overrides):
    torch.manual_seed(0)
    text_config = _text_config(**overrides)
    if kind == "causal":
        model = modeling_qwen4_moe.Qwen4MoeForCausalLM(text_config)
    else:
        vision_config = Qwen4MoeVisionConfig(
            depth=1, hidden_size=64, num_heads=2, intermediate_size=128, out_hidden_size=256
        )
        model = modeling_qwen4_moe.Qwen4MoeForConditionalGeneration(
            Qwen4MoeConfig(text_config=text_config.to_dict(), vision_config=vision_config)
        )
    return model.to(device).train()


def _batch(seq_len=128):
    # Longer than indexer_budget, so the QSA indexer selects tokens.
    input_ids = torch.randint(3, 1000, (2, seq_len), generator=torch.Generator().manual_seed(1)).to(device)
    return {"input_ids": input_ids, "labels": input_ids.clone()}


def _liger(model):
    model = copy.deepcopy(model)
    apply_liger_kernel_to_qwen4_moe(model=model)
    return model


@pytest.mark.parametrize("kind", ["causal", "conditional_generation"])
@pytest.mark.parametrize("output_router_logits", [None, True, False])
def test_aux_loss_matches_native(kind, output_router_logits):
    # config.output_router_logits is True: with the flag left out, native adds the aux loss.
    native_model = _model(kind)
    liger_model = _liger(native_model)
    kwargs = {} if output_router_logits is None else {"output_router_logits": output_router_logits}

    native = native_model(**_batch(), **kwargs)
    liger = liger_model(**_batch(), **kwargs)

    assert (liger.aux_loss is None) == (native.aux_loss is None)
    if native.aux_loss is not None:
        torch.testing.assert_close(liger.aux_loss, native.aux_loss, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(liger.loss, native.loss, rtol=1e-4, atol=1e-4)


def test_head_only_training_gets_lm_head_grad():
    native_model = _model(output_router_logits=False)
    liger_model = _liger(native_model)
    for model in (native_model, liger_model):
        model.requires_grad_(False)
        model.lm_head.weight.requires_grad_(True)
        model(**_batch()).loss.backward()

    assert liger_model.lm_head.weight.grad is not None
    torch.testing.assert_close(liger_model.lm_head.weight.grad, native_model.lm_head.weight.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("lm_head_device", ["cpu", "disk"])
def test_lm_head_placed_off_gpu(tmp_path, lm_head_device):
    pytest.importorskip("accelerate")
    _model(output_router_logits=False).save_pretrained(tmp_path / "model")
    losses = []
    for liger in (False, True):
        model = modeling_qwen4_moe.Qwen4MoeForCausalLM.from_pretrained(
            tmp_path / "model",
            dtype=torch.float32,
            device_map={"model": 0, "lm_head": lm_head_device},
            offload_folder=tmp_path / "offload",
        ).train()
        if liger:
            apply_liger_kernel_to_qwen4_moe(model=model)
        loss = model(**_batch()).loss
        loss.backward()
        losses.append(loss.detach().cpu())

    torch.testing.assert_close(losses[1], losses[0], rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not is_peft_available(), reason="peft not installed")
def test_lora_on_lm_head():
    from peft import LoraConfig
    from peft import get_peft_model

    native_model = _model(output_router_logits=False)
    liger_model = _liger(native_model)
    lora_grads = []
    for model in (native_model, liger_model):
        torch.manual_seed(2)
        model = get_peft_model(model, LoraConfig(r=8, target_modules=["lm_head"], init_lora_weights=False))
        model(**_batch()).loss.backward()
        lora_grads.append({n: p.grad for n, p in model.named_parameters() if "lora_" in n})

    native, liger = lora_grads
    assert native.keys() == liger.keys() and native
    for name in native:
        torch.testing.assert_close(liger[name], native[name], rtol=1e-3, atol=1e-4)
