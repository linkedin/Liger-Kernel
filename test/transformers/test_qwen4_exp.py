import copy
import inspect

import pytest
import torch

from test.utils import get_qwen4_exp_mini_config
from test.utils import get_qwen4_exp_mini_multimodal_config
from test.utils import set_seed

from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen4_exp

hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="Requires NVIDIA CUDA"),
    pytest.mark.usefixtures("qwen4_exp_globals"),
]


def _models(*, hybrid=False, ple=False, composite=False, dtype=torch.float32, fused_loss=True, **kwargs):
    set_seed(42)
    config = get_qwen4_exp_mini_config(
        vocab_size=101,
        hidden_size=16,
        num_hidden_layers=2 if hybrid else 1,
        layer_types=["linear_attention", "qwen_sparse_attention"] if hybrid else ["linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_conv_kernel_dim=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        num_experts_per_tok=1,
        num_experts=2,
        hc_lowrank=4,
        indexer_head_dim=8,
        indexer_budget=4,
        ple_layer_ids=[1] if hybrid or ple else [],
        ple_embed_dim=8,
        ple_conv_kernel_size=2,
        ngram_size=2,
        heads_per_ngram=1,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=32,
        pad_token_id=0,
        attn_implementation="eager",
        use_cache=False,
        **kwargs,
    )
    if composite:
        native = hf.Qwen4ExpForConditionalGeneration(get_qwen4_exp_mini_multimodal_config(config))
    else:
        native = hf.Qwen4ExpForCausalLM(config)
    native.to("cuda", dtype)
    text_model = native.model.language_model if composite else native.model
    if config.ple_layer_ids:
        torch.nn.init.normal_(text_model.layers[0].ple.conv1d.weight, std=0.05)
    liger = copy.deepcopy(native)
    reference_forwards = {module: module.forward for module in native.modules()}
    # RoPE patches the HF module globally and would affect the reference too.
    apply_liger_kernel_to_qwen4_exp(model=liger, rope=False, fused_linear_cross_entropy=fused_loss)
    # The instance API also replaces HF class methods. Keep the reference on its original forwards.
    for module, forward in reference_forwards.items():
        if module.forward != forward:
            module.forward = forward
    patched_text = liger.model.language_model if composite else liger.model
    assert text_model.layers[0].forward.__func__ is not patched_text.layers[0].forward.__func__
    return native, liger


def _check_gradients(native, liger, atol=2e-2, rtol=2e-3):
    expected = dict(native.named_parameters())
    assert expected.keys() == dict(liger.named_parameters()).keys()
    for name, param in liger.named_parameters():
        torch.testing.assert_close(param.grad, expected[name].grad, atol=atol, rtol=rtol, msg=name)


@pytest.mark.parametrize("composite", [False, True], ids=["text", "conditional_generation"])
@torch.inference_mode()
def test_lce_positional_arguments(composite):
    native, liger = _models(composite=composite)
    params = inspect.signature(native.forward).parameters
    patched = inspect.signature(liger.forward).parameters
    assert [p for name, p in patched.items() if name != "skip_logits"] == list(params.values())
    assert patched["skip_logits"].kind is inspect.Parameter.KEYWORD_ONLY

    # HF removed output_router_logits immediately before logits_to_keep in newer releases.
    ids = torch.tensor([[11, 12, 13, 14]], device="cuda")
    values = {"input_ids": ids, "labels": ids[:, -2:], "logits_to_keep": 2}
    args = [values.get(p.name, p.default) for p in params.values() if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD]
    expected = native(*args)
    actual = liger(*args, skip_logits=False)
    assert actual.logits.shape[1] == 2
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("freeze_backbone", [False, True], ids=["fused", "head_only"])
def test_conditional_generation_lce_gradients(freeze_backbone):
    native, liger = _models(composite=True)
    if freeze_backbone:
        native.model.requires_grad_(False)
        liger.model.requires_grad_(False)
    ids = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]], device="cuda")
    expected = native.train()(ids, labels=ids)
    actual = liger.train()(ids, labels=ids)
    assert (actual.logits is None) == (not freeze_backbone)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-4, rtol=2e-4)
    expected.loss.backward()
    actual.loss.backward()
    assert torch.count_nonzero(liger.lm_head.weight.grad)
    _check_gradients(native, liger, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize(
    "tied,keep,skip_logits",
    [(True, 0, True), (False, 0, True), (False, 2, True), (False, [1, 3], False), (False, [], True)],
)
def test_shift_labels(tied, keep, skip_logits):
    native, liger = _models(tie_word_embeddings=tied)
    assert (liger.model.embed_tokens.weight is liger.lm_head.weight) is tied
    ids = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]], device="cuda")
    targets = torch.tensor([[12, 13, 14, -100], [22, 23, 24, -100]], device="cuda")
    if keep != 0:
        targets = targets[:, :0] if keep == [] else targets[:, -2:]
    index = ids.new_tensor(keep) if isinstance(keep, list) else keep
    kwargs = dict(input_ids=ids, labels=torch.zeros_like(ids), logits_to_keep=index)
    expected = native.train()(**kwargs, shift_labels=targets.contiguous())
    actual = liger.train()(**kwargs, shift_labels=targets, skip_logits=skip_logits)
    assert (actual.logits is None) == (skip_logits and targets.numel() > 0)
    if actual.logits is not None:
        torch.testing.assert_close(actual.logits, expected.logits, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-4, rtol=2e-4, equal_nan=keep == [])
    expected.loss.backward()
    actual.loss.backward()
    _check_gradients(native, liger, atol=2e-4, rtol=2e-4)
    if keep == 2:
        with pytest.raises(ValueError, match="number of loss targets"):
            liger(**kwargs, shift_labels=ids, skip_logits=True)
