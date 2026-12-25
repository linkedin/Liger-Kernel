import copy
import inspect

from unittest.mock import patch

import pytest
import torch

from test.utils import get_qwen4_exp_mini_config
from test.utils import get_qwen4_exp_mini_multimodal_config
from test.utils import set_seed
from test.utils import supports_bfloat16
from transformers.cache_utils import DynamicCache
from transformers.cache_utils import StaticCache

from liger_kernel.transformers.monkey_patch import apply_liger_kernel_to_qwen4_exp

hf = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="Requires NVIDIA CUDA"),
    pytest.mark.usefixtures("qwen4_exp_globals"),
]
requires_bf16 = pytest.mark.skipif(not supports_bfloat16(), reason="Requires bfloat16")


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


@pytest.mark.parametrize("instance", [True, False])
def test_rms_norm_mutable_groups(instance):
    from liger_kernel.transformers.monkey_patch import _patch_qwen4_exp_rms_norm_module
    from liger_kernel.transformers.rms_norm import LigerRMSNormForQwen4Exp

    native = hf.Qwen4ExpTextRMSNorm(32, group_size=8).cuda()
    torch.nn.init.normal_(native.weight)
    if instance:
        liger = copy.deepcopy(native)
        _patch_qwen4_exp_rms_norm_module(liger)
    else:
        liger = LigerRMSNormForQwen4Exp(32, group_size=8).cuda()
        liger.load_state_dict(native.state_dict())

    x = torch.randn(2, 3, 32, device="cuda", requires_grad=True)
    grad = torch.randn_like(x)
    for size in (8, None, 16):
        native.group_size = liger.group_size = size
        native.eps = liger.eps = 0.125
        expected, actual = native(x), liger(x)
        torch.testing.assert_close(actual, expected)
        expected_grads = torch.autograd.grad(expected, (x, native.weight), grad)
        actual_grads = torch.autograd.grad(actual, (x, liger.weight), grad.clone())
        torch.testing.assert_close(actual_grads, expected_grads, rtol=2e-5, atol=2e-5)


@requires_bf16
@pytest.mark.parametrize("cache_kind,chunk", [(None, 4), ("dynamic", 2), ("dynamic", 1), ("static", 1)])
@torch.inference_mode()
def test_cache_decode(cache_kind, chunk):
    native, liger = _models(hybrid=True, dtype=torch.bfloat16)
    ids = torch.tensor([[11, 12, 2, 21], [31, 32, 33, 0]], device="cuda")
    mask = ids.ne(0).long()

    def decode(model):
        model.eval()
        cache = None
        if cache_kind == "dynamic":
            cache = DynamicCache(config=model.config)
        elif cache_kind == "static":
            cache = StaticCache(config=model.config, max_cache_len=ids.size(1))
        logits, hidden = [], []
        for start in range(0, ids.size(1), chunk):
            end = start + chunk
            out = model(
                input_ids=ids[:, start:end],
                attention_mask=mask[:, :end],
                past_key_values=cache,
                use_cache=cache is not None,
                output_hidden_states=True,
            )
            logits.append(out.logits)
            hidden.append(out.hidden_states[-1])
        if cache is not None:
            assert cache.get_seq_length() == ids.size(1)
        return torch.cat(logits, dim=1), torch.cat(hidden, dim=1)

    expected, expected_hidden = decode(native)
    actual, hidden = decode(liger)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(hidden, expected_hidden, atol=2e-2, rtol=2e-3)
    if cache_kind is not None:
        full = native(input_ids=ids, attention_mask=mask, use_cache=False).logits
        torch.testing.assert_close(actual[mask.bool()], full[mask.bool()], atol=2e-3, rtol=2e-3)


@requires_bf16
@torch.inference_mode()
def test_model_outputs():
    native, liger = _models(hybrid=True, dtype=torch.bfloat16)
    ids = torch.tensor([[11, 12, 2, 21]], device="cuda")
    kwargs = dict(output_hidden_states=True, output_router_logits=True, output_attentions=True)
    expected = native.eval()(input_ids=ids, **kwargs)
    actual = liger.eval()(input_ids=ids, **kwargs)
    assert list(actual) == list(expected)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-3)
    snapshots = tuple(h.clone() for h in actual.hidden_states)
    liger(input_ids=ids.flip(1), **kwargs)
    torch.testing.assert_close(actual.hidden_states, snapshots, atol=0, rtol=0)


@requires_bf16
@pytest.mark.parametrize("hc_count", [2, 3, 4, 8])
def test_gated_residual_streams(hc_count):
    from liger_kernel.ops import gated_residual as ops

    native, liger = _models(hc_count=hc_count, dtype=torch.bfloat16, fused_loss=False, experts_implementation="eager")
    ids = torch.tensor([[11, 12, 2, 21]], device="cuda")
    expected = native(ids, labels=ids).loss
    actual = liger(ids, labels=ids).loss
    expected.backward()
    with patch.object(
        ops, "_group_rms_norm_write_projection_backward", wraps=ops._group_rms_norm_write_projection_backward
    ) as fused:
        actual.backward()
    assert fused.call_count == 2  # Attention and MLP must both use the fused path.
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-3)
    _check_gradients(native, liger)


@pytest.mark.parametrize("group_size", [16, None])
def test_gated_residual_projection_pre_hook(group_size):
    native, liger = _models()
    x = torch.randn(1, 4, 64, device="cuda", requires_grad=True)

    def run(model):
        layer = model.model.layers[0].attn_hyper_connection
        layer.hc_norm.group_size = group_size
        layer.input_mix_weight_down.register_forward_pre_hook(lambda _, args: args[0].mul_(2))
        mixed, _, weights = layer(x)
        grads = torch.autograd.grad(mixed.sum() + weights.sum(), (x, *layer.parameters()))
        return mixed, weights, grads

    torch.testing.assert_close(run(liger), run(native))


@pytest.mark.parametrize("subclass", [False, True], ids=["instance", "fsdp_subclass"])
def test_decoder_checkpoints_once(subclass):
    config = get_qwen4_exp_mini_config(num_hidden_layers=1, layer_types=["linear_attention"], ple_layer_ids=[])
    model = hf.Qwen4ExpTextModel(config).cuda()
    apply_liger_kernel_to_qwen4_exp(model=None if subclass else model, rope=False, swiglu=False)
    layer = model.layers[0]
    if subclass:  # FSDP2 subclasses the patched decoder.
        layer.__class__ = type("FSDPDecoder", (type(layer),), {})
    model.gradient_checkpointing_enable({"use_reentrant": True})
    x = torch.randn(1, 8, config.hc_count * config.hidden_size, device="cuda", requires_grad=True)
    with patch.object(layer, "_gradient_checkpointing_func", wraps=layer._gradient_checkpointing_func) as checkpoint:
        layer(x, None).sum().backward()
    checkpoint.assert_called_once()


@requires_bf16
@pytest.mark.parametrize("amp", [None, torch.bfloat16, torch.float16])
def test_training(amp):
    native, liger = _models(
        dtype=torch.float32 if amp else torch.bfloat16,
        fused_loss=False,
        ple=amp is None,
        experts_implementation="eager",
    )
    ids = torch.tensor([[11, 12, 2, 21]], device="cuda")
    if amp is None:
        native.gradient_checkpointing_enable()
        liger.gradient_checkpointing_enable()
        calls = []
        handle = liger.model.layers[0].linear_attn.register_forward_pre_hook(lambda *_: calls.append(True))
        inputs = reference = {"input_ids": ids}
    else:
        x = native.get_input_embeddings()(ids).detach().to(amp).requires_grad_()
        y = x.detach().clone().requires_grad_()
        reference, inputs = {"inputs_embeds": x}, {"inputs_embeds": y}
    with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
        expected = native.train()(**reference, labels=ids)
        actual = liger.train()(**inputs, labels=ids)
    if amp is None:
        assert len(calls) == 1
    expected.loss.backward()
    actual.loss.backward()
    if amp is None:
        handle.remove()
        assert len(calls) == 2  # Checkpointing must replay attention during backward.
    else:
        torch.testing.assert_close(y.grad, x.grad, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-2, rtol=2e-3)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-2, rtol=2e-3)
    atol, rtol = (2e-3, 2e-2) if amp else (2e-2, 2e-3)
    _check_gradients(native, liger, atol, rtol)


@requires_bf16
@pytest.mark.parametrize("composite", [False, True])
def test_router_aux_loss(composite):
    native, liger = _models(composite=composite, dtype=torch.bfloat16, router_aux_loss_coef=0.25)
    native.router_aux_loss_coef = liger.router_aux_loss_coef = 0.125
    coef = 0.25 if composite else 0.125
    ids = torch.tensor([[11, 12, 13, 14], [21, 22, 23, 24]], device="cuda")
    kwargs = dict(input_ids=ids, labels=ids)
    with torch.no_grad():
        base = liger(**kwargs, output_router_logits=False, skip_logits=True).loss
    expected = native.train()(**kwargs, output_router_logits=True)
    actual = liger.train()(**kwargs, output_router_logits=True, skip_logits=True)
    assert actual.logits is None
    torch.testing.assert_close(actual.loss, base + coef * actual.aux_loss, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(actual.aux_loss, expected.aux_loss, atol=2e-2, rtol=2e-3)
    torch.testing.assert_close(actual.loss, expected.loss, atol=2e-2, rtol=2e-3)
    expected.loss.backward()
    actual.loss.backward()
    _check_gradients(native, liger)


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


def test_rope_singleton_stride(qwen4_exp_globals):
    from liger_kernel.transformers.model.qwen4_exp import patch_qwen4_exp_rope

    native = qwen4_exp_globals.apply_rotary_pos_emb
    patch_qwen4_exp_rope(qwen4_exp_globals)
    q, k = (torch.randn(2, 1, h, 16, device="cuda").transpose(1, 2).requires_grad_() for h in (4, 2))
    phase = torch.randn(2, 4, 1, device="cuda")
    cos, sin = (t.repeat(1, 2, 1).transpose(1, 2) for t in (phase.cos(), phase.sin()))
    assert cos.is_contiguous() and cos.stride(1) != cos.shape[-1]
    expected = native(q, k, cos, sin)
    actual = qwen4_exp_globals.apply_rotary_pos_emb(q, k, cos, sin)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert actual[0].data_ptr() == q.data_ptr()
    expected_grads = torch.autograd.grad(sum(y.sum() for y in expected), (q, k))
    actual_grads = torch.autograd.grad(sum(y.sum() for y in actual), (q, k))
    torch.testing.assert_close(actual_grads, expected_grads, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("tokens,learned", [(1, None), (5, None), (5, "q"), (5, "cos"), (5, "sin")])
def test_vision_rope(qwen4_exp_globals, tokens, learned):
    from liger_kernel.transformers.model import qwen4_exp

    native = qwen4_exp_globals.apply_rotary_pos_emb_vision
    qwen4_exp.patch_qwen4_exp_vision_rope(qwen4_exp_globals)
    qkv = torch.randn(tokens, 3, 2, 16, device="cuda")
    q, k, _ = qkv.unbind(1)
    angles = torch.randn(tokens, 8, device="cuda").repeat(1, 2)
    cos = angles.cos().requires_grad_(learned == "cos")
    sin = angles.sin().requires_grad_(learned == "sin")
    inputs = (q.requires_grad_(), k.requires_grad_(learned != "q"), cos, sin)
    snapshot = qkv.clone()
    expected = native(*inputs)
    with patch.object(qwen4_exp, "liger_rotary_pos_emb_vision", wraps=qwen4_exp.liger_rotary_pos_emb_vision) as fused:
        actual = qwen4_exp_globals.apply_rotary_pos_emb_vision(*inputs)
    torch.testing.assert_close(qkv, snapshot, atol=0, rtol=0)
    torch.testing.assert_close(actual, expected)
    assert actual[1].requires_grad == expected[1].requires_grad
    assert fused.called == (tokens > 1 and learned is None)
    trainable = tuple(t for t in inputs if t.requires_grad)
    torch.testing.assert_close(
        torch.autograd.grad(sum(y.sum() for y in actual), trainable),
        torch.autograd.grad(sum(y.sum() for y in expected), trainable),
    )
