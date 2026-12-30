import types

import torch

from transformers import Qwen3NextConfig
from transformers import Qwen3NextForCausalLM

from liger_kernel.transformers.model import qwen3_next


def test_qwen3_next_lce_forward_aux_loss_with_labels_and_shift_labels():
    torch.manual_seed(0)
    cfg = Qwen3NextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        num_hidden_layers=2,
        full_attention_interval=2,
        use_cache=False,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=2,
        output_router_logits=True,
        router_aux_loss_coef=0.1,
    )
    model = Qwen3NextForCausalLM(cfg).eval()
    input_ids = torch.randint(0, cfg.vocab_size, (2, 6))
    labels = input_ids.clone()
    shift_labels = torch.cat([labels[:, 1:], torch.full((2, 1), -100, dtype=labels.dtype)], dim=1)

    with torch.no_grad():
        hf_out = model(input_ids=input_ids, labels=labels, output_router_logits=True)

    model.forward = types.MethodType(qwen3_next.lce_forward, model)
    with torch.no_grad():
        out_labels = model(input_ids=input_ids, labels=labels, output_router_logits=True)
        out_shift = model(input_ids=input_ids, shift_labels=shift_labels, output_router_logits=True)

    assert out_labels.aux_loss is not None
    assert out_shift.aux_loss is not None
    torch.testing.assert_close(out_labels.loss, hf_out.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_shift.loss, out_labels.loss, atol=1e-5, rtol=1e-5)
