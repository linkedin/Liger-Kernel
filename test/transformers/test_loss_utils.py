"""Unit tests for ``liger_kernel.transformers.model.loss_utils`` (CPU-safe)."""

from __future__ import annotations

import pytest
import torch

from liger_kernel.transformers.functional import CrossEntropyOutput
from liger_kernel.transformers.model import loss_utils


def _make_recording_flce(recorded: dict, return_value):
    def _fake_flce(
        input,
        weight,
        target,
        bias=None,
        ce_weight=None,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="mean",
        softcap=None,
        return_z_loss=False,
        accum_dtype=None,
        use_token_scaling=False,
        return_token_accuracy=False,
        return_predicted_tokens=False,
        chunk_mem_const=1,
    ):
        recorded["input"] = input
        recorded["weight"] = weight
        recorded["target"] = target
        recorded["reduction"] = reduction
        recorded["softcap"] = softcap
        recorded["ignore_index"] = ignore_index
        recorded["label_smoothing"] = label_smoothing
        recorded["lse_square_scale"] = lse_square_scale
        recorded["accum_dtype"] = accum_dtype
        recorded["return_z_loss"] = return_z_loss
        recorded["return_token_accuracy"] = return_token_accuracy
        recorded["return_predicted_tokens"] = return_predicted_tokens
        return return_value

    return _fake_flce


@pytest.mark.parametrize("logits_to_keep", [0, 1, 4])
def test_non_contiguous_logits_to_keep_hidden_states(monkeypatch, logits_to_keep):
    B, T, H, V = 2, 8, 16, 32
    hidden = torch.randn(B, T, H, requires_grad=True)
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (B, T))

    kept_hidden = hidden[:, slice(-logits_to_keep, None), :]
    kept_labels = labels[:, slice(-logits_to_keep, None)]
    expected_tokens = T if logits_to_keep == 0 else logits_to_keep
    if logits_to_keep > 0:
        assert not kept_hidden.is_contiguous()
    else:
        assert kept_hidden.is_contiguous()

    recorded = {}

    def _recording_flce_with_grad(
        input,
        weight,
        target,
        bias=None,
        ce_weight=None,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="mean",
        softcap=None,
        return_z_loss=False,
        accum_dtype=None,
        use_token_scaling=False,
        return_token_accuracy=False,
        return_predicted_tokens=False,
        chunk_mem_const=1,
    ):
        recorded["input"] = input
        recorded["target"] = target
        return (input**2).sum()

    monkeypatch.setattr(loss_utils.F, "liger_fused_linear_cross_entropy", _recording_flce_with_grad)

    out = loss_utils.LigerForCausalLMLoss(kept_hidden, weight, kept_labels, hidden_size=H)
    out.backward()

    assert recorded["input"].is_contiguous()
    assert recorded["input"].shape == (B * expected_tokens, H)
    assert torch.equal(recorded["input"], kept_hidden.contiguous().view(-1, H))
    if logits_to_keep == 0:
        assert recorded["input"].data_ptr() == hidden.data_ptr()
    else:
        assert torch.allclose(hidden.grad[:, -logits_to_keep:, :], 2.0 * hidden.detach()[:, -logits_to_keep:, :])
        assert torch.equal(hidden.grad[:, :-logits_to_keep, :], torch.zeros_like(hidden[:, :-logits_to_keep, :]))
    assert recorded["target"].is_contiguous()
    assert recorded["target"].shape == (B * expected_tokens,)


def test_non_contiguous_shift_labels(monkeypatch):
    B, T, H, V = 2, 8, 16, 32
    hidden = torch.randn(B, T - 1, H)
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (B, T))
    shift_labels = labels[:, 1:]
    assert not shift_labels.is_contiguous()

    recorded = {}
    expected_loss = torch.tensor(2.25)
    monkeypatch.setattr(
        loss_utils.F,
        "liger_fused_linear_cross_entropy",
        _make_recording_flce(recorded, expected_loss),
    )

    out = loss_utils.LigerForCausalLMLoss(hidden, weight, None, hidden_size=H, shift_labels=shift_labels)

    assert torch.equal(out, expected_loss)
    assert recorded["target"].is_contiguous()
    assert recorded["target"].shape == (B * (T - 1),)
    assert torch.equal(recorded["target"], shift_labels.contiguous().view(-1))


def test_bound_flce_kwargs_do_not_collide(monkeypatch):
    B, T, H, V = 2, 4, 8, 16
    hidden = torch.randn(B, T, H)
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (B, T))

    recorded = {}
    monkeypatch.setattr(
        loss_utils.F,
        "liger_fused_linear_cross_entropy",
        _make_recording_flce(recorded, torch.tensor(4.0)),
    )

    # Bound FLCE kwargs (reduction/softcap/input/weight/target) must be filtered
    # instead of raising TypeError, while valid optional kwargs pass through.
    out = loss_utils.LigerForCausalLMLoss(
        hidden,
        weight,
        labels,
        hidden_size=H,
        num_items_in_batch=4,
        final_logit_softcapping=30.0,
        reduction="mean",
        softcap=99.0,
        input="ignored",
        weight="ignored",
        target="ignored",
        label_smoothing=0.1,
        lse_square_scale=1e-4,
        accum_dtype=torch.float32,
        unrelated_model_kwarg=True,
    )

    assert torch.equal(out, torch.tensor(1.0))
    assert recorded["reduction"] == "sum"
    assert recorded["softcap"] == 30.0
    assert recorded["label_smoothing"] == 0.1
    assert recorded["lse_square_scale"] == 1e-4
    assert recorded["accum_dtype"] == torch.float32


@pytest.mark.parametrize("num_items_in_batch", [None, 4, torch.tensor(4)])
def test_return_z_loss_preserved_and_scaled(monkeypatch, num_items_in_batch):
    B, T, H, V = 2, 4, 8, 16
    hidden = torch.randn(B, T, H)
    weight = torch.randn(V, H)
    labels = torch.randint(0, V, (B, T))

    recorded = {}
    flce_out = CrossEntropyOutput(loss=torch.tensor(8.0), z_loss=torch.tensor(0.8))
    monkeypatch.setattr(
        loss_utils.F,
        "liger_fused_linear_cross_entropy",
        _make_recording_flce(recorded, flce_out),
    )

    out = loss_utils.LigerForCausalLMLoss(
        hidden,
        weight,
        labels,
        hidden_size=H,
        num_items_in_batch=num_items_in_batch,
        lse_square_scale=1e-4,
        return_z_loss=True,
    )

    assert recorded["return_z_loss"] is True
    assert isinstance(out, CrossEntropyOutput)
    divisor = float(num_items_in_batch) if num_items_in_batch is not None else 1.0
    assert torch.allclose(out.loss, torch.tensor(8.0 / divisor))
    assert out.z_loss is not None
    assert torch.allclose(out.z_loss, torch.tensor(0.8 / divisor))
