import importlib
import json
import math
import os
import random

from abc import abstractmethod
from dataclasses import dataclass
from functools import wraps
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import transformers

from packaging import version
from tokenizers import AddedToken
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer
from transformers import PretrainedConfig
from transformers import PreTrainedModel
from transformers.tokenization_utils_base import BatchEncoding

from liger_kernel.utils import infer_device

device = infer_device()

# =============================================================================
# Transformers Version Compatibility Utilities
# =============================================================================
# These utilities help maintain backward compatibility across different
# versions of the transformers library (v5.0.0+).

TRANSFORMERS_VERSION = version.parse(transformers.__version__)
TRANSFORMERS_V5 = version.parse("5.0.0")


def is_transformers_v5_or_later() -> bool:
    """Check if the installed transformers version is 5.0.0 or later."""
    return TRANSFORMERS_VERSION >= TRANSFORMERS_V5


def get_mllama_rope_config() -> dict:
    """
    Get the correct rope configuration for MLlama models.

    In transformers v4.x: requires explicit rope_scaling with llama3 rope_type
    In transformers v5.0+: uses defaults, no explicit config needed

    Returns:
        dict: Configuration dictionary with rope_scaling for v4.x, empty for v5.0+
    """
    if is_transformers_v5_or_later():
        return {}
    return {
        "rope_scaling": {
            "factor": 8.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
    }


def get_qwen3_vl_rope_config() -> dict:
    """
    Get the correct rope configuration for Qwen3-VL models.

    In transformers v4.x: requires rope_scaling with type="mrope"
    In transformers v5.0+: uses defaults, no explicit config needed

    Returns:
        dict: Configuration dictionary with rope_scaling for v4.x, empty for v5.0+
    """
    if is_transformers_v5_or_later():
        return {}
    return {
        "rope_theta": 1000000.0,
        "rope_scaling": {
            "type": "mrope",
            "mrope_section": [16, 24, 24],
        },
    }


# Target logit margins over the log-sum-exp of the other logits. Above ~16.6 an fp32 softmax rounds the target
# probability to exactly 1, so `p - 1` and `lse - x_target` collapse to 0 (arXiv 2610.31642). Negative margins
# cover a target that is not the argmax.
COLLAPSE_MARGINS = [-5.0, 0.0, 5.0, 12.0, 17.0, 25.0, 40.0]
# Below fp64's own cliff (~36.7), so plain fp64 autograd is a valid reference.
FP64_SAFE_COLLAPSE_MARGINS = [m for m in COLLAPSE_MARGINS if m < 30]
JSD_BETAS = (0.0, 0.1, 0.5, 0.9, 1.0)


def dominant_target_logits(margins, V, dtype=torch.float32, device="cpu", target=None):
    """One row of random logits per margin, with the target logit `margin` above the logsumexp of the rest."""
    logits = torch.randn(len(margins), V, dtype=torch.float64)
    target = torch.randint(0, V, (len(margins),)) if target is None else target.cpu()
    rows = torch.arange(len(margins))
    others = logits.clone()
    others[rows, target] = float("-inf")
    logits[rows, target] = others.logsumexp(-1) + torch.tensor(margins, dtype=torch.float64)
    return logits.to(device=device, dtype=dtype), target.to(device)


def reference_cross_entropy(logits, target, reduction="none"):
    """fp64 cross entropy as softplus(logsumexp_{j != y} x_j - x_y), which keeps the loss and its gradient exact
    past the margin where even an fp64 F.cross_entropy collapses (~36.7)."""
    logits = logits.double()
    rows = torch.arange(logits.shape[0], device=logits.device)
    others = logits.masked_fill(torch.nn.functional.one_hot(target, logits.shape[-1]).bool(), float("-inf"))
    nll = torch.nn.functional.softplus(others.logsumexp(-1) - logits[rows, target])
    return {"none": nll, "sum": nll.sum(), "mean": nll.mean()}[reduction]


def assert_rows_sum_to_zero(grad):
    """
    Softmax is invariant to shifting a row's logits, so each row of a gradient w.r.t. them must sum to zero. Tighter than
    the entrywise fp64 comparisons, which alone would allow an argmax entry inconsistent with the rest of its row.
    """
    tol = {torch.float32: 1e-5, torch.bfloat16: 5e-3}[grad.dtype]
    grad = grad.double()
    row_sum, row_abs = grad.sum(-1).abs(), grad.abs().sum(-1)
    assert (row_sum <= tol * row_abs).all(), f"worst |sum| / sum|.|: {(row_sum / row_abs.clamp_min(1e-300)).max():.3e}"


def assert_matches_reference(loss, _input, ref, _ref, rtol):
    """Backward both losses through the same non-uniform upstream gradient, then compare values and input gradients."""
    upstream_grad = torch.randn_like(loss)
    loss.backward(upstream_grad)
    ref.backward(upstream_grad.double())
    torch.testing.assert_close(loss.double(), ref.detach(), rtol=rtol, atol=0)
    torch.testing.assert_close(_input.grad.double(), _ref.grad, rtol=rtol, atol=0)
    assert_rows_sum_to_zero(_input.grad)


def assert_grad_close_per_row(grad, ref_grad, rtol=1e-4, msg=""):
    """Off-argmax entries are differences of two tiny probabilities, accurate only to the row's scale."""
    row_scale = ref_grad.abs().amax(-1, keepdim=True)
    torch.testing.assert_close(grad.double() / row_scale, ref_grad / row_scale, rtol=rtol, atol=rtol, msg=msg)
    assert_rows_sum_to_zero(grad)


def assert_near_teacher_grad(grad, ref_grad, msg=""):
    """Row 0 of `near_teacher_logits` matches its teacher exactly; the others must keep their small gradients."""
    assert torch.count_nonzero(grad[0]) == 0, msg
    torch.testing.assert_close(grad.double(), ref_grad, rtol=1e-4, atol=1e-12, msg=msg)
    assert_rows_sum_to_zero(grad)


def near_teacher_logits(device):
    """Student rows equal to the teacher, off by 1e-8, and shifted by 32 while off by 2^-20."""
    teacher = torch.tensor([[2.0, 1.0, 0.0], [2.0, 0.01, 0.0], [2.0**-20, 0.0, -(2.0**-20)]], device=device)
    student = teacher.clone()
    student[1, 1] += 1e-8
    student[2] = 32.0
    return student, teacher


def dominant_student_teacher_logits(V=4096, dtype=torch.float32, device="cpu"):
    """Student and an fp64 CPU teacher that both put almost all mass on the same token of each row."""
    student, target = dominant_target_logits(FP64_SAFE_COLLAPSE_MARGINS, V=V, dtype=dtype, device=device)
    teacher, _ = dominant_target_logits(
        [m + 3 for m in FP64_SAFE_COLLAPSE_MARGINS], V=V, dtype=torch.float64, target=target
    )
    return student, teacher


def reference_jsd(student_logits, teacher_logits, beta):
    """fp64 generalized JSD, mean over rows, with forward and reverse KL at beta 0 and 1."""
    log_q, log_p = student_logits.log_softmax(-1), teacher_logits.log_softmax(-1)
    if beta == 0.0:
        loss = (log_p.exp() * (log_p - log_q)).sum(-1)
    elif beta == 1.0:
        loss = (log_q.exp() * (log_q - log_p)).sum(-1)
    else:
        log_m = torch.logaddexp(log_p + math.log(beta), log_q + math.log1p(-beta))
        loss = beta * (log_p.exp() * (log_p - log_m)).sum(-1) + (1 - beta) * (log_q.exp() * (log_q - log_m)).sum(-1)
    return loss.mean()


def assert_jsd_edge_cases(jsd, device):
    """
    `jsd(student, weight, teacher, beta)` must take its gradients from the logit gap, not from rounded probabilities
    (arXiv 2610.31642, Eq. 9): near a teacher they stay accurate and are exactly 0 at a match, and at a token both put
    almost all mass on they keep what fp32 softmax rounds away.
    """
    set_seed()
    dominant_student, dominant_teacher = dominant_student_teacher_logits(device=device)
    cases = (
        (*near_teacher_logits(device), assert_near_teacher_grad),
        (dominant_student, dominant_teacher.to(dominant_student), assert_grad_close_per_row),
    )
    for beta in JSD_BETAS:
        for student, teacher, assert_grad in cases:
            weight = torch.eye(student.shape[-1], device=device)
            _input = student.clone().requires_grad_(True)
            _ref = student.double().requires_grad_(True)
            jsd(_input, weight, teacher, beta).backward()
            reference_jsd(_ref, teacher.double(), beta).backward()
            assert_grad(_input.grad, _ref.grad, msg=f"beta={beta}")


def assert_cross_entropy_does_not_collapse(cross_entropy, dtype, rtol, device, reduction="none"):
    """
    `cross_entropy(logits, target, reduction=...)` must keep the loss and its true-class gradient once softmax(x_y) rounds
    to 1, where lse - x_y and p_y - 1 cancel to 0 (arXiv 2610.31642).
    """
    set_seed()
    logits, target = dominant_target_logits(COLLAPSE_MARGINS, V=4096, dtype=dtype, device=device)
    _input = logits.clone().requires_grad_(True)
    _ref = logits.double().requires_grad_(True)
    loss = cross_entropy(_input, target, reduction=reduction)
    ref = reference_cross_entropy(_ref, target, reduction=reduction)
    assert_matches_reference(loss, _input, ref, _ref, rtol)


def dominant_completion_logits(margins, dtype, device):
    """One completion of len(margins) tokens whose sampled token is `margin` above the rest, as (1, L + 1, V) logits."""
    rows, completion_ids = dominant_target_logits(margins, V=4096, dtype=dtype, device=device)
    logits = torch.cat([rows, torch.randn_like(rows[:1])])[None]  # the last position predicts nothing
    ref_logits = logits.double().requires_grad_(True)
    ref_logp = -reference_cross_entropy(ref_logits[0, :-1], completion_ids)[None]
    return logits, completion_ids[None], ref_logits, ref_logp


def assert_grpo_dominant_target(grpo_loss, importance_sampling_level, dtype, rtol, device):
    """
    `grpo_loss` (the `triton_grpo_loss` interface) must keep logp and the 1 - p_y gradient of the sampled token once
    softmax(x_y) rounds to 1, instead of flushing them to 0 (arXiv 2610.31642).
    """
    set_seed()
    logits, completion_ids, ref_logits, ref_logp = dominant_completion_logits(COLLAPSE_MARGINS, dtype, device)
    advantages = torch.tensor([0.7], device=device)
    old_logp = (ref_logp.detach() + 0.01 * torch.randn_like(ref_logp)).float()

    log_ratio = ref_logp - old_logp.double()
    if importance_sampling_level == "sequence":
        log_ratio = log_ratio.mean(-1, keepdim=True).expand_as(ref_logp)
    coef_1 = log_ratio.exp()
    coef_2 = coef_1.clamp(1 - 0.2, 1 + 0.2)
    ref_loss = -torch.min(coef_1 * advantages.double()[:, None], coef_2 * advantages.double()[:, None])
    upstream_grad = torch.randn_like(ref_loss).float()
    ref_loss.backward(upstream_grad.double())

    _logits = logits.clone().requires_grad_(True)
    loss, _, _ = grpo_loss(
        _logits,
        old_logp,
        None,
        completion_ids,
        advantages,
        temperature=1.0,
        beta=0.0,
        eps_low=0.2,
        eps_high=0.2,
        inplace=False,
        loss_type="grpo",
        importance_sampling_level=importance_sampling_level,
        reduce=False,
    )
    loss.backward(upstream_grad)

    torch.testing.assert_close(_logits.grad[:, :-1].double(), ref_logits.grad[:, :-1], rtol=rtol, atol=0)
    assert_rows_sum_to_zero(_logits.grad)


def assert_grpo_k3_near_reference(grpo_loss, importance_sampling_level, device):
    """
    Near the reference policy the K3 KL term exp(r) - r - 1 is O(r^2) and its gradient 1 - exp(r) is O(r), so evaluating
    either directly in fp32 cancels away the small part (arXiv 2611.18511, reformulation 6). `grpo_loss` has the
    `triton_grpo_loss` interface; with zero advantages its per-token loss is the KL term alone.
    """
    set_seed()
    log_ratios = torch.tensor([1e-1, -1e-2, 1e-3, -1e-4, 1e-5, -1e-5], dtype=torch.float64, device=device)
    # confident sampled tokens, so logp ~ -3e-7 and is exact in fp32
    logits, completion_ids, ref_logits, logp = dominant_completion_logits(
        [15.0] * len(log_ratios), torch.float32, device
    )
    ref_logp = (logp.detach() + log_ratios).float()
    r = ref_logp.double() - logp
    ref_kl = torch.where(r.abs() < 1e-3, r * r * (0.5 + r / 6 + r * r / 24), torch.expm1(r) - r)
    upstream_grad = torch.randn_like(ref_kl).float()
    ref_kl.backward(upstream_grad.double())

    _logits = logits.clone().requires_grad_(True)
    loss, kl, _ = grpo_loss(
        _logits,
        None,
        ref_logp,
        completion_ids,
        torch.zeros(1, device=device),
        temperature=1.0,
        beta=1.0,
        eps_low=0.2,
        eps_high=0.2,
        inplace=False,
        loss_type="grpo",
        importance_sampling_level=importance_sampling_level,
        reduce=False,
    )
    loss.backward(upstream_grad)

    torch.testing.assert_close(kl.double(), ref_kl.detach(), rtol=1e-4, atol=0)
    torch.testing.assert_close(loss.double(), ref_kl.detach(), rtol=1e-4, atol=0)
    torch.testing.assert_close(_logits.grad[:, :-1].double(), ref_logits.grad[:, :-1], rtol=1e-4, atol=1e-12)
    assert_rows_sum_to_zero(_logits.grad)


def set_seed(seed=42):
    """
    Fix all random seeds we use for reproducibility.
    """
    # Python random seed
    random.seed(seed)
    # Numpy random seed
    np.random.seed(0)
    # PyTorch random seed
    torch.manual_seed(seed)

    if device == "cuda":
        # If you are using CUDA
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.

        # PyTorch backend settings
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    elif device == "xpu":
        # If you are using XPU
        torch.xpu.manual_seed(seed)
        torch.xpu.manual_seed_all(seed)
    elif device == "npu":
        torch.npu.manual_seed(seed)
        torch.npu.manual_seed_all(seed)

    # Python hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)


def require_deterministic(test_case):
    @wraps(test_case)
    def wrapper(*args, **kwargs):
        original_state = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            return test_case(*args, **kwargs)
        finally:
            torch.use_deterministic_algorithms(original_state)

    return wrapper


def require_highest_float32_matmul_precision(test_case):
    @wraps(test_case)
    def wrapper(*args, **kwargs):
        original_precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            return test_case(*args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(original_precision)

    return wrapper


@torch.no_grad
def get_logprobs(tensor):
    return torch.nn.functional.log_softmax(tensor, dim=-1, dtype=torch.float32)


@torch.no_grad
def get_topk(tensor, k=20):
    topk = torch.topk(tensor, k, dim=-1)
    return topk


def assert_verbose_allclose(tensor1, tensor2, rtol=1e-05, atol=1e-08, max_print=5, extra_info=""):
    """
    Assert that two tensors are element-wise equal within a tolerance, providing detailed information about mismatches.

    Parameters:
    tensor1 (torch.Tensor): First tensor to compare.
    tensor2 (torch.Tensor): Second tensor to compare.
    rtol (float): Relative tolerance.
    atol (float): Absolute tolerance.
    max_print (int): Maximum number of mismatched elements to print.
    extra_info (str): Extra information to show at the start of the error message.

    Raises:
    AssertionError: If the tensors are not all close within the given tolerance.
    """
    # Check if the shapes of the tensors match
    if tensor1.shape != tensor2.shape:
        raise AssertionError("Input tensors must have the same shape.")

    # Calculate the difference between the tensors
    diff = torch.abs(tensor1 - tensor2)

    # Determine the tolerance
    tolerance = atol + rtol * torch.abs(tensor2)

    # Find tolerance mismatched elements
    tol_mismatched = diff > tolerance

    # Find nan mismatched elements
    nan_mismatched = torch.logical_xor(torch.isnan(tensor1), torch.isnan(tensor2))

    # Find +inf mismatched elements
    posinf_mismatched = torch.logical_xor(torch.isposinf(tensor1), torch.isposinf(tensor2))
    # Find -inf mismatched elements
    neginf_mismatched = torch.logical_xor(torch.isneginf(tensor1), torch.isneginf(tensor2))

    # Find all mismatched elements
    mismatched = torch.logical_or(
        torch.logical_or(tol_mismatched, nan_mismatched),
        torch.logical_or(posinf_mismatched, neginf_mismatched),
    )

    mismatched_indices = torch.nonzero(mismatched)

    # Count the number of mismatched elements
    num_mismatched = mismatched.sum().item()

    # Check if all elements are close
    all_close = num_mismatched == 0

    # Raise AssertionError with detailed information if there are mismatches
    if not all_close and num_mismatched >= 1:
        mismatch_details = [f"Number of mismatched elements: {num_mismatched}"]
        print_count = min(max_print, num_mismatched)
        for index in mismatched_indices[:print_count]:
            i = tuple(index.tolist())
            mismatch_details.append(f"Mismatch at index {i}: tensor1[{i}] = {tensor1[i]}, tensor2[{i}] = {tensor2[i]}")
        if num_mismatched > max_print:
            mismatch_details.append(f"... and {num_mismatched - max_print} more mismatched elements.")

        raise AssertionError(extra_info + "\n".join(mismatch_details))


# =============================================================================
# Flip-aware routing capture for MoE convergence nodes (see #1383)
# =============================================================================
# Two mathematically-equivalent implementations (e.g. the HF reference and the
# Liger-patched model) differ by tiny numeric noise. In MoE models that noise
# breaks near-tie router decisions differently, and from the first divergent
# top-k selection ("routing flip") onward the two training trajectories are
# legitimately different: per-step losses, eval logprobs and final parameters
# stop being comparable no matter the tolerances. The recorder below locates
# the first flip so the comparisons can be restricted to the comparable
# prefix, with the flip itself reported instead of failing the test.
# Set LIGER_FLIP_AWARE=0 to disable the capture and compare everything, as
# before.

FLIP_AWARE_ENABLED = os.environ.get("LIGER_FLIP_AWARE", "1") != "0"


class RoutingRecorder:
    """Records the top-k expert selection of every ``*Router`` module per step.

    Attach one recorder per training run (both runs must use the same model
    class) and compare the pair with :func:`first_routing_flip`. The selection
    is recomputed from the router logits with a plain ``topk``: monotone score
    transforms (softmax, sigmoid, routing normalizations) do not change which
    experts are selected, so one code path covers every router family that
    ships a ``*Router`` module. Models whose MoE block routes without a
    ``*Router`` class (e.g. pixtral, hunyuan_v1_moe) record nothing and the
    comparison silently falls back to the un-gated behavior.

    With gradient checkpointing the router runs a second time during the
    backward recompute; the recomputed decision is captured instead, which is
    the one whose gradients were actually applied.
    """

    def __init__(self, model):
        config = getattr(model.config, "text_config", model.config)
        self.k = getattr(config, "num_experts_per_tok", None)
        self.n_routers = 0
        self.capture_warning = None
        self.step_records = []  # per step: {module name -> [num_tokens, k] int32 top-k indices}
        self._pending = {}

        routers = [(name, module) for name, module in model.named_modules() if type(module).__name__.endswith("Router")]
        self.n_routers = len(routers)

        if not routers:
            return  # dense model, or a MoE family that routes without a *Router class: stay silent

        if self.k is None:
            self.capture_warning = "num_experts_per_tok not found on the model config; routing capture disabled"
            return

        for name, module in routers:
            module.register_forward_hook(self._make_hook(name))

    def _make_hook(self, name):
        def hook(_module, _args, output):
            logits = output[0] if isinstance(output, tuple) else output
            if not (torch.is_tensor(logits) and logits.is_floating_point()):
                return
            with torch.no_grad():
                topk = torch.topk(logits.detach().float(), self.k, dim=-1).indices
                self._pending[name] = torch.sort(topk, dim=-1).values.to(torch.int32).cpu()

        return hook

    def end_step(self):
        """Freeze the routing decisions captured during the current step."""
        if self._pending:
            self.step_records.append(self._pending)
            self._pending = {}


def first_routing_flip(recorder_a, recorder_b):
    """Locate the first training step whose routing decisions diverge.

    Returns ``(first_flip_step, flip_counts)``. ``flip_counts[step]`` counts
    the ``(layer, token)`` selections that differ at that step.
    ``first_flip_step`` is ``None`` when every step agrees, and also when the
    capture is unusable (no routers recorded, mismatched step counts) — in
    every ``None`` case the caller should compare the outputs un-gated, as
    before.
    """
    if not (FLIP_AWARE_ENABLED and recorder_a is not None and recorder_b is not None):
        return None, []

    for recorder in (recorder_a, recorder_b):
        if recorder.capture_warning:
            print(f"[routing] capture unusable: {recorder.capture_warning}")
            return None, []

    if recorder_a.n_routers == 0 or recorder_b.n_routers == 0:
        return None, []  # dense model, or MoE family without a *Router class

    if len(recorder_a.step_records) != len(recorder_b.step_records) or not recorder_a.step_records:
        print(
            f"[routing] capture unusable: recorded {len(recorder_a.step_records)} vs "
            f"{len(recorder_b.step_records)} steps"
        )
        return None, []

    if set(recorder_a.step_records[0]) != set(recorder_b.step_records[0]):
        print("[routing] capture unusable: the two runs recorded different router modules")
        return None, []

    flip_counts = []
    for rec_a, rec_b in zip(recorder_a.step_records, recorder_b.step_records):
        flips = 0
        for name, indices_a in rec_a.items():
            indices_b = rec_b[name]
            if indices_a.shape != indices_b.shape:
                flips += indices_a.numel()
                continue
            # indices are sorted within each token, so a plain compare is a
            # set comparison: expert order carries no semantics
            flips += int((indices_a != indices_b).any(dim=-1).sum())
        flip_counts.append(flips)

    for step, flips in enumerate(flip_counts):
        if flips:
            return step, flip_counts
    return None, flip_counts


def print_routing_flip_report(first_flip_step, flip_counts, num_steps):
    """Print a one-line summary of the routing comparison for the CI log."""
    if not flip_counts:
        return  # nothing was recorded (dense model or capture disabled): stay silent
    total = sum(flip_counts)
    if first_flip_step is None:
        if not total:
            print(f"[routing] {num_steps} steps: routing decisions identical in both runs")
        return
    flipped_steps = {step: flips for step, flips in enumerate(flip_counts) if flips}
    print(
        f"[routing] first routing flip at step {first_flip_step} of {num_steps}; "
        f"flipped (layer, token) pairs per step: {flipped_steps}"
    )


def compare_losses_with_flip_gate(expected_losses, actual_losses, first_flip_step, atol, rtol):
    """Compare the comparable prefix of two per-step loss traces.

    Returns True when the runs already disagreed on routing at step 0. Step 0
    is still compared there as a pure-forward sanity check: a near-tie flip
    moves the loss by far less than the node's tolerance, while a genuinely
    miscomputing kernel does not. The caller xfails after this returns, since
    every later step is legitimately divergent.
    """
    if first_flip_step is None:
        num_compared, extra_info = len(expected_losses), "[Loss]"
    elif first_flip_step == 0:
        num_compared = 1
        extra_info = "[Loss step 0, routing already flipped; forward sanity check]"
    else:
        num_compared = first_flip_step
        extra_info = f"[Loss steps 0..{first_flip_step - 1}, before the first routing flip]"
    assert_verbose_allclose(
        torch.tensor([expected_losses[:num_compared]]),
        torch.tensor([actual_losses[:num_compared]]),
        atol=atol,
        rtol=rtol,
        extra_info=extra_info,
    )
    return first_flip_step == 0


# Pre-tokenized dataset using Mistral-7B tokenizer used for convergence tests
DEFAULT_DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources/tiny_shakespeare_tokenized")

UNTOKENIZED_DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources/tiny_shakespeare.txt")

FAKE_CONFIGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resources/fake_configs")


@dataclass
class MiniModelConfig:
    liger_kernel_patch_func: callable
    liger_kernel_patch_revert_func: callable
    model_class: PreTrainedModel
    mini_model_config: PretrainedConfig


def simple_collate_fn(data: List[Dict[str, Any]]):
    """A basic collate function to use for DataLoader"""
    batch = {}

    input_ids = torch.stack([torch.tensor(item["input_ids"]) for item in data])
    attention_mask = torch.stack([torch.tensor(item["attention_mask"]) for item in data])
    labels = input_ids.clone()
    batch["input_ids"] = input_ids
    batch["attention_mask"] = attention_mask
    batch["labels"] = labels
    if version.parse("4.54.1") <= version.parse(transformers.__version__):
        shift_labels = nn.functional.pad(labels, (0, 1), value=-100)
        shift_labels = shift_labels[..., 1:].contiguous()
        batch["shift_labels"] = shift_labels

    return BatchEncoding(batch)


def multimodal_collate_fn(data: List[Dict[str, Any]]):
    """A collate function to use for DataLoader for multimodal models"""
    batch = {}
    keys = set(data[0].keys())

    input_ids = torch.cat([torch.tensor(item["input_ids"]) for item in data])
    keys.remove("input_ids")
    batch["input_ids"] = input_ids

    labels = input_ids.clone()
    batch["labels"] = labels
    if version.parse("4.54.1") <= version.parse(transformers.__version__):
        shift_labels = nn.functional.pad(labels, (0, 1), value=-100)
        shift_labels = shift_labels[..., 1:].contiguous()
        batch["shift_labels"] = shift_labels

    # Collate all other keys, e.g. pixel_values, attention_mask, image_grid_thw, etc
    for key in keys:
        batch[key] = torch.cat([item[key] for item in data])

    return BatchEncoding(batch)


def load_tokenizer_config(config_path: str) -> dict:
    """Load and process tokenizer configuration from a JSON file."""
    with open(config_path) as reader:
        tokenizer_config = json.load(reader)
    tokenizer_config["added_tokens_decoder"] = {
        k: AddedToken(**v) for k, v in tokenizer_config["added_tokens_decoder"].items()
    }
    return tokenizer_config


def load_image_processing_config(config_path: str) -> dict:
    """Load and process image processing configuration from a JSON file."""
    with open(config_path) as reader:
        image_processing_config = json.load(reader)
    return image_processing_config


def load_processor_config(config_path: str) -> dict:
    """Load and process processor configuration from a JSON file."""
    with open(config_path) as reader:
        processor_config = json.load(reader)
    return processor_config


def train_bpe_tokenizer(special_tokens: List[str], unk_token: str = "<|unk|>"):
    """
    Train a tokenizer using the BPE algorithm.

    Parameters:
    unk_token (str): The token to use for unknown tokens.
    special_tokens (List[str]): A list of special tokens to use.

    Returns:
    Tokenizer: The trained tokenizer.
    """
    # Add unk_token to special_tokens if not already present
    if unk_token not in special_tokens:
        special_tokens.append(unk_token)

    tokenizer = Tokenizer(BPE(unk_token=unk_token))
    trainer = BpeTrainer(special_tokens=special_tokens)

    tokenizer.pre_tokenizer = Whitespace()
    file = [UNTOKENIZED_DATASET_PATH]
    tokenizer.train(file, trainer)

    return tokenizer


def supports_bfloat16():
    if device == "cuda":
        return torch.cuda.get_device_capability() >= (8, 0)  # Ampere and newer
    elif device == "xpu":
        return True
    elif device == "npu":
        return True
    else:
        return False


# (dtype, rtol) for the collapse tests: fp32 must match fp64 closely, bf16 only to its own resolution.
COLLAPSE_DTYPES = [
    (torch.float32, 1e-4),
    pytest.param(
        torch.bfloat16,
        1e-2,
        marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this device"),
    ),
]


def is_torchvision_available():
    if importlib.util.find_spec("torchvision") is not None:
        return True
    else:
        return False


def revert_liger_kernel_to_granite(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Granite.
    """

    from transformers.models.granite import modeling_granite

    importlib.reload(modeling_granite)
    model_config.model_class = modeling_granite.GraniteForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_llama(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Llama.
    """

    from transformers.models.llama import modeling_llama

    importlib.reload(modeling_llama)
    model_config.model_class = modeling_llama.LlamaForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_smollm3(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to SmolLM3.
    """

    from transformers.models.smollm3 import modeling_smollm3

    importlib.reload(modeling_smollm3)
    model_config.model_class = modeling_smollm3.SmolLM3ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_mllama(model_config: MiniModelConfig, model_type: str = "causal_lm"):
    """
    Revert all Liger kernel patches applied to MLlama.
    """

    assert model_type in [
        "causal_lm",
        "conditional_generation",
    ], f'model_type must be "causal_lm" or "conditional_generation", Got: {model_type}'
    import torch.nn as nn

    from transformers.models.mllama import modeling_mllama

    importlib.reload(nn)
    importlib.reload(modeling_mllama)
    if model_type == "causal_lm":
        model_config.model_class = modeling_mllama.MllamaForCausalLM
    else:
        model_config.model_class = modeling_mllama.MllamaForConditionalGeneration

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_llama4(model_config: MiniModelConfig, model_type: str = "causal_lm"):
    """
    Revert all Liger kernel patches applied to Llama4.
    """

    assert model_type in [
        "causal_lm",
        "conditional_generation",
    ], f'model_type must be "causal_lm" or "conditional_generation", Got: {model_type}'
    import torch.nn as nn

    from transformers.models.llama4 import modeling_llama4

    importlib.reload(nn)
    importlib.reload(modeling_llama4)
    if model_type == "causal_lm":
        model_config.model_class = modeling_llama4.Llama4ForCausalLM
    else:
        model_config.model_class = modeling_llama4.Llama4ForConditionalGeneration

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_ministral(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Ministral.
    """

    from transformers.models.ministral import modeling_ministral

    importlib.reload(modeling_ministral)
    model_config.model_class = modeling_ministral.MinistralForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_mistral(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Mistral.
    """

    from transformers.models.mistral import modeling_mistral

    importlib.reload(modeling_mistral)
    model_config.model_class = modeling_mistral.MistralForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_mixtral(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Mixtral.
    """

    from transformers.models.mixtral import modeling_mixtral

    importlib.reload(modeling_mixtral)
    model_config.model_class = modeling_mixtral.MixtralForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_muse_glimmer(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to MuseGlimmer.
    """

    from transformers.models.muse_glimmer import modeling_muse_glimmer

    importlib.reload(modeling_muse_glimmer)
    model_config.model_class = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gemma(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Gemma.
    """

    from transformers.models.gemma import modeling_gemma

    importlib.reload(modeling_gemma)
    model_config.model_class = modeling_gemma.GemmaForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gemma2(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Gemma2.
    """

    from transformers.models.gemma2 import modeling_gemma2

    importlib.reload(modeling_gemma2)
    model_config.model_class = modeling_gemma2.Gemma2ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gemma3_text(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Gemma3.
    """

    from transformers.models.gemma3 import modeling_gemma3

    importlib.reload(modeling_gemma3)

    model_config.model_class = modeling_gemma3.Gemma3ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gemma4_text(model_config: MiniModelConfig):
    """Revert all Liger kernel patches applied to Gemma4 text model."""

    from transformers.models.gemma4 import modeling_gemma4

    # Only modeling_gemma4 needs reloading: the class-level swaps
    # (Gemma4RMSNorm, Gemma4TextMLP) are reassignments on this module, and
    # reloading resets them to the original HF classes. LigerRMSNormForGemma4
    # / LigerGEGLUMLPForGemma4 live in liger_kernel.transformers.* and do not
    # require reloading themselves.
    importlib.reload(modeling_gemma4)

    model_config.model_class = modeling_gemma4.Gemma4ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gemma4(model_config: MiniModelConfig):
    """Revert all Liger kernel patches applied to Gemma4 multimodal model."""

    from transformers.models.gemma4 import modeling_gemma4

    # Vision/audio towers are loaded via AutoModel.from_config, so their
    # module classes are polymorphic — no class-level swap to revert there.
    # Reloading modeling_gemma4 resets Gemma4RMSNorm / Gemma4TextMLP /
    # Gemma4ForConditionalGeneration.forward, which is the surface the
    # multimodal patch touches.
    importlib.reload(modeling_gemma4)
    model_config.model_class = modeling_gemma4.Gemma4ForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gemma3(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Gemma3.
    """

    from transformers.models.gemma3 import modeling_gemma3
    from transformers.models.siglip import modeling_siglip

    importlib.reload(modeling_gemma3)
    importlib.reload(modeling_siglip)
    model_config.model_class = modeling_gemma3.Gemma3ForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_Paligemma(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Paligemma.
    """

    from transformers.models.gemma import modeling_gemma
    from transformers.models.gemma2 import modeling_gemma2
    from transformers.models.paligemma import modeling_paligemma
    from transformers.models.siglip import modeling_siglip

    importlib.reload(modeling_gemma)
    importlib.reload(modeling_gemma2)
    importlib.reload(modeling_paligemma)
    importlib.reload(modeling_siglip)
    model_config.model_class = modeling_paligemma.PaliGemmaForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen2(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen2.
    """

    from transformers.models.qwen2 import modeling_qwen2

    importlib.reload(modeling_qwen2)
    model_config.model_class = modeling_qwen2.Qwen2ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen3.
    """
    from transformers.models.qwen3 import modeling_qwen3

    importlib.reload(modeling_qwen3)
    model_config.model_class = modeling_qwen3.Qwen3ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3_moe(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen3 MoE.
    """
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    importlib.reload(modeling_qwen3_moe)
    model_config.model_class = modeling_qwen3_moe.Qwen3MoeForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_gpt_oss(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to GPT-OSS.
    """
    from transformers.models.gpt_oss import modeling_gpt_oss

    importlib.reload(modeling_gpt_oss)
    model_config.model_class = modeling_gpt_oss.GptOssForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen2_vl(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen2-VL.
    """
    from transformers.models.qwen2_vl import modeling_qwen2_vl

    importlib.reload(modeling_qwen2_vl)
    model_config.model_class = modeling_qwen2_vl.Qwen2VLForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen2_5_vl(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen2.5-VL.
    """
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl

    importlib.reload(modeling_qwen2_5_vl)
    model_config.model_class = modeling_qwen2_5_vl.Qwen2_5_VLForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3_vl(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen3-VL.
    """
    from transformers.models.qwen3_vl import modeling_qwen3_vl

    importlib.reload(modeling_qwen3_vl)
    model_config.model_class = modeling_qwen3_vl.Qwen3VLForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3_vl_moe(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen3-VL-MoE.
    """
    from transformers.models.qwen3_vl_moe import modeling_qwen3_vl_moe

    importlib.reload(modeling_qwen3_vl_moe)
    model_config.model_class = modeling_qwen3_vl_moe.Qwen3VLMoeForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_phi3(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Phi3.
    """

    from transformers.models.phi3 import modeling_phi3

    importlib.reload(modeling_phi3)
    model_config.model_class = modeling_phi3.Phi3ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_pixtral(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Pixtral.
    """
    from transformers.models.pixtral import modeling_pixtral

    importlib.reload(modeling_pixtral)
    model_config.model_class = modeling_pixtral.PixtralVisionModel
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_olmo2(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Olmo2.
    """

    from transformers.models.olmo2 import modeling_olmo2

    importlib.reload(modeling_olmo2)
    model_config.model_class = modeling_olmo2.Olmo2ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_olmo3(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Olmo3.
    """

    from transformers.models.olmo3 import modeling_olmo3

    importlib.reload(modeling_olmo3)
    model_config.model_class = modeling_olmo3.Olmo3ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_glm4(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Glm4.
    """

    from transformers.models.glm4 import modeling_glm4

    importlib.reload(modeling_glm4)
    model_config.model_class = modeling_glm4.Glm4ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_glm4v(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Glm4v.
    """

    from transformers.models.glm4v import modeling_glm4v

    importlib.reload(modeling_glm4v)
    model_config.model_class = modeling_glm4v.Glm4vForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_glm4v_moe(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Glm4v_MoE.
    """

    from transformers.models.glm4v_moe import modeling_glm4v_moe

    importlib.reload(modeling_glm4v_moe)
    model_config.model_class = modeling_glm4v_moe.Glm4vMoeForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_llava(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to llava.
    """

    from transformers.models.llama import modeling_llama
    from transformers.models.llava import modeling_llava

    # Note: Do NOT reload modeling_clip as it breaks CLIPVisionModel's
    # output_hidden_states functionality in transformers v5.
    # Liger kernel does not patch modeling_clip when model=None.
    importlib.reload(modeling_llava)
    importlib.reload(modeling_llama)

    model_config.model_class = modeling_llava.LlavaForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_internvl(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to InternVL.
    """
    from transformers.models.internvl import modeling_internvl
    from transformers.models.qwen2 import modeling_qwen2

    importlib.reload(modeling_internvl)
    importlib.reload(modeling_qwen2)

    model_config.model_class = modeling_internvl.InternVLForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_smolvlm2(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to SmolVLM2.
    """
    import torch.nn as nn

    from transformers.models.llama import modeling_llama
    from transformers.models.smolvlm import modeling_smolvlm

    importlib.reload(nn)
    importlib.reload(modeling_smolvlm)
    importlib.reload(modeling_llama)

    model_config.model_class = modeling_smolvlm.SmolVLMForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_falcon_h1(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to FalconH1.
    """

    from transformers.models.falcon_h1 import modeling_falcon_h1

    importlib.reload(modeling_falcon_h1)
    model_config.model_class = modeling_falcon_h1.FalconH1ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3_next(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Qwen3Next.
    """

    from transformers.models.qwen3_next import modeling_qwen3_next

    importlib.reload(modeling_qwen3_next)
    model_config.model_class = modeling_qwen3_next.Qwen3NextForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3_5(model_config: MiniModelConfig, model_type: str = "causal_lm"):
    """
    Revert all Liger kernel patches applied to Qwen3.5 dense.
    """

    assert model_type in [
        "causal_lm",
        "conditional_generation",
    ], f'model_type must be "causal_lm" or "conditional_generation", Got: {model_type}'

    import torch.nn as nn

    from transformers.models.qwen3_5 import modeling_qwen3_5

    importlib.reload(nn)
    importlib.reload(modeling_qwen3_5)
    if model_type == "causal_lm":
        model_config.model_class = modeling_qwen3_5.Qwen3_5ForCausalLM
    else:
        model_config.model_class = modeling_qwen3_5.Qwen3_5ForConditionalGeneration

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_qwen3_5_moe(model_config: MiniModelConfig, model_type: str = "causal_lm"):
    """
    Revert all Liger kernel patches applied to Qwen3.5 MoE.
    """

    assert model_type in [
        "causal_lm",
        "conditional_generation",
    ], f'model_type must be "causal_lm" or "conditional_generation", Got: {model_type}'

    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe

    importlib.reload(modeling_qwen3_5_moe)
    if model_type == "causal_lm":
        model_config.model_class = modeling_qwen3_5_moe.Qwen3_5MoeForCausalLM
    else:
        model_config.model_class = modeling_qwen3_5_moe.Qwen3_5MoeForConditionalGeneration
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_hunyuan_v1(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Hunyuanv1.
    """
    from transformers.models.hunyuan_v1_dense import modeling_hunyuan_v1_dense

    importlib.reload(modeling_hunyuan_v1_dense)
    model_config.model_class = modeling_hunyuan_v1_dense.HunYuanDenseV1ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_hunyuan_v1_moe(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Hunyuanv1 MoE.
    """
    from transformers.models.hunyuan_v1_moe import modeling_hunyuan_v1_moe

    importlib.reload(modeling_hunyuan_v1_moe)
    model_config.model_class = modeling_hunyuan_v1_moe.HunYuanMoEV1ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_deepseek_v2(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to DeepSeek-V2.
    """
    from transformers.models.deepseek_v2 import modeling_deepseek_v2

    importlib.reload(modeling_deepseek_v2)
    model_config.model_class = modeling_deepseek_v2.DeepseekV2ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_deepseek_v3(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to DeepSeek-V3.
    """
    from transformers.models.deepseek_v3 import modeling_deepseek_v3

    importlib.reload(modeling_deepseek_v3)
    model_config.model_class = modeling_deepseek_v3.DeepseekV3ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_deepseek_v4(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to DeepSeek-V4.
    """
    from transformers.models.deepseek_v4 import modeling_deepseek_v4

    importlib.reload(modeling_deepseek_v4)
    model_config.model_class = modeling_deepseek_v4.DeepseekV4ForCausalLM

    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_exaone4(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to EXAONE4.
    """
    from transformers.models.exaone4 import modeling_exaone4

    importlib.reload(modeling_exaone4)
    model_config.model_class = modeling_exaone4.Exaone4ForCausalLM
    print("Liger kernel patches have been reverted.")


def revert_liger_kernel_to_nemotron(model_config: MiniModelConfig):
    """
    Revert all Liger kernel patches applied to Nemotron.
    """
    from transformers.models.nemotron import modeling_nemotron

    importlib.reload(modeling_nemotron)
    model_config.model_class = modeling_nemotron.NemotronForCausalLM
    print("Liger kernel patches have been reverted.")


class HFAlignmentLoss:
    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.1,
        ignore_index: int = -100,
        use_ref_model: bool = False,
        unpaired: bool = False,
        compute_nll_loss: bool = True,
        **kwargs,
    ):
        self.alpha = alpha
        self.beta = beta
        self.ignore_index = ignore_index
        self.use_ref_model = use_ref_model
        self.unpaired = unpaired
        self.compute_nll_loss = compute_nll_loss

    @abstractmethod
    def alignment_loss(self):
        pass

    def get_batch_logps(
        self,
        logits: torch.FloatTensor,
        labels: torch.LongTensor,
        average_log_prob: bool = False,
    ) -> torch.FloatTensor:
        """Compute the log probabilities of the given labels under the given logits.

        Args:
            logits: Logits of the model (unnormalized). Shape: (batch_size, sequence_length, vocab_size)
            labels: Labels for which to compute the log probabilities. Label tokens with a value of ignore_index are ignored. Shape: (batch_size, sequence_length)
            average_log_prob: If True, return the average log probability per (non-masked) token. Otherwise, return the sum of the log probabilities of the (non-masked) tokens.
            is_encoder_decoder: Whether the model is an encoder-decoder model.
        Returns:
            A tensor of shape (batch_size,) containing the average/sum log probabilities of the given labels under the given logits.
        """
        if logits.shape[:-1] != labels.shape:
            raise ValueError("Logits (batch and sequence length dim) and labels must have the same shape.")

        loss_mask = labels != self.ignore_index

        # dummy token; we'll ignore the losses on these tokens later
        labels = torch.where(labels == self.ignore_index, 0, labels)

        per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)

        if average_log_prob:
            return (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1)
        else:
            return (per_token_logps * loss_mask).sum(-1)

    def get_ref_logps(
        self,
        ref_input: torch.FloatTensor,
        ref_weight: torch.FloatTensor,
        target: torch.LongTensor,
        ref_bias: torch.FloatTensor,
        average_log_prob: bool = True,
        preference_labels: torch.Tensor = None,
    ):
        """Compute the log probabilities of the given labels under the given reference model."""

        with torch.no_grad():
            ref_logits = ref_input @ ref_weight.t()
            if ref_bias is not None:
                ref_logits = ref_logits + ref_bias
            ref_all_logps = self.get_batch_logps(ref_logits, target, average_log_prob=average_log_prob)

            if self.unpaired and preference_labels is not None:
                # Split based on preference labels
                return (
                    ref_all_logps[preference_labels],
                    ref_all_logps[~preference_labels],
                )
            else:
                # Original paired behavior - split in half
                return (
                    ref_all_logps[: ref_input.shape[0] // 2],
                    ref_all_logps[ref_input.shape[0] // 2 :],
                )

    def concatenated_forward(
        self,
        _input: torch.FloatTensor,
        weight: torch.FloatTensor,
        target: torch.LongTensor,
        bias: Optional[torch.FloatTensor] = None,
        average_log_prob: bool = True,
        preference_labels: torch.Tensor = None,
        nll_target: Optional[torch.LongTensor] = None,
    ) -> Tuple[torch.FloatTensor, torch.FloatTensor, torch.FloatTensor, torch.FloatTensor]:
        """Run the given model on the given batch of inputs, concatenating the chosen and rejected inputs together.

        We do this to avoid doing two forward passes, because it's faster for FSDP.
        """
        len_chosen = _input.shape[0] // 2

        outputs = _input @ weight.t()
        if bias is not None:
            outputs = outputs + bias
        all_logits = outputs.float()

        def cross_entropy_loss(logits, labels):
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.ignore_index)
            logits = logits.view(-1, logits.shape[-1])
            labels = labels.view(-1)
            # Enable model parallelism
            labels = labels.to(logits.device)
            loss = loss_fct(logits, labels)
            return loss

        labels = nll_target if nll_target is not None else target
        chosen_nll_loss = torch.tensor(0.0, device=all_logits.device)
        if self.compute_nll_loss:
            chosen_nll_loss = cross_entropy_loss(all_logits[:len_chosen], labels[:len_chosen])

        all_logps = self.get_batch_logps(
            all_logits,
            target,
            average_log_prob=average_log_prob,
        )

        if self.unpaired and preference_labels is not None:
            # Split based on labels tensor
            chosen_logps = all_logps[preference_labels]
            rejected_logps = all_logps[~preference_labels]
            chosen_logits = all_logits[preference_labels]
            rejected_logits = all_logits[~preference_labels]
        else:
            # Original paired behavior - split in half
            len_chosen = _input.shape[0] // 2
            chosen_logps = all_logps[:len_chosen]
            rejected_logps = all_logps[len_chosen:]
            chosen_logits = all_logits[:len_chosen]
            rejected_logits = all_logits[len_chosen:]

        return (
            chosen_logps,
            rejected_logps,
            chosen_logits,
            rejected_logits,
            chosen_nll_loss,
        )

    def get_batch_loss_metrics(
        self,
        weight: torch.FloatTensor,
        _input: torch.FloatTensor,
        target: torch.LongTensor,
        bias: torch.FloatTensor = None,
        ref_input: torch.FloatTensor = None,
        ref_weight: torch.FloatTensor = None,
        ref_bias: torch.FloatTensor = None,
        average_log_prob: bool = True,
        preference_labels: torch.Tensor = None,
        nll_target: torch.LongTensor = None,
        **loss_kwargs,
    ):
        """Compute the loss metrics for the given batch of inputs for train or test."""
        forward_output = self.concatenated_forward(
            _input, weight, target, bias, average_log_prob, preference_labels, nll_target
        )
        (
            policy_chosen_logps,
            policy_rejected_logps,
            policy_chosen_logits,
            policy_rejected_logits,
            policy_nll_loss,
        ) = forward_output[:5]

        if self.use_ref_model:
            ref_chosen_logps, ref_rejected_logps = self.get_ref_logps(
                ref_input,
                ref_weight,
                target,
                ref_bias,
                average_log_prob,
                preference_labels,
            )
            loss_kwargs["ref_chosen_logps"] = ref_chosen_logps
            loss_kwargs["ref_rejected_logps"] = ref_rejected_logps
        alignment_loss_outputs = self.alignment_loss(policy_chosen_logps, policy_rejected_logps, **loss_kwargs)
        if isinstance(alignment_loss_outputs, tuple):
            losses, *aggregated_aux_outputs = alignment_loss_outputs
        else:
            losses, aggregated_aux_outputs = alignment_loss_outputs, []

        loss = policy_nll_loss * self.alpha + losses.mean()

        if not self.unpaired:
            return_vars = (
                policy_chosen_logps,
                policy_rejected_logps,
                policy_chosen_logits.detach().mean(),
                policy_rejected_logits.detach().mean(),
                policy_nll_loss,
            )
            return loss, (*return_vars, *aggregated_aux_outputs)
        else:
            return_vars = (
                policy_chosen_logps.detach().sum(),
                policy_rejected_logps.detach().sum(),
                policy_chosen_logits.detach().sum(),
                policy_rejected_logits.detach().sum(),
            )
            return loss, (*return_vars, *aggregated_aux_outputs)


class HFDistillationLoss:
    def __init__(
        self,
        weight_hard_loss: float = 0.5,
        weight_soft_loss: float = 0.5,
        ignore_index: int = -100,
        temperature: float = 1,
    ):
        self.weight_hard_loss = weight_hard_loss
        self.weight_soft_loss = weight_soft_loss
        self.ignore_index = ignore_index
        self.temperature = temperature

    @abstractmethod
    def distillation_loss(self, student_logits, teacher_logits, **loss_kwargs):
        """Abstract method for computing distillation loss."""
        pass

    def concatenated_forward(
        self,
        student_input: torch.FloatTensor,
        student_weight: torch.FloatTensor,
        teacher_input: torch.FloatTensor,
        teacher_weight: torch.FloatTensor,
        target: torch.LongTensor,
        student_bias: torch.FloatTensor = None,
        teacher_bias: torch.FloatTensor = None,
    ) -> Tuple[
        torch.FloatTensor,
        torch.FloatTensor,
        torch.FloatTensor,
        torch.FloatTensor,
        torch.FloatTensor,
    ]:
        """Compute forward pass for both student and teacher models."""

        student_batch_seq_len_size, student_hidden_size = student_input.shape
        student_input_reshaped = student_input.view(-1, student_hidden_size)
        teacher_batch_seq_len_size, teacher_hidden_size = teacher_input.shape
        teacher_input_reshaped = teacher_input.view(-1, teacher_hidden_size)

        student_outputs = student_input_reshaped @ student_weight.t()
        if student_bias is not None:
            student_outputs = student_outputs + student_bias

        with torch.no_grad():
            teacher_outputs = teacher_input_reshaped @ teacher_weight.t()
            if teacher_bias is not None:
                teacher_outputs = teacher_outputs + teacher_bias

        student_logits = student_outputs.view(student_batch_seq_len_size, -1).float()
        teacher_logits = teacher_outputs.view(teacher_batch_seq_len_size, -1).float()

        if torch.all(target == self.ignore_index):
            return torch.tensor(0.0)

        def cross_entropy_loss(logits, labels):
            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss(ignore_index=self.ignore_index)
            logits = logits.view(-1, logits.shape[-1])
            labels = labels.view(-1)
            # Enable model parallelism
            labels = labels.to(logits.device)
            loss = loss_fct(logits, labels)
            return loss

        labels = target
        ce_loss = cross_entropy_loss(
            student_logits.view(-1, student_logits.shape[-1]),
            labels.view(-1),
        )

        return (
            student_logits,
            teacher_logits,
            ce_loss,
        )

    def get_batch_loss_metrics(
        self,
        student_input: torch.FloatTensor,
        student_weight: torch.FloatTensor,
        teacher_input: torch.FloatTensor,
        teacher_weight: torch.FloatTensor,
        target: torch.LongTensor,
        student_bias: torch.FloatTensor = None,
        teacher_bias: torch.FloatTensor = None,
        **loss_kwargs,
    ):
        """Compute the distillation loss metrics for the given batch."""
        forward_output = self.concatenated_forward(
            student_input,
            student_weight,
            teacher_input,
            teacher_weight,
            target,
            student_bias,
            teacher_bias,
        )
        (
            student_logits,
            teacher_logits,
            hard_loss,
        ) = forward_output

        student_logits /= self.temperature
        teacher_logits /= self.temperature

        soft_loss = self.distillation_loss(
            student_logits, teacher_logits, target=target, ignore_index=self.ignore_index, **loss_kwargs
        )
        # full loss
        loss = self.weight_hard_loss * hard_loss + self.weight_soft_loss * soft_loss
        return loss
