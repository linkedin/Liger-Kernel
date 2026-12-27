"""Device-aware shared-memory budget checks for CuTe DSL backends.

Data-center Hopper/Blackwell GPUs (sm_90, sm_100, sm_103) expose 227 KB
(232,448 B) of opt-in dynamic shared memory per CTA, whereas workstation and
consumer Blackwell GPUs (sm_120, sm_121) expose 99 KB (101,376 B). Kernels
that stage full rows in shared memory (e.g. double-buffered norm backwards,
KL-div forward, softmax backward) fail to compile or launch when their allocation exceeds
the active device's opt-in capacity.
"""

import functools
import math

from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import torch

from liger_kernel.ops._nvidia_shared import CASTING_MODE_GEMMA as _CASTING_MODE_GEMMA

_DEFAULT_SMEM_BYTES = 48 * 1024


@functools.cache
def get_device_max_smem_bytes(device_index: int) -> int:
    """Return the per-CTA opt-in shared memory limit in bytes for a CUDA device."""
    props = torch.cuda.get_device_properties(device_index)
    optin = getattr(props, "shared_memory_per_block_optin", None)
    if optin is not None:
        return int(optin)
    return int(getattr(props, "shared_memory_per_block", _DEFAULT_SMEM_BYTES))


def device_max_smem_bytes(device: torch.device) -> int:
    """Resolve ``device`` to an index and return its per-CTA opt-in SMEM limit."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return get_device_max_smem_bytes(idx)


def should_promote_gemma_fp32(
    casting_mode: Union[int, str],
    x: torch.Tensor,
    *other_tensors: Optional[torch.Tensor],
) -> bool:
    """Return ``True`` when mixed-dtype Gemma promotion widens inputs to fp32 host-side."""
    if casting_mode not in ("gemma", _CASTING_MODE_GEMMA) or x.dtype == torch.float32:
        return False
    is_uniform_2b = x.dtype in (torch.float16, torch.bfloat16) and all(
        t is None or t.dtype == x.dtype for t in other_tensors
    )
    return not is_uniform_2b


def _lookup_threshold(value: int, table: Sequence[Tuple[int, int]], default: int) -> int:
    for limit, result in table:
        if value <= limit:
            return result
    return default


def estimate_reduction_smem_bytes(
    N: int,
    staged_elem_sizes: Sequence[int],
    *,
    largest_elem_size: int,
    threads_per_row: int,
    num_threads: int,
    cluster_n: int,
    tensor_stages: int = 1,
    reduction_stages: int = 1,
    is_persistent: bool = False,
) -> int:
    """Compute the SMEM bytes allocated by a ``ReductionBase`` CuTe DSL kernel."""
    vecsize = math.gcd(N, 16 // largest_elem_size)
    num_blocks_n = (N // vecsize + threads_per_row * cluster_n - 1) // (threads_per_row * cluster_n)
    tile_n = vecsize * num_blocks_n * threads_per_row
    rows_per_cta = num_threads // threads_per_row
    tensor_bytes = rows_per_cta * tile_n * sum(staged_elem_sizes) * tensor_stages
    num_warps = num_threads // 32
    reduction_bytes = num_warps * cluster_n * reduction_stages * 4
    mbar_bytes = (reduction_stages * (2 if is_persistent else 1) * 8) if cluster_n > 1 else 0
    return tensor_bytes + reduction_bytes + mbar_bytes


def norm_bwd_smem_bytes(N: int, elem_size: int, largest_elem_size: int) -> int:
    """SMEM bytes for ``_LigerRMSNormCuTeDSLBackward`` / ``_LigerLayerNormCuTeDSLBackward``."""
    # Mirrors _threads_per_row() and _set_cluster_n() in rms_norm.py / layer_norm.py.
    num_threads = 128 if N <= 4096 else 256
    threads_per_row = _lookup_threshold(N, ((64, 8), (128, 16), (256, 32), (512, 64), (4096, 128)), 256)
    cluster_n = _lookup_threshold(N, ((8 * 1024, 1), (16 * 1024, 2), (32 * 1024, 4), (64 * 1024, 8)), 16)
    return estimate_reduction_smem_bytes(
        N,
        (elem_size, elem_size),
        largest_elem_size=largest_elem_size,
        threads_per_row=threads_per_row,
        num_threads=num_threads,
        cluster_n=cluster_n,
        tensor_stages=2,
        reduction_stages=2,
        is_persistent=True,
    )


def kl_div_fwd_smem_bytes(V: int, y_pred_elem_size: int, y_true_elem_size: int) -> int:
    """SMEM bytes for ``_LigerKLDivCuTeDSLForward``."""
    # Mirrors _LigerKLDivCuTeDSLForward; loss_per_row is fp32, so vecsize is capped by >=4 B.
    num_threads = 128 if V <= 16384 else 256
    threads_per_row = _lookup_threshold(V, ((64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)), 256)
    return estimate_reduction_smem_bytes(
        V,
        (y_pred_elem_size, y_true_elem_size),
        largest_elem_size=max(y_pred_elem_size, y_true_elem_size, 4),
        threads_per_row=threads_per_row,
        num_threads=num_threads,
        cluster_n=1,
    )


def softmax_bwd_smem_bytes(N: int, elem_size: int) -> int:
    """SMEM bytes for ``_LigerSoftmaxCuTeDSLBackward``."""
    # Mirrors _LigerSoftmaxCuTeDSLBackward._threads_per_row() and _set_cluster_n().
    if elem_size == 4:
        num_threads = 128 if N <= 8192 else 256
        threads_per_row = _lookup_threshold(N, ((64, 8), (128, 16), (3072, 32), (6144, 64), (8192, 128)), 256)
    else:
        num_threads = 128
        threads_per_row = _lookup_threshold(N, ((64, 8), (128, 16), (3072, 32), (6144, 64), (16384, 128)), 128)
    cluster_n = _lookup_threshold(N, ((16 * 1024, 1), (32 * 1024, 2), (64 * 1024, 4), (128 * 1024, 8)), 16)
    return estimate_reduction_smem_bytes(
        N,
        (elem_size, elem_size),
        largest_elem_size=elem_size,
        threads_per_row=threads_per_row,
        num_threads=num_threads,
        cluster_n=cluster_n,
    )


def check_smem_budget(required_bytes: int, device: torch.device, label: str) -> Optional[str]:
    """Return a fallback reason if ``required_bytes`` exceeds the device SMEM cap."""
    cap = device_max_smem_bytes(device)
    if required_bytes > cap:
        return f"{label} requires {required_bytes} B shared memory, exceeding device limit {cap} B"
    return None


def _needs_backward(*tensors: Optional[torch.Tensor]) -> bool:
    return torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)


def _raise_if_exceeded(reason: Optional[str]) -> None:
    if reason is not None:
        raise RuntimeError(f"cuTeDSL {reason}. Use impl='nvidia-triton' for wider rows.")


def check_rms_norm_bwd_smem(
    x: torch.Tensor, weight: Optional[torch.Tensor], casting_mode: Union[int, str]
) -> Optional[str]:
    """Entry-point SMEM budget check for CuTe DSL ``rms_norm``."""
    if not _needs_backward(x, weight):
        return None
    bwd_es = 4 if should_promote_gemma_fp32(casting_mode, x, weight) else x.element_size()
    largest_es = max(bwd_es, weight.element_size() if weight is not None else bwd_es)
    return check_smem_budget(
        norm_bwd_smem_bytes(x.shape[-1], bwd_es, largest_es),
        x.device,
        f"rms_norm backward (N={x.shape[-1]}, elem={bwd_es}B)",
    )


def check_fused_add_rms_norm_bwd_smem(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, casting_mode: Union[int, str]
) -> Optional[str]:
    """Entry-point SMEM budget check for CuTe DSL ``fused_add_rms_norm``."""
    if not _needs_backward(x, residual, weight):
        return None
    # Forward casts saved residual S back to X.dtype, so backward stages X.element_size();
    # only W_kernel stays fp32 under mixed-dtype Gemma promotion.
    w_es = 4 if should_promote_gemma_fp32(casting_mode, x, weight, residual) else weight.element_size()
    largest_es = max(x.element_size(), w_es)
    return check_smem_budget(
        norm_bwd_smem_bytes(x.shape[-1], x.element_size(), largest_es),
        x.device,
        f"fused_add_rms_norm backward (N={x.shape[-1]}, elem={x.element_size()}B)",
    )


def check_layer_norm_bwd_smem(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> Optional[str]:
    """Entry-point SMEM budget check for CuTe DSL ``layer_norm``."""
    if not _needs_backward(x, weight, bias):
        return None
    es = x.element_size()
    return check_smem_budget(
        norm_bwd_smem_bytes(x.shape[-1], es, max(es, weight.element_size())),
        x.device,
        f"layer_norm backward (N={x.shape[-1]}, elem={es}B)",
    )


def enforce_norm_bwd_smem(op_name: str, x_flat: torch.Tensor, weight: Optional[torch.Tensor] = None) -> None:
    """Launcher SMEM guard for norm backward kernels using finalized tensor dtypes."""
    es = x_flat.element_size()
    largest_es = max(es, weight.element_size() if weight is not None else es)
    _raise_if_exceeded(
        check_smem_budget(
            norm_bwd_smem_bytes(x_flat.shape[-1], es, largest_es),
            x_flat.device,
            f"{op_name} backward (N={x_flat.shape[-1]}, elem={es}B)",
        )
    )


def check_kl_div_fwd_smem(y_pred: torch.Tensor, y_true: torch.Tensor) -> Optional[str]:
    """Entry-point SMEM budget check for CuTe DSL ``kl_div``."""
    V = y_pred.shape[-1]
    return check_smem_budget(
        kl_div_fwd_smem_bytes(V, y_pred.element_size(), y_true.element_size()),
        y_pred.device,
        f"kl_div forward (V={V}, elems={y_pred.element_size()}B+{y_true.element_size()}B)",
    )


def enforce_kl_div_fwd_smem(y_pred: torch.Tensor, y_true: torch.Tensor) -> None:
    """Launcher SMEM guard for CuTe DSL ``kl_div`` forward."""
    _raise_if_exceeded(check_kl_div_fwd_smem(y_pred, y_true))


def check_softmax_bwd_smem(x: torch.Tensor) -> Optional[str]:
    """Entry-point SMEM budget check for CuTe DSL ``softmax``."""
    if not _needs_backward(x):
        return None
    es = x.element_size()
    return check_smem_budget(
        softmax_bwd_smem_bytes(x.shape[-1], es),
        x.device,
        f"softmax backward (N={x.shape[-1]}, elem={es}B)",
    )


def enforce_softmax_bwd_smem(y_flat: torch.Tensor) -> None:
    """Launcher SMEM guard for CuTe DSL ``softmax`` backward."""
    es = y_flat.element_size()
    _raise_if_exceeded(
        check_smem_budget(
            softmax_bwd_smem_bytes(y_flat.shape[-1], es),
            y_flat.device,
            f"softmax backward (N={y_flat.shape[-1]}, elem={es}B)",
        )
    )
