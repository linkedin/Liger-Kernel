"""
Tree attention as a Hugging Face attention implementation, a drop-in for a model's existing attention.

``register_liger_tree_attention()`` registers it under ``"liger_tree"``; then
``model.set_attn_implementation("liger_tree")`` (or ``from_pretrained(..., attn_implementation="liger_tree")``) swaps
it in for every attention layer of the model. It runs, from what the forward is given:

- a prefix-tree-packed row (TRL's ``TreeRow.pack`` keyword arguments ``tree_cu_seqlens_q`` and ``tree_segment_parents``):
  each segment attends to its own earlier tokens and to all of its ancestors, without gathering any K/V;
- a padding-free packed batch (transformers' ``cu_seq_lens_q`` / ``cu_seq_lens_k``, as ``DataCollatorWithFlattening``
  produces them): causal attention within each sequence;
- an unpadded batch: causal attention within each row;
- a decoding step with a KV cache (one query token per row): plain attention over the cache, through SDPA;
- non-causal attention (``is_causal=False``, e.g. a vision tower): through SDPA, unless it is packed, which is refused.

Padded batches are refused: pack them instead, as above.

To split a long row over GPUs (context parallel, or Ulysses sequence parallel), build the row's metadata once with
``build_tree_attention_metadata(cu_seqlens, parents, n_tokens, cp_group=...)`` (or ``sp_group=...``) from the whole
row's tree, feed each rank its contiguous ``n_tokens / P`` tokens (``input_ids`` and tree ``position_ids``), and pass
the metadata to the model as ``tree_attention_metadata``.
"""

from typing import Callable
from typing import Optional

import torch

from transformers import AttentionInterface
from transformers.integrations.flash_attention import get_target_dtype
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface

from liger_kernel.ops import LigerTreeAttentionFunction
from liger_kernel.ops.tree_attention import TreeAttentionMetadata
from liger_kernel.ops.tree_attention import build_tree_attention_metadata

LIGER_TREE_ATTENTION = "liger_tree"
_PADDED_BATCH_ERROR = (
    "liger tree attention does not support padded batches; pack them padding-free instead "
    "(e.g. transformers' DataCollatorWithFlattening, or TRL's tree packing)"
)


_last_row = None  # (cu_seqlens, parents, (their versions, n_tokens), metadata) of the last packed row


def _shared_metadata(cu_seqlens, parents, n_tokens):
    """The row's metadata, built by the first layer of a forward and shared by the others, which get the same tensors."""
    global _last_row
    # inference tensors have no version to tell whether they changed in place, so their metadata is not cached
    cacheable = not (cu_seqlens.is_inference() or (parents is not None and parents.is_inference()))
    if cacheable:
        versions = (cu_seqlens._version, None if parents is None else parents._version, n_tokens)
    last = _last_row
    if cacheable and last is not None and last[0] is cu_seqlens and last[1] is parents and last[2] == versions:
        return last[3]
    roots = parents
    if roots is None:
        roots = torch.full((cu_seqlens.numel() - 1,), -1, dtype=torch.int32, device=cu_seqlens.device)
    meta = build_tree_attention_metadata(cu_seqlens, roots, n_tokens)
    if cacheable:
        _last_row = (cu_seqlens, parents, versions, meta)
    return meta


def _row_metadata(query, kwargs, tree_attention_metadata):
    """The packed row's tree, or `None` for a batch that is not one packed row."""
    if tree_attention_metadata is not None:
        return tree_attention_metadata
    n_tokens = query.shape[2]
    if kwargs.get("tree_cu_seqlens_q") is not None:
        return _shared_metadata(kwargs["tree_cu_seqlens_q"], kwargs["tree_segment_parents"], n_tokens)
    cu_seqlens = kwargs.get("cu_seq_lens_q")
    if cu_seqlens is not None:
        cu_seqlens_k = kwargs.get("cu_seq_lens_k")
        if cu_seqlens_k is not None and cu_seqlens_k is not cu_seqlens and not torch.equal(cu_seqlens, cu_seqlens_k):
            raise NotImplementedError("liger tree attention needs the same query and key sequences")
        return _shared_metadata(cu_seqlens, None, n_tokens)
    return None


def liger_tree_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    *,
    tree_attention_metadata: Optional[TreeAttentionMetadata] = None,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    s_aux: Optional[torch.Tensor] = None,
    is_causal: Optional[bool] = None,
    indices: Optional[torch.Tensor] = None,
    position_bias: Optional[torch.Tensor] = None,
    **kwargs,
):
    """
    Attention in the `AttentionInterface` signature (see the module docstring for the inputs it takes).

    Args:
        query, key, value: `(B, H, L, D)`; a packed row is one batch element.
        tree_attention_metadata: a packed row's [`TreeAttentionMetadata`], needed to split the row over a `cp_group` /
            `sp_group`. Without it, the first layer builds it from `tree_cu_seqlens_q` and `tree_segment_parents` (or
            `cu_seq_lens_q`), on the GPU and without a host sync, and the other layers reuse it.
        scaling: softmax scale, `1 / sqrt(D)` when `None`.
        sliding_window: window in positions, as transformers passes it to FlashAttention.
        is_causal: `module.is_causal` when `None`, as in transformers.

    Returns:
        `(B, L, H, D)` attention output, and `None` attention weights.
    """
    if s_aux is not None:
        raise NotImplementedError("liger tree attention does not support attention sinks")
    if indices is not None:
        raise NotImplementedError("liger tree attention does not support indexed (sparse) attention")
    if position_bias is not None:
        raise NotImplementedError("liger tree attention does not support a position bias")
    if attention_mask is not None and attention_mask.dim() == 2:
        # registered with a flash-attention style mask interface instead of ours, a 2D mask means padded rows
        raise NotImplementedError(_PADDED_BATCH_ERROR)
    if is_causal is None:
        is_causal = getattr(module, "is_causal", True)
    if not is_causal:
        if tree_attention_metadata is not None or any(
            kwargs.get(name) is not None for name in ("tree_cu_seqlens_q", "cu_seq_lens_q")
        ):
            raise NotImplementedError("liger tree attention does not support packed non-causal attention")
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, is_causal=False)
    batch, _, q_len, _ = query.shape
    if q_len != key.shape[2]:
        if q_len == 1:  # a decoding step over a KV cache: the query sees every cached key
            return sdpa_attention_forward(module, query, key, value, None, scaling=scaling, is_causal=False)
        raise NotImplementedError("liger tree attention does not support chunked prefill over a KV cache")

    # under autocast the heads can come in different dtypes
    dtype = get_target_dtype(query, module) or query.dtype
    query, key, value = (x.to(dtype) for x in (query, key, value))

    meta = _row_metadata(query, kwargs, tree_attention_metadata)
    if meta is not None:
        if batch != 1:
            raise ValueError(f"a packed row is one batch element, got a batch of {batch}")
        # (1, H, N, D) -> (N, H, D) views; the kernels take the strides as they are
        q, k, v = (x[0].transpose(0, 1) for x in (query, key, value))
        return LigerTreeAttentionFunction.apply(q, k, v, meta, scaling, sliding_window, None, softcap).unsqueeze(
            0
        ), None

    # an unpadded batch: every row is its own root
    q, k, v = (x.transpose(1, 2).reshape(batch * q_len, x.shape[1], x.shape[3]) for x in (query, key, value))
    cu_seqlens = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=query.device)
    roots = torch.full((batch,), -1, dtype=torch.int32, device=query.device)
    meta = build_tree_attention_metadata(cu_seqlens, roots, batch * q_len)
    out = LigerTreeAttentionFunction.apply(q, k, v, meta, scaling, sliding_window, None, softcap)
    return out.view(batch, q_len, *out.shape[1:]), None


def _no_mask(attention_mask: Optional[torch.Tensor] = None, **kwargs) -> None:
    """Visibility comes from the tree or the packing, so no mask is built; a padding mask cannot be honored."""
    if attention_mask is not None and attention_mask.dim() == 2 and not bool(attention_mask.all()):
        raise NotImplementedError(_PADDED_BATCH_ERROR)
    return None


def register_liger_tree_attention(name: str = LIGER_TREE_ATTENTION, fallback: Optional[Callable] = None) -> str:
    """
    Register [`liger_tree_attention_forward`] with transformers under `name`; returns `name`.

    `fallback`, an attention function of the same signature, takes the layers that pass `indices` or a `position_bias`,
    which are refused without it. To run TRL's `AsyncGRPOTrainer` on this kernel, once the trainer is created:
    `register_liger_tree_attention(TREE_ATTENTION, fallback=tree_attention)`, both from `trl.trainer.async_grpo_trainer`.
    """

    def forward(module, query, key, value, attention_mask, **kwargs):
        if fallback is not None and (kwargs.get("indices") is not None or kwargs.get("position_bias") is not None):
            return fallback(module, query, key, value, attention_mask, **kwargs)
        return liger_tree_attention_forward(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register(name, forward)
    AttentionMaskInterface.register(name, _no_mask)
    return name
