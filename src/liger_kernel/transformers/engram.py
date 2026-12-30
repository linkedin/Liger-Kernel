"""Four-stream Engram composition with native lookup and projection GEMMs."""

from liger_kernel.ops.engram import _engram_core


def liger_engram(layer, hidden_states, input_ids, conv_mask=None, **kwargs):
    """Apply an eligible uncached layer; the model adapter checks geometry, hooks and precision."""
    z = layer.ple_embedding(input_ids, None, **kwargs)
    k = layer.key_proj(z)
    v = layer.value_proj(z)
    return _engram_core(
        hidden_states,
        k,
        v,
        layer.norm_query.weight,
        layer.norm_key.weight,
        layer.norm_conv.weight,
        layer.conv1d.weight,
        layer.norm_query.eps,
        layer.norm_key.eps,
        layer.norm_conv.eps,
        3,
        conv_mask.contiguous() if conv_mask is not None else None,
    )
