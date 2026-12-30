import torch

from liger_kernel.transformers.functional import liger_vocab_parallel_fused_linear_cross_entropy


class LigerVocabParallelFusedLinearCrossEntropy(torch.nn.Module):
    """Bias-free linear projection and per-token FP32 cross entropy.

    Supply replicated BF16/FP16 input [..., H], local weight [V/TP, H] and replicated
    int64 target [...] with global class IDs. Pass the vocabulary process group explicitly;
    None means TP=1. All ranks must use identical upstream gradients. Backward sums the
    input gradient across TP and returns the local weight gradient.

    A single chunk caches local logits. Smaller chunks recompute the projection in
    backward instead. By default each projection is limited to 1 GiB (at least one row).
    """

    def __init__(self, ignore_index: int = -100, chunk_size: int | None = None):
        super().__init__()
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size

    def forward(self, input, weight, target, tp_group=None):
        return liger_vocab_parallel_fused_linear_cross_entropy(
            input, weight, target, tp_group, self.ignore_index, self.chunk_size
        )

    def extra_repr(self):
        return f"ignore_index={self.ignore_index}, chunk_size={self.chunk_size}"
