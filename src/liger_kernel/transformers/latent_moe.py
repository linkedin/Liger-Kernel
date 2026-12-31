import math

import torch
import torch.nn as nn

from liger_kernel.ops import LigerLatentMoEFunction


class LigerNormalizedLatentMoE(nn.Module):
    """RMSNorm followed by a bias-free projection of the last dimension.

    For the routed term of Kimi K3 Eq. (11), use (latent_size, hidden_size)
    and pass the weighted aggregate of the routed experts. Reversing the
    dimensions gives a normalized down-projection. Routing, expert evaluation
    and the shared branch are external to this module.
    """

    def __init__(
        self, in_features, out_features, eps=1e-6, offset=0.0, elementwise_affine=True, *, device=None, dtype=None
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.offset = offset
        if elementwise_affine:
            self.gamma = nn.Parameter(torch.full((in_features,), 1.0 - offset, device=device, dtype=dtype))
        else:
            self.register_parameter("gamma", None)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        return LigerLatentMoEFunction.apply(x, self.gamma, self.weight, self.eps, self.offset)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"eps={self.eps}, offset={self.offset}, elementwise_affine={self.gamma is not None}"
        )
