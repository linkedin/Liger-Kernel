## Model Kernels

| **Kernel**                      | **API**                                                     |
|---------------------------------|-------------------------------------------------------------|
| RMSNorm                         | `liger_kernel.transformers.LigerRMSNorm`                    |
| Fused Add and RMSNorm            | `liger_kernel.transformers.LigerFusedAddRMSNorm`            |
| Modulated RMSNorm               | `liger_kernel.transformers.LigerModulatedRMSNorm`           |
| LayerNorm                       | `liger_kernel.transformers.LigerLayerNorm`                  |
| RoPE                            | `liger_kernel.transformers.liger_rotary_pos_emb`            |
| SwiGLU                          | `liger_kernel.transformers.LigerSwiGLUMLP`                  |
| GeGLU                           | `liger_kernel.transformers.LigerGEGLUMLP`                   |
| CrossEntropy                    | `liger_kernel.transformers.LigerCrossEntropyLoss`           |
| Fused Linear CrossEntropy       | `liger_kernel.transformers.LigerFusedLinearCrossEntropyLoss`|
| Multi Token Attention           | `liger_kernel.transformers.LigerMultiTokenAttention`        |
| Softmax                         | `liger_kernel.transformers.LigerSoftmax`                    |
| Sparsemax                       | `liger_kernel.transformers.LigerSparsemax`                  |
| mHC (Hyper-Connections)         | `liger_kernel.transformers.LigerMHC`                        |


### RMS Norm

RMS Norm simplifies the LayerNorm operation by eliminating mean subtraction, which reduces computational complexity while retaining effectiveness. 

This kernel performs normalization by scaling input vectors to have a unit root mean square (RMS) value. This method allows for a ~7x speed improvement and a ~3x reduction in memory footprint compared to
implementations in PyTorch.

!!! Example "Try it out"
    You can experiment as shown in this example [here](https://colab.research.google.com/drive/1CQYhul7MVG5F0gmqTBbx1O1HgolPgF0M?usp=sharing).

### Fused Add and RMSNorm

Some shared transformer blocks add a residual and apply RMSNorm many times.
They only need the normalized output, not the sum returned as a second tensor.

Use `return_residual=False` to skip the second output and the statistics saved
for backward:

```python
import torch

from liger_kernel.functional import fused_add_rms_norm

with torch.no_grad():
    y = fused_add_rms_norm(x, residual, weight, return_residual=False)
```

The same flag is available on `LigerFusedAddRMSNorm` and
`liger_fused_add_rms_norm`. The default still returns `(y, summed_residual)`
and supports training. The public functional API also supports native CuTe DSL:
pass `impl="nvidia-cutedsl"` to `fused_add_rms_norm`. Unsupported CuTe shapes
fall back to Triton with a warning. The module and legacy
`liger_fused_add_rms_norm` API keep their Triton route.

Use `torch.no_grad()` or `torch.inference_mode()` if an input or the norm weight
requires gradients. Otherwise the call raises `ValueError`. Frozen inputs can
use this path without changing the grad context. Inputs are not changed.
The output follows the same dtype and casting mode as the current fused op.

This does not add a Huginn model patch or change its KV cache. During inference,
each skipped buffer is temporary. Skipping a buffer at each step does not mean
all those buffers would have been live at once.

#### Inference benchmark

```sh
python benchmark/scripts/benchmark_fused_add_rms_norm_inference.py --tokens 4096 --hidden-size 5280 --steps 1 8 32
```

The benchmark compares eager PyTorch, compiled PyTorch, the current Liger path,
and the output-only path. It repeats the same norm with a fixed residual and
uses no-grad calls for both time and memory. It measures this operation, not
a full transformer model.

### Modulated RMS Norm

Modulated RMS Norm fuses RMSNorm with optional affine conditioning, a pattern commonly used in [FiLM](https://ojs.aaai.org/index.php/AAAI/article/view/11671) / [AdaLN](https://www.wpeebles.com/DiT.html)-style diffusion transformer blocks:

```python
y = rms_norm(x, weight, eps) * (1 + scale) + shift
```

`scale` and `shift` can be shared across tokens, shared per batch item, or provided per token. When `shift` is provided, it must follow the same broadcasting pattern as `scale`.

```python
import torch
from liger_kernel.transformers import LigerModulatedRMSNorm

hidden_size = 4096
norm = LigerModulatedRMSNorm(hidden_size=hidden_size).cuda()

x = torch.randn(2, 1024, hidden_size, device="cuda", dtype=torch.bfloat16)
scale = torch.randn(2, hidden_size, device="cuda", dtype=torch.bfloat16)
shift = torch.randn(2, hidden_size, device="cuda", dtype=torch.bfloat16)

y = norm(x, scale, shift)
```

Functional API: `liger_kernel.transformers.functional.liger_modulated_rms_norm`

### RoPE

RoPE (Rotary Position Embedding) enhances the positional encoding used in transformer models.

The implementation allows for effective handling of positional information without incurring significant computational overhead.

!!! Example "Try it out"
    You can experiment as shown in this example [here](https://colab.research.google.com/drive/1llnAdo0hc9FpxYRRnjih0l066NCp7Ylu?usp=sharing).

### SwiGLU 

### GeGLU 

### CrossEntropy

This kernel is optimized for calculating the loss function used in classification tasks. 

The  kernel achieves a ~3x execution speed increase and a ~5x reduction in memory usage for substantial vocabulary sizes compared to implementations in PyTorch.

The per-token losses are kept in fp32 and reduced (`mean` / `sum`) in fp32, then cast once to the input dtype. For bf16/fp16 inputs the default `mean` and `sum` values can therefore differ slightly from earlier releases (they are closer to an fp32 reference); the returned dtype does not change.

Pass `loss_dtype=torch.float32` to `LigerCrossEntropyLoss` or `liger_cross_entropy` to also get `loss` and `z_loss` back in fp32 for any reduction (`None`, the default, keeps the input dtype; other values raise `ValueError`). This option is only available with the Triton backend.

By default `reduction="none"` keeps a non-destructive per-row multiply (it allocates a second gradient-sized tensor), so `retain_graph=True` and backward through different slices of the per-token losses keep working. `in_place=True` (Triton backend only) scales the saved gradient in place instead, which removes that tensor and is faster but makes the graph single-use: a second backward raises `RuntimeError`. `mean` and `sum` apply an upstream gradient other than 1.0 in place as before; such a graph raises `RuntimeError` on a second backward, while with an upstream gradient of exactly 1.0 they still support `retain_graph=True`.

!!! Example "Try it out"
    You can experiment as shown in this example [here](https://colab.research.google.com/drive/1WgaU_cmaxVzx8PcdKB5P9yHB6_WyGd4T?usp=sharing).

### Fused Linear CrossEntropy

This kernel combines linear transformations with cross-entropy loss calculations into a single operation.

!!! Example "Try it out"
    You can experiment as shown in this example [here](https://colab.research.google.com/drive/1Z2QtvaIiLm5MWOs7X6ZPS1MN3hcIJFbj?usp=sharing)

### Multi Token Attention

The Multi Token Attention kernel implementation provides and optimized fused implementation of multi-token attention over the implemented Pytorch model baseline. This is a new attention mechanism that can operate on multiple Q and K inputs introduced by Meta Research.

Paper: https://arxiv.org/abs/2504.00927

### Softmax

The Softmax kernel implementation provides an optimized implementation of the softmax operation, which is a fundamental component in neural networks for converting raw scores into probability distributions.

The implementation shows notable speedups compared to the Softmax PyTorch implementation


### Sparsemax

Sparsemax is a sparse alternative to softmax that produces sparse probability distributions. This kernel implements an efficient version of the sparsemax operation that can be used as a drop-in replacement for softmax in attention mechanisms or classification tasks.

The implementation achieves significant speed improvements and memory savings compared to standard PyTorch implementations, particularly for large input tensors.

### mHC (Manifold-Constrained Hyper-Connections)

mHC implements fused Triton kernels for Manifold-Constrained Hyper-Connections ([arXiv:2512.24880](https://arxiv.org/abs/2512.24880)). It wraps an arbitrary layer `F: [..., C] -> [..., C]` with multiple residual streams, constraining the residual routing matrix `H_res` onto the Birkhoff polytope (doubly-stochastic matrices) via Sinkhorn-Knopp iterations to stabilize training.

The `LigerMHC` module takes input of shape `[..., HC, C]` where `HC` is the number of residual streams, and performs:

1. **Coefficients** -- Compute data-dependent routing coefficients (`h_pre`, `h_post`, `h_res`) via fused matmul + RMS normalization + Sinkhorn-Knopp iterations.
2. **Pre-aggregate** -- `x_in = sum_i h_pre[i] * x[i]`  (shape: `[..., C]`)
3. **Layer** -- `f_out = layer(x_in)`  (shape: `[..., C]`)
4. **Post + residual** -- `x_out[o] = sum_i h_res[o,i] * x[i] + h_post[o] * f_out`  (shape: `[..., HC, C]`)

Usage:

```python
import torch
import torch.nn as nn
from liger_kernel.transformers import LigerMHC

# Wrap a linear layer with 4 residual streams of dimension 256
layer = nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)
mhc = LigerMHC(layer, hc=4, c=256, phi_dtype=torch.bfloat16).cuda()

# Input: [batch, seq_len, num_streams, channels] in BF16/FP16
x = torch.randn(2, 128, 4, 256, device="cuda", dtype=torch.bfloat16)
out = mhc(x)  # shape: [2, 128, 4, 256]
```

Functional APIs are also available:

- `liger_kernel.transformers.functional.liger_mhc_coeffs` -- Compute routing coefficients
- `liger_kernel.transformers.functional.liger_mhc_pre` -- Pre-aggregation
- `liger_kernel.transformers.functional.liger_mhc_post_res` -- Post-aggregation + residual
- `liger_kernel.transformers.functional.liger_mhc_apply` -- Combined pre + post_res
- `liger_kernel.transformers.functional.liger_mhc_forward` -- Full forward pass (coeffs + pre + layer + post_res)

## Alignment Kernels

| **Kernel**                      | **API**                                                     |
|---------------------------------|-------------------------------------------------------------|
| Fused Linear CPO Loss           | `liger_kernel.chunked_loss.LigerFusedLinearCPOLoss`       |
| Fused Linear DPO Loss           | `liger_kernel.chunked_loss.LigerFusedLinearDPOLoss`       |
| Fused Linear ORPO Loss          | `liger_kernel.chunked_loss.LigerFusedLinearORPOLoss`      |
| Fused Linear SimPO Loss         | `liger_kernel.chunked_loss.LigerFusedLinearSimPOLoss`     |
| Fused Linear KTO Loss           | `liger_kernel.chunked_loss.LigerFusedLinearKTOLoss`     |
| Fused Linear GRPO Loss          | `liger_kernel.chunked_loss.LigerFusedLinearGRPOLoss`    |

## Distillation Kernels

| **Kernel**                      | **API**                                                     |
|---------------------------------|-------------------------------------------------------------|
| KLDivergence                    | `liger_kernel.transformers.LigerKLDIVLoss`                  |
| JSD                             | `liger_kernel.transformers.LigerJSD`                        |
| Fused Linear JSD                  | `liger_kernel.transformers.LigerFusedLinearJSD`             |
| Fused Linear KL Divergence        | `liger_kernel.transformers.LigerFusedLinearKLDivLoss`       |

## Experimental Kernels

| **Kernel**                      | **API**                                                     |
|---------------------------------|-------------------------------------------------------------|
| Embedding                       | `liger_kernel.transformers.experimental.LigerEmbedding`     |
| Matmul int2xint8                | `liger_kernel.transformers.experimental.matmul` |
