from unittest.mock import patch

import pytest
import torch

from test.utils import assert_verbose_allclose
from test.utils import infer_device
from test.utils import set_seed
from test.utils import supports_bfloat16

from liger_kernel.ops import gated_residual as gated_ops
from liger_kernel.ops.gated_residual import LigerGatedResidualWriteFunction
from liger_kernel.ops.gated_residual import LigerGroupRMSNormFusedFunction
from liger_kernel.ops.gated_residual import _GroupRMSNormWriteProjectionFunction
from liger_kernel.ops.rms_norm import LigerRMSNormFunction
from liger_kernel.ops.utils import is_hip
from liger_kernel.transformers.functional import liger_gated_residual_read
from liger_kernel.transformers.functional import liger_gated_residual_write

device = infer_device()

pytestmark = pytest.mark.skipif(
    device != "cuda" or is_hip(), reason="Gated residual and Group RMSNorm kernels require an NVIDIA CUDA GPU"
)


def gated_residual_read_ref(mix_logits, normalized_input, n_groups):
    hidden_size = normalized_input.shape[-1] // n_groups
    mix = torch.sigmoid(mix_logits).unflatten(-1, (n_groups, hidden_size))
    values = normalized_input.unflatten(-1, (n_groups, hidden_size))
    return (mix * values).mean(dim=-2)


def gated_residual_write_ref(block_output, residual, write_logits):
    write_scale = 2 * torch.sigmoid(write_logits)
    injection = block_output.unsqueeze(-2) * write_scale.unsqueeze(-1)
    return residual + injection.flatten(-2)


@pytest.mark.parametrize(
    "shape",
    [
        (17, 1, 63),
        (33, 3, 77),
        (128, 8, 256),
        (19, 9, 67),
        (19, 32, 67),
        (19, 17, 67),
        (2048, 4, 1024),
        (512, 4, 2048),
        (2048, 4, 2048),
        (512, 4, 2560),
        (2048, 4, 2560),
    ],
)
def test_group_rms_norm_write_projection_backward(shape):
    if not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")
    set_seed(42)
    rows, n_groups, group_size = shape
    dim = n_groups * group_size
    x = torch.randn((rows, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    rms_weight = (torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    write_weight = (torch.randn((n_groups, dim), device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    grad_down = torch.randn_like(x)
    grad_pre = torch.randn_like(x)
    grad_write = torch.randn((rows, n_groups), device=device, dtype=torch.bfloat16)

    norm_down, norm_pre, write_logits = _GroupRMSNormWriteProjectionFunction.apply(
        x, rms_weight, write_weight, 1e-6, 1.0, "gemma", n_groups
    )
    torch.autograd.backward((norm_down, norm_pre, write_logits), (grad_down, grad_pre, grad_write))
    actual_grads = (x.grad.detach().clone(), rms_weight.grad.detach().clone(), write_weight.grad.detach().clone())

    ref_x = x.detach().clone().requires_grad_(True)
    ref_rms_weight = rms_weight.detach().clone().requires_grad_(True)
    ref_write_weight = write_weight.detach().clone().requires_grad_(True)
    ref_down, ref_write, ref_pre = LigerGroupRMSNormFusedFunction.apply(
        ref_x, ref_rms_weight, 1e-6, 1.0, "gemma", n_groups
    )
    ref_write_logits = torch.mm(ref_write.view(rows, dim), ref_write_weight.transpose(0, 1)) / n_groups
    torch.autograd.backward((ref_down, ref_pre, ref_write_logits), (grad_down, grad_pre, grad_write))

    assert norm_down.data_ptr() == norm_pre.data_ptr()
    assert_verbose_allclose(norm_down, ref_down, atol=0.0, rtol=0.0)
    assert_verbose_allclose(write_logits, ref_write_logits, atol=0.0, rtol=0.0)
    for actual, expected in zip(actual_grads, (ref_x.grad, ref_rms_weight.grad, ref_write_weight.grad)):
        assert_verbose_allclose(actual, expected, atol=4e-3, rtol=0.0)


@pytest.mark.parametrize("trainable", ["input", "norm", "write"])
def test_write_projection_frozen_gemms(trainable):
    x = torch.randn(5, 128, device=device, requires_grad=trainable == "input")
    weight = torch.randn(128, device=device, requires_grad=trainable == "norm")
    projection = torch.randn(4, 128, device=device, requires_grad=trainable == "write")
    down, pre, logits = _GroupRMSNormWriteProjectionFunction.apply(x, weight, projection, 1e-6, 1.0, "gemma", 4)
    grad = torch.randn_like(down)
    snapshot = grad.clone()
    with patch("torch.mm", wraps=torch.mm) as mm:
        torch.autograd.backward((down, pre, logits), (grad, grad, torch.ones_like(logits)))
    assert mm.call_count == (1 if trainable == "write" else 0)
    if trainable == "write":
        assert [t.shape for t in mm.call_args.args] == [(4, 5), (5, 128)]
    assert torch.equal(grad, snapshot)
    for param in (x, weight, projection):
        assert (param.grad is not None) == param.requires_grad


@pytest.mark.parametrize(
    "used_consumers,activation_dtype,amp_dtype",
    [
        pytest.param((0,), torch.bfloat16, None, id="only-down"),
        pytest.param((1,), torch.bfloat16, None, id="only-pre"),
        pytest.param((2,), torch.bfloat16, None, id="only-write"),
        pytest.param((0, 1), torch.bfloat16, None, id="missing-write"),
        pytest.param((0, 2), torch.bfloat16, None, id="missing-pre"),
        pytest.param((1, 2), torch.bfloat16, None, id="missing-down"),
        ((0, 1, 2), torch.bfloat16, torch.bfloat16),
        ((0, 1, 2), torch.bfloat16, torch.float16),
        ((2,), torch.float32, torch.bfloat16),
        ((2,), torch.float32, torch.float16),
    ],
)
def test_group_rms_norm_write_projection_sparse_consumers(monkeypatch, used_consumers, activation_dtype, amp_dtype):
    if not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")

    fused_calls = 0
    original_fused_backward = gated_ops._group_rms_norm_write_projection_backward

    def record_fused_backward(*args, **kwargs):
        nonlocal fused_calls
        fused_calls += 1
        assert args[0].dtype == args[2].dtype == args[3].dtype
        return original_fused_backward(*args, **kwargs)

    monkeypatch.setattr(gated_ops, "_group_rms_norm_write_projection_backward", record_fused_backward)
    write_contributions = []
    original_add3 = gated_ops.group_rms_norm_backward_add3

    def record_add3(grad0, grad1, grad2, *args, **kwargs):
        if amp_dtype is not None:
            assert grad0.dtype == grad1.dtype == grad2.dtype
            write_contributions.append(grad1)
        return original_add3(grad0, grad1, grad2, *args, **kwargs)

    monkeypatch.setattr(gated_ops, "group_rms_norm_backward_add3", record_add3)
    set_seed(42)
    rows, n_groups, group_size = 32, 4, 64
    dim = n_groups * group_size
    weight_dtype = torch.float32 if amp_dtype else torch.bfloat16
    inputs = [
        torch.randn((rows, dim), device=device, dtype=activation_dtype, requires_grad=True),
        (torch.randn(dim, device=device, dtype=weight_dtype) * 0.02).requires_grad_(True),
        (torch.randn((n_groups, dim), device=device, dtype=weight_dtype) * 0.02).requires_grad_(True),
    ]
    grads = [
        torch.randn_like(inputs[0]),
        torch.randn_like(inputs[0]),
        torch.randn((rows, n_groups), device=device, dtype=amp_dtype or activation_dtype),
    ]
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        outputs = _GroupRMSNormWriteProjectionFunction.apply(*inputs, 1e-6, 1.0, "gemma", n_groups)
    backward_amp = amp_dtype is not None and len(used_consumers) == 3
    with torch.autocast(
        "cuda", dtype=torch.float16 if amp_dtype == torch.bfloat16 else torch.bfloat16, enabled=backward_amp
    ):
        torch.autograd.backward(tuple(outputs[i] for i in used_consumers), tuple(grads[i] for i in used_consumers))
    actual = [None if tensor.grad is None else tensor.grad.detach().clone() for tensor in inputs]
    assert fused_calls == int(len(used_consumers) == 3 and activation_dtype == amp_dtype)

    reference_inputs = [tensor.detach().clone().requires_grad_(True) for tensor in inputs]
    ref_down, ref_write, ref_pre = LigerGroupRMSNormFusedFunction.apply(
        reference_inputs[0], reference_inputs[1], 1e-6, 1.0, "gemma", n_groups
    )
    with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
        ref_write_logits = torch.mm(ref_write, reference_inputs[2].transpose(0, 1)) / n_groups
    if amp_dtype:
        torch.testing.assert_close(outputs[2], ref_write_logits, atol=0.02, rtol=0.01)
    reference_outputs = (ref_down, ref_pre, ref_write_logits)
    torch.autograd.backward(
        tuple(reference_outputs[index] for index in used_consumers),
        tuple(grads[index] for index in used_consumers),
    )
    if backward_amp and activation_dtype != amp_dtype:
        # The same vendor GEMM must use the forward AMP dtype, even under opposite backward autocast.
        assert len(write_contributions) == 2
        torch.testing.assert_close(*write_contributions, atol=0, rtol=0)
    for value, expected in zip(actual, reference_inputs):
        if expected.grad is None:
            assert value is None
        else:
            atol, rtol = (0.04, 0.02) if amp_dtype else (4e-3, 0.0)
            if amp_dtype and expected is reference_inputs[2]:
                atol = rtol = 0.002
            torch.testing.assert_close(value, expected.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "used_consumers", [(3,), (0, 3), (1, 3), (2, 3), (0, 1, 3), (0, 2, 3), (1, 2, 3), (0, 1, 2), (0, 1, 2, 3)]
)
@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU")
def test_write_projection_residual_consumers(used_consumers):
    """An unused residual stays undefined; residual-only use leaves Parameter grads undefined."""
    set_seed(43)
    inputs = [
        torch.randn(shape, device=device, dtype=torch.bfloat16, requires_grad=True)
        for shape in ((32, 256), (256,), (4, 256))
    ]
    reference_inputs = [value.detach().clone().requires_grad_() for value in inputs]
    actual = _GroupRMSNormWriteProjectionFunction.apply(*inputs, 1e-6, 1.0, "gemma", 4, True)
    reference = (
        *_GroupRMSNormWriteProjectionFunction.apply(*reference_inputs, 1e-6, 1.0, "gemma", 4),
        reference_inputs[0],
    )
    gradients = [torch.randn_like(value) for value in reference]
    saved_gradients = [value.clone() for value in gradients]
    for values in (actual, reference):
        torch.autograd.backward(tuple(values[i] for i in used_consumers), tuple(gradients[i] for i in used_consumers))
    for value, expected in zip(actual, reference):
        assert torch.equal(value, expected)
    for value, expected in zip(inputs, reference_inputs):
        assert (value.grad is None) == (expected.grad is None)
        if value.grad is not None:
            assert torch.equal(value.grad, expected.grad)
    for value, expected in zip(gradients, saved_gradients):
        assert torch.equal(value, expected)


@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU")
def test_residual_join_rounds_rms_gradient_before_add():
    """Cancellation must happen after BF16 rounding, not against the FP32 RMS result."""
    set_seed(45)
    x = torch.randn(32, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(256, device=device, dtype=torch.bfloat16, requires_grad=True)
    write_weight = torch.randn(4, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    outputs = _GroupRMSNormWriteProjectionFunction.apply(x, weight, write_weight, 1e-6, 1.0, "gemma", 4)
    gradients = tuple(torch.randn_like(value) for value in outputs)
    expected = torch.autograd.grad(outputs, (x, weight, write_weight), gradients)
    residual_gradient = -expected[0]
    fused = _GroupRMSNormWriteProjectionFunction.apply(x, weight, write_weight, 1e-6, 1.0, "gemma", 4, True)
    actual = torch.autograd.grad(fused, (x, weight, write_weight), (*gradients, residual_gradient))
    assert torch.count_nonzero(expected[0]) > 0
    assert torch.count_nonzero(actual[0]) == 0
    assert torch.equal(actual[1], expected[1])
    assert torch.equal(actual[2], expected[2])


@pytest.mark.parametrize(
    "shape,n_groups,dtypes,case",
    [
        (shape, groups, (dtype, dtype), "random")
        for shape, groups in [((2, 13, 256), 4), ((3, 5, 154), 2), ((2, 7, 1071), 17)]
        for dtype in (torch.float32, torch.bfloat16)
    ]
    + [
        ((1, 1, 16), 4, (torch.bfloat16, torch.bfloat16), "saturation"),
        ((1, 1, 3), 3, (torch.bfloat16, torch.bfloat16), "rounding"),
        ((2, 11, 195), 3, (torch.bfloat16, torch.bfloat16), "sigmoid_backward"),
        ((0, 64), 4, (torch.float16, torch.float16), "empty"),
        ((2, 0, 64), 4, (torch.bfloat16, torch.bfloat16), "empty"),
        ((2, 7, 64), 4, (torch.bfloat16, torch.float32), "mixed"),
        ((2, 7, 64), 4, (torch.float32, torch.bfloat16), "mixed"),
    ],
)
def test_gated_residual_read_forward_backward(shape, n_groups, dtypes, case):
    if torch.bfloat16 in dtypes and not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")
    set_seed(42)
    mix_logits, normalized_input = [torch.randn(shape, device=device, dtype=d) for d in dtypes]
    if case == "saturation":
        mix_logits.copy_(mix_logits.new_tensor([6, 7, 8, 12]).repeat(4).reshape(shape))
        normalized_input.fill_(1)
    elif case == "rounding":
        # Non-power-of-two mean; each of the five materialization casts is observable.
        mix_logits.copy_(mix_logits.new_tensor([-0.10302734375, 1.6796875, -0.271484375]))
        normalized_input.copy_(normalized_input.new_tensor([-0.3671875, 1.5234375, -1.1484375]))
    args = (mix_logits.requires_grad_(), normalized_input.requires_grad_())
    reference = gated_residual_read_ref(*args, n_groups)
    output = liger_gated_residual_read(*args, n_groups)
    grad = torch.ones_like(reference) if case == "saturation" else torch.randn_like(reference)
    if case == "rounding":
        grad.fill_(-0.10595703125)
    atol, rtol = ((8e-3, 2e-3) if dtypes[0] == torch.bfloat16 else (2e-5, 2e-5)) if case == "random" else (0, 0)
    expected = (reference, *torch.autograd.grad(reference, args, grad))
    if case == "mixed" and dtypes[0] == torch.float32:
        compiled = torch.compile(liger_gated_residual_read, backend="eager", fullgraph=True)
        compiled_output = compiled(*args, n_groups)
        torch.testing.assert_close(
            (compiled_output, *torch.autograd.grad(compiled_output, args, grad)), expected, atol=atol, rtol=rtol
        )
    torch.testing.assert_close((output, *torch.autograd.grad(output, args, grad)), expected, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "shape,n_groups,dtypes,case",
    [
        (shape, groups, (dtype,) * 3, "random")
        for shape, groups in [
            ((2, 13, 64), 4),
            ((3, 5, 77), 2),
            ((2, 11, 65), 3),
            ((2, 7, 63), 8),
            ((2, 7, 63), 17),
            ((1, 2048, 2048), 4),
        ]
        for dtype in (torch.bfloat16, torch.float32)
    ]
    + [((1, 1, 8), 4, (torch.float16,) * 3, "subnormal")]
    + [
        ((2, 3, 16), 4, dtypes, "mixed")
        for dtypes in [
            (torch.bfloat16, torch.float32, torch.bfloat16),
            (torch.bfloat16, torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16, torch.float32),
            (torch.float32, torch.bfloat16, torch.bfloat16),
        ]
    ],
)
def test_gated_residual_write_forward_backward(shape, n_groups, dtypes, case):
    if torch.bfloat16 in dtypes and not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")
    set_seed(42)
    block, residual, logits = [
        torch.randn(*shape[:-1], width, device=device, dtype=dtype)
        for width, dtype in zip((shape[-1], n_groups * shape[-1], n_groups), dtypes)
    ]
    if case == "subnormal":
        block.fill_(2048)
        residual.zero_()
        logits.copy_(logits.new_tensor([[[-16.0, -17.0, -18.0, -20.0]]]))
    args = tuple(x.requires_grad_() for x in (block, residual, logits))
    reference = gated_residual_write_ref(*args)
    output = liger_gated_residual_write(*args)
    grad = torch.ones_like(reference) if case == "subnormal" else torch.randn_like(reference)
    if case != "random":
        tolerances = ((0, 0),) * 4
    elif dtypes[0] == torch.bfloat16:
        tolerances = ((2e-2, 2e-2), (1e-3, 1e-3), (0.0, 0.0), (2e-2, 2e-2))
    else:
        tolerances = ((2e-5, 2e-5),) * 4
    expected = (reference, *torch.autograd.grad(reference, args, grad))
    if case == "mixed" and dtypes == (torch.float32, torch.bfloat16, torch.float32):
        compiled = torch.compile(liger_gated_residual_write, backend="eager", fullgraph=True)
        compiled_output = compiled(*args)
        torch.testing.assert_close(
            (compiled_output, *torch.autograd.grad(compiled_output, args, grad)), expected, atol=0, rtol=0
        )
    for actual, ref, (atol, rtol) in zip((output, *torch.autograd.grad(output, args, grad)), expected, tolerances):
        torch.testing.assert_close(actual, ref, atol=atol, rtol=rtol)


@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU")
@pytest.mark.parametrize("trainable", ["block", "residual", "logits", "all"])
def test_gated_residual_write_rounding_and_partial_gradients(trainable):
    inputs = [torch.randn(17, 2 * width, dtype=torch.bfloat16, device=device)[:, ::2] for width in (128, 512, 4)]
    inputs[2].fill_(0.5)
    for name, tensor in zip(("block", "residual", "logits"), inputs, strict=True):
        tensor.requires_grad_(trainable in (name, "all"))

    # Keep Dynamo's trace separate from the mixed-dtype eager-backend test.
    def write(block, residual, logits):
        return LigerGatedResidualWriteFunction.apply(block, residual, logits)

    if trainable == "all":
        write = torch.compile(write, backend="inductor", fullgraph=True)
    expected = gated_residual_write_ref(*inputs)
    actual = write(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    active = [x for x in inputs if x.requires_grad]
    grad = torch.randn_like(expected) * 1e-3
    snapshot = grad.clone()
    got = torch.autograd.grad(actual, active, grad)
    ref = torch.autograd.grad(expected, active, grad)
    torch.testing.assert_close(got, ref, rtol=0.01, atol=2e-5)
    assert torch.equal(grad, snapshot)


@pytest.mark.parametrize("strided", [False, True])
def test_gated_residual_write_reuses_upstream_gradient(strided):
    block, residual, logits = [
        torch.randn(7, n, device=device, requires_grad=True) for n in (63, 504 if strided else 252, 4)
    ]
    if strided:
        residual = residual[:, ::2]
    output = liger_gated_residual_write(block, residual, logits)
    grad = torch.randn_like(output)
    _, grad_residual, _ = torch.autograd.grad(output, (block, residual, logits), grad)
    assert grad_residual.data_ptr() == grad.data_ptr()


def test_gated_residual_write_accumulation_preserves_upstream_gradient():
    block, residual, logits = [torch.randn(7, n, device=device, requires_grad=True) for n in (63, 252, 4)]
    output = liger_gated_residual_write(block, residual, logits)
    grad = torch.randn_like(output)
    original = grad.clone()
    output.backward(grad, retain_graph=True)
    output.backward(torch.ones_like(output))
    torch.testing.assert_close(grad, original, rtol=0, atol=0)
    torch.testing.assert_close(residual.grad, original + 1)


def test_hyper_connection_invalid_shapes():
    values = torch.ones(2, 3, 16, device=device)
    for invalid in (values.new_empty(()), values[..., :0]):
        with pytest.raises(ValueError):
            liger_gated_residual_read(invalid, invalid, 4)
    for dtype in (torch.float32, torch.float16):
        residual = torch.ones(2, 3, 64, device=device, dtype=dtype)
        with pytest.raises(ValueError, match="shapes are incompatible"):
            liger_gated_residual_write(values, residual, values[:1, :, :4])
        with pytest.raises(ValueError):
            liger_gated_residual_write(values, residual, values.new_empty(()))


@pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU")
def test_mixed_dtype_compiled_and_cuda_graph():
    """Exercise both native fallbacks in one small graph with FP16/BF16 promotion."""
    set_seed(42)

    def reference(logits, values, residual, write):
        block = gated_residual_read_ref(logits, values, 4)
        return gated_residual_write_ref(block, residual, write)

    def candidate(logits, values, residual, write):
        block = liger_gated_residual_read(logits, values, 4)
        return liger_gated_residual_write(block, residual, write)

    args = tuple(
        torch.randn(2, 3, width, device=device, dtype=dtype, requires_grad=True)
        for width, dtype in ((64, torch.float16), (64, torch.bfloat16), (64, torch.bfloat16), (4, torch.float16))
    )
    grad = torch.randn(2, 3, 64, device=device)

    def forward_backward(fn, inputs):
        output = fn(*inputs)
        return output.detach(), *torch.autograd.grad(output, inputs, grad)

    # Inductor may fuse the low-precision operations differently from eager;
    # compare against the independently compiled native expression.
    torch.compiler.reset()
    compiled_ref = forward_backward(torch.compile(reference, fullgraph=True), args)
    compiled_actual = forward_backward(torch.compile(candidate, fullgraph=True), args)
    for actual, expected in zip(compiled_actual, compiled_ref):
        torch.testing.assert_close(actual, expected)
    torch.compiler.reset()

    static = tuple(x.detach().clone().requires_grad_() for x in args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward_backward(candidate, static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = forward_backward(candidate, static)

    replay = tuple(torch.randn_like(x).requires_grad_() for x in args)
    expected = forward_backward(reference, replay)
    with torch.no_grad():
        for dst, src in zip(static, replay):
            dst.copy_(src)
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected_value in zip(captured, expected):
        torch.testing.assert_close(actual, expected_value, atol=0, rtol=0)


def group_rms_norm_ref(hidden_states, weight, eps, offset, casting_mode, n_groups):
    return LigerRMSNormFunction.apply(
        hidden_states,
        weight,
        eps,
        offset,
        casting_mode,
        False,
        None,
        n_groups,
    )


def sum_three_grads(grad0, grad1, grad2):
    return (grad0 + grad1) + grad2


@pytest.mark.parametrize(
    "rows,group_size,dtype",
    [
        (128, 1024, torch.float32),
        (2048, 1024, torch.bfloat16),
        (512, 2048, torch.bfloat16),
        (2048, 2048, torch.bfloat16),
        (512, 2560, torch.bfloat16),
    ],
)
def test_group_rms_norm_add3_backward(rows, group_size, dtype):
    if dtype == torch.bfloat16 and not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")
    set_seed(42)
    n_groups = 4
    dim = n_groups * group_size
    x = torch.randn((rows, dim), device=device, dtype=dtype, requires_grad=True)
    weight = (torch.randn(dim, device=device, dtype=dtype) * 0.02).requires_grad_(True)
    grads = [torch.randn_like(x) for _ in range(3)]

    outputs = LigerGroupRMSNormFusedFunction.apply(x, weight, 1e-6, 1.0, "gemma", n_groups)
    assert outputs[0].data_ptr() == outputs[1].data_ptr() == outputs[2].data_ptr()
    torch.autograd.backward(outputs, grads)
    actual_dx = x.grad.detach().clone()
    actual_dw = weight.grad.detach().clone()

    ref_x = x.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    reference = group_rms_norm_ref(ref_x, ref_weight, 1e-6, 1.0, "gemma", n_groups)
    reference.backward(sum_three_grads(*grads))

    assert_verbose_allclose(outputs[0], reference, atol=0.0, rtol=0.0)
    assert_verbose_allclose(actual_dx, ref_x.grad, atol=0.0, rtol=0.0)
    assert_verbose_allclose(actual_dw, ref_weight.grad, atol=0.0, rtol=0.0)


@pytest.mark.parametrize(
    "rows, used_consumers",
    [
        pytest.param(32, (1,), id="only-middle"),
        pytest.param(32, (1, 2), id="missing-first"),
        pytest.param(512, (0, 2), id="missing-middle-512"),
        pytest.param(2048, (0, 2), id="missing-middle-2048"),
        pytest.param(32, (0, 1), id="missing-last"),
    ],
)
def test_group_rms_norm_sparse_consumers_match_explicit_zeros(rows, used_consumers):
    if not supports_bfloat16():
        pytest.skip("bfloat16 not supported on this GPU")

    set_seed(42)
    n_groups, group_size = 4, 2048
    dim = n_groups * group_size
    x = torch.randn((rows, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.02).requires_grad_(True)
    grads = [torch.randn_like(x) for _ in range(3)]

    with patch.object(gated_ops, "group_rms_norm_backward_add2", wraps=gated_ops.group_rms_norm_backward_add2) as add2:
        outputs = LigerGroupRMSNormFusedFunction.apply(x, weight, 1e-6, 1.0, "gemma", n_groups)
        torch.autograd.backward(tuple(outputs[i] for i in used_consumers), tuple(grads[i] for i in used_consumers))
    assert add2.call_count == int(len(used_consumers) == 2)
    actual_dx = x.grad.detach().clone()
    actual_dw = weight.grad.detach().clone()

    ref_x = x.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    reference = LigerGroupRMSNormFusedFunction.apply(ref_x, ref_weight, 1e-6, 1.0, "gemma", n_groups)
    explicit_grads = [
        grad if index in used_consumers else torch.zeros_like(grads[0]) for index, grad in enumerate(grads)
    ]
    torch.autograd.backward(reference, tuple(explicit_grads))

    assert outputs[0].data_ptr() == outputs[1].data_ptr() == outputs[2].data_ptr()
    assert_verbose_allclose(outputs[0], reference[0], atol=0.0, rtol=0.0)
    assert_verbose_allclose(actual_dx, ref_x.grad, atol=0.0, rtol=0.0)
    assert_verbose_allclose(actual_dw, ref_weight.grad, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("consumers", [1, 2, 3, "write"])
def test_frozen_grouped_norm_skips_dw_workspace(consumers, monkeypatch):
    from liger_kernel.ops import rms_norm

    x = torch.randn(17, 128, device=device, requires_grad=True)
    weight = torch.randn_like(x[0])
    write = torch.randn(4, 128, device=device)

    def backward():
        if consumers == "write":
            outputs = _GroupRMSNormWriteProjectionFunction.apply(x, weight, write, 1e-6, 1.0, "gemma", 4)
        else:
            outputs = LigerGroupRMSNormFusedFunction.apply(x, weight, 1e-6, 1.0, "gemma", 4)[:consumers]
        return torch.autograd.grad(outputs, x, tuple(torch.ones_like(t) for t in outputs))[0]

    weight.requires_grad_()
    expected = backward()
    weight.requires_grad_(False)
    allocated = []
    alloc = rms_norm._alloc_partial_group_dw

    def track(*args):
        result = alloc(*args)
        allocated.append(result)
        return result

    for module in (rms_norm, gated_ops):
        monkeypatch.setattr(module, "_alloc_partial_group_dw", track)
    torch.testing.assert_close(backward(), expected, rtol=0, atol=0)
    assert allocated == [(None, 0)]
