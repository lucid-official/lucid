"""The Metal LSTM's step kernels against the CPU in float64 (LCD-1301).

The Metal recurrence multiplies the input by its weight once for all steps and
runs the rest of each step in one kernel, forward and backward.  A wrong
stride, a skipped step or a write past a buffer shows as a value or a gradient
away from the CPU's, so shapes here differ in every extent from one another.
"""

from dataclasses import dataclass

import pytest

import lucid
import lucid.nn as nn

# In float32 epsilons of the largest element of the tensor compared.
_TOLERANCE = 512 * 2.0**-23


@dataclass(frozen=True)
class _Case:
    steps: int
    batch: int
    inputs: int
    hidden: int
    proj: int = 0
    layers: int = 1
    bidirectional: bool = False

    @property
    def id(self) -> str:
        return (
            f"T{self.steps}-B{self.batch}-I{self.inputs}-H{self.hidden}"
            f"-P{self.proj}-L{self.layers}-D{2 if self.bidirectional else 1}"
        )


_CASES = (
    _Case(1, 1, 1, 1),
    _Case(1, 3, 4, 7),
    _Case(2, 1, 3, 8),
    _Case(9, 4, 3, 33),
    _Case(12, 5, 6, 16),
    _Case(3, 2, 70, 300),
    _Case(1, 2, 4, 5, proj=3),
    _Case(7, 3, 4, 5, proj=3),
    _Case(5, 3, 4, 6, layers=2, bidirectional=True),
    _Case(5, 2, 4, 6, proj=2, layers=2),
)


def _layer(case: _Case, device: str, dtype: lucid.dtype) -> nn.LSTM:
    lucid.manual_seed(0)
    layer = nn.LSTM(
        case.inputs,
        case.hidden,
        num_layers=case.layers,
        bidirectional=case.bidirectional,
        proj_size=case.proj,
    )
    return layer.to(device=device, dtype=dtype)


def _run(
    case: _Case, device: str, dtype: lucid.dtype, scale: float
) -> dict[str, lucid.Tensor]:
    """Outputs, states and every gradient, none evaluated before ``backward``."""
    layer = _layer(case, device, dtype)
    directions = case.layers * (2 if case.bidirectional else 1)
    recurrent = case.proj or case.hidden

    def leaf(*shape: int) -> lucid.Tensor:
        t = (lucid.randn(*shape) * scale).to(device=device, dtype=dtype).detach()
        t.requires_grad = True
        return t

    lucid.manual_seed(1)
    x = leaf(case.steps, case.batch, case.inputs)
    h0 = leaf(directions, case.batch, recurrent)
    c0 = leaf(directions, case.batch, case.hidden)
    wide = recurrent * (2 if case.bidirectional else 1)
    w_out = lucid.randn(case.steps, case.batch, wide).to(device=device, dtype=dtype)
    w_c = lucid.randn(directions, case.batch, case.hidden).to(
        device=device, dtype=dtype
    )

    out, (h_n, c_n) = layer(x, (h0, c0))
    ((out * w_out).sum() + (c_n * w_c).sum()).backward()

    found = {"output": out, "h_n": h_n, "c_n": c_n}
    found.update({"x": x.grad, "h0": h0.grad, "c0": c0.grad})
    found.update({name: p.grad for name, p in layer.named_parameters()})
    return {k: v.detach().to(device="cpu").to(lucid.float64) for k, v in found.items()}


def _assert_close(
    got: dict[str, lucid.Tensor], want: dict[str, lucid.Tensor], tolerance: float
) -> None:
    for name, ref in want.items():
        assert got[name].shape == ref.shape, name
        size = float(ref.abs().max().item())
        gap = float((got[name] - ref).abs().max().item())
        assert gap <= tolerance * size, f"{name}: {gap} against {size}"


@pytest.mark.parametrize("scale", [1e-9, 1e-2, 1.0])
@pytest.mark.parametrize("case", _CASES, ids=lambda c: c.id)
def test_metal_matches_cpu_float64(
    case: _Case, scale: float, device_gpu_only: str
) -> None:
    got = _run(case, device_gpu_only, lucid.float32, scale)
    _assert_close(got, _run(case, "cpu", lucid.float64, scale), _TOLERANCE)


def test_lazy_backward_repeats(device_gpu_only: str) -> None:
    # A kernel writing past its output corrupts whatever the allocator put
    # next, which differs from run to run.
    case = _Case(5, 3, 3, 4)
    first = _run(case, device_gpu_only, lucid.float32, 1.0)
    for _ in range(20):
        again = _run(case, device_gpu_only, lucid.float32, 1.0)
        for name, value in first.items():
            assert again[name].tolist() == value.tolist(), name


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_formats_round_the_float32_result(
    dtype: str, device_gpu_only: str
) -> None:
    case = _Case(6, 3, 4, 9, proj=4)
    got = _run(case, device_gpu_only, getattr(lucid, dtype), 1.0)
    epsilon = 2.0**-10 if dtype == "float16" else 2.0**-7
    _assert_close(got, _run(case, "cpu", lucid.float64, 1.0), 64 * epsilon)


def test_strided_operands(device_gpu_only: str) -> None:
    case = _Case(6, 3, 4, 5)
    layer = _layer(case, device_gpu_only, lucid.float32)
    lucid.manual_seed(1)
    wide = lucid.randn(6, 3, 8, device=device_gpu_only)
    state = lucid.randn(1, 5, 3, device=device_gpu_only)
    x, h0 = wide[:, :, ::2], state.permute(0, 2, 1)

    def outputs(x: lucid.Tensor, h0: lucid.Tensor) -> list[lucid.Tensor]:
        x = x.detach() if x.is_leaf else x
        x.requires_grad_(True)
        out, (h_n, c_n) = layer(x, (h0, h0))
        out.backward(out.detach().permute(1, 0, 2).permute(1, 0, 2))
        return [out, h_n, c_n, x.grad]

    got = outputs(x.permute(1, 0, 2).permute(1, 0, 2), h0)
    want = outputs(x.contiguous(), h0.contiguous())
    for g, w in zip(got, want, strict=True):
        assert g.tolist() == w.tolist()


def test_empty_batch(device_gpu_only: str) -> None:
    layer = nn.LSTM(4, 5).to(device_gpu_only)
    x = lucid.zeros(3, 0, 4, device=device_gpu_only, requires_grad=True)
    out, (h_n, c_n) = layer(x)
    assert out.shape == (3, 0, 5)
    assert h_n.shape == c_n.shape == (1, 0, 5)
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    for name, param in layer.named_parameters():
        assert param.grad is not None, name
        assert param.grad.abs().sum().item() == 0.0, name


def test_unbatched(device_gpu_only: str) -> None:
    layer = nn.LSTM(4, 5).to(device_gpu_only)
    lucid.manual_seed(1)
    x = lucid.randn(6, 4, device=device_gpu_only)
    out, (h_n, c_n) = layer(x)
    batched, (h_b, c_b) = layer(x.unsqueeze(1))
    assert out.tolist() == batched.squeeze(1).tolist()
    assert h_n.tolist() == h_b.squeeze(1).tolist()
    assert c_n.tolist() == c_b.squeeze(1).tolist()


@pytest.mark.parametrize("proj", [0, 3])
def test_inference_keeps_no_trajectories(proj: int, device_gpu_only: str) -> None:
    steps, batch, hidden = 64, 4, 32
    layer = nn.LSTM(8, hidden, proj_size=proj).to(device_gpu_only)
    x = lucid.randn(steps, batch, 8, device=device_gpu_only)
    x.sum().item()
    gates = steps * batch * 4 * hidden * 4

    before = lucid.metal.memory_allocated()
    with lucid.no_grad():
        kept = layer(x)
    kept[0].sum().item()
    assert lucid.metal.memory_allocated() - before < gates

    before = lucid.metal.memory_allocated()
    held = layer(x)
    held[0].sum().item()
    assert lucid.metal.memory_allocated() - before >= gates


# The Metal forward takes the input product 4 MiB at a time: at B = 64, H = 64
# that is 64 steps.  Below, at, and above one chunk, a last chunk of one step,
# and two chunks and one step.
@pytest.mark.parametrize("steps", [63, 64, 65, 129])
def test_chunked_input_product_matches_cpu_float64(
    steps: int, device_gpu_only: str
) -> None:
    case = _Case(steps, 64, 3, 64)
    want = _run(case, "cpu", lucid.float64, 1.0)
    got = _run(case, device_gpu_only, lucid.float32, 1.0)
    _assert_close(got, want, _TOLERANCE)

    layer = _layer(case, device_gpu_only, lucid.float32)
    lucid.manual_seed(1)
    x = lucid.randn(steps, 64, 3).to(device=device_gpu_only)
    h0 = lucid.randn(1, 64, 64).to(device=device_gpu_only)
    c0 = lucid.randn(1, 64, 64).to(device=device_gpu_only)
    with lucid.no_grad():
        out, (h_n, c_n) = layer(x, (h0, c0))
    plain = {"output": out, "h_n": h_n, "c_n": c_n}
    _assert_close(
        {k: v.to(device="cpu").to(lucid.float64) for k, v in plain.items()},
        {k: want[k] for k in plain},
        _TOLERANCE,
    )
