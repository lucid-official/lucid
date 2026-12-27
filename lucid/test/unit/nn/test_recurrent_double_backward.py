"""Second derivatives of ``nn.LSTM`` / ``nn.GRU`` / ``nn.RNN`` (LCD-1307).

The LSTM and, on Metal, the GRU and RNN run their first derivative in kernels
that autograd cannot follow.  Under ``create_graph`` each takes its gradients
from the recurrence run again as recorded ops.  Finite differences in float64
on the CPU hold the second derivative; the CPU in float64 then holds both
devices.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid.autograd import gradcheck, gradgradcheck

_KINDS = ("lstm", "lstm_proj", "lstm_bi", "gru", "tanh", "relu")

# In float32 epsilons of the largest element of the tensor compared.
_TOLERANCE = 2048 * 2.0**-23


def _layer(kind: str, device: str, dtype: lucid.dtype) -> nn.Module:
    lucid.manual_seed(0)
    layer: nn.Module
    if kind == "lstm":
        layer = nn.LSTM(3, 4)
    elif kind == "lstm_proj":
        layer = nn.LSTM(3, 4, proj_size=2)
    elif kind == "lstm_bi":
        layer = nn.LSTM(3, 4, num_layers=2, bidirectional=True)
    elif kind == "gru":
        layer = nn.GRU(3, 4)
    else:
        layer = nn.RNN(3, 4, nonlinearity=kind)
    return layer.to(device=device, dtype=dtype)


def _operands(kind: str, layer: nn.Module) -> list[lucid.Tensor]:
    """The input and initial states, as leaves."""
    lucid.manual_seed(1)
    rows = 4 if kind == "lstm_bi" else 1
    wide = 2 if kind == "lstm_proj" else 4
    shapes = [(3, 2, 3), (rows, 2, wide)]
    if kind.startswith("lstm"):
        shapes.append((rows, 2, 4))
    weight = next(layer.parameters())
    made = []
    for shape in shapes:
        t = lucid.randn(*shape).to(device=weight.device, dtype=weight.dtype).detach()
        t.requires_grad = True
        made.append(t)
    return made


def _forward(kind: str, layer: nn.Module) -> Callable[..., tuple[lucid.Tensor, ...]]:
    def run(x: lucid.Tensor, *states: lucid.Tensor) -> tuple[lucid.Tensor, ...]:
        if kind.startswith("lstm"):
            out, (h_n, c_n) = layer(x, (states[0], states[1]))
            return out, h_n, c_n
        out, h_n = layer(x, states[0])
        return out, h_n

    return run


@pytest.mark.parametrize("kind", _KINDS)
def test_second_derivative_matches_finite_differences(kind: str) -> None:
    layer = _layer(kind, "cpu", lucid.float64)
    operands = _operands(kind, layer)
    run = _forward(kind, layer)

    def total(*operands: lucid.Tensor) -> lucid.Tensor:
        squares = [out.square().sum() for out in run(*operands)]
        return sum(squares[1:], squares[0])

    assert gradcheck(total, operands)
    assert gradgradcheck(total, operands)


def _second(
    kind: str, device: str, dtype: lucid.dtype, used: tuple[int, ...]
) -> dict[str, lucid.Tensor]:
    """A first gradient through the outputs ``used``, and the gradients of its
    squared norm with respect to every operand and weight."""
    layer = _layer(kind, device, dtype)
    operands = _operands(kind, layer)
    outputs = _forward(kind, layer)(*operands)
    total = outputs[used[0]].square().sum()
    for i in used[1:]:
        total = total + outputs[i].square().sum()
    first = lucid.autograd.grad(total, operands, create_graph=True)
    sum((g.square().sum() for g in first[1:]), first[0].square().sum()).backward()

    found = {f"first{i}": g for i, g in enumerate(first)}
    found.update({f"operand{i}": t.grad for i, t in enumerate(operands)})
    found.update({name: p.grad for name, p in layer.named_parameters()})
    return {
        k: v.detach().to(device="cpu").to(lucid.float64) for k, v in found.items() if v is not None
    }


def _assert_close(
    got: dict[str, lucid.Tensor], want: dict[str, lucid.Tensor], tolerance: float
) -> None:
    assert got.keys() == want.keys()
    for name, ref in want.items():
        size = float(ref.abs().max().item())
        gap = float((got[name] - ref).abs().max().item())
        assert gap <= tolerance * size, f"{name}: {gap} against {size}"


@pytest.mark.parametrize("used", [(0,), (1,), (0, 1)])
@pytest.mark.parametrize("kind", _KINDS)
def test_devices_match_cpu_float64(kind: str, used: tuple[int, ...], device: str) -> None:
    got = _second(kind, device, lucid.float32, used)
    _assert_close(got, _second(kind, "cpu", lucid.float64, used), _TOLERANCE)


@pytest.mark.parametrize("used", [(2,), (1, 2)])
def test_cell_state_alone(used: tuple[int, ...], device: str) -> None:
    got = _second("lstm", device, lucid.float32, used)
    _assert_close(got, _second("lstm", "cpu", lucid.float64, used), _TOLERANCE)


def test_first_gradient_is_the_eager_one(device: str) -> None:
    layer = _layer("lstm_bi", device, lucid.float32)
    operands = _operands("lstm_bi", layer)

    def first(create_graph: bool) -> list[lucid.Tensor]:
        out, _ = layer(operands[0], (operands[1], operands[2]))
        leaves = [*operands, *layer.parameters()]
        return list(lucid.autograd.grad(out.square().sum(), leaves, create_graph=create_graph))

    for g, w in zip(first(True), first(False), strict=True):
        assert float((g - w).abs().max().item()) <= _TOLERANCE * float(w.abs().max().item())


def test_backward_and_retain_graph(device: str) -> None:
    layer = _layer("lstm", device, lucid.float32)
    x = _operands("lstm", layer)[0]
    out, _ = layer(x)
    out.sum().backward(create_graph=True)
    assert x.grad is not None and x.grad.grad_fn is not None
    once = x.grad.detach()
    x.grad = None
    out.sum().backward()
    assert float((x.grad - once).abs().max().item()) <= 1e-5


def test_writes_the_eager_backward_allows(device: str) -> None:
    # The eager BPTT reads neither ``c0`` nor the biases.  Running the
    # recurrence again takes ``c0`` from the cells kept, and refuses a bias
    # that has changed.
    layer = _layer("lstm", device, lucid.float32)
    x, h0, c0 = (t.detach() for t in _operands("lstm", layer))
    x.requires_grad = True
    out, _ = layer(x, (h0, c0))

    def first() -> list[float]:
        total = out.square().sum()
        (g,) = lucid.autograd.grad(total, [x], retain_graph=True, create_graph=True)
        return g.flatten().tolist()

    squares = out.square().sum()
    before = first()
    c0.add_(1.0)
    assert first() == before
    with lucid.no_grad():
        layer.bias_ih_l0.add_(1.0)
    with pytest.raises(RuntimeError):
        lucid.autograd.grad(squares, [x], create_graph=True)


@pytest.mark.parametrize("autocast", ["float16", "bfloat16"])
def test_second_derivative_of_an_autocast_forward(autocast: str, device_gpu_only: str) -> None:
    layer = _layer("lstm", device_gpu_only, lucid.float32)
    x = _operands("lstm", layer)[0]
    with lucid.amp.autocast("metal", dtype=getattr(lucid, autocast)):
        out, _ = layer(x)
        (first,) = lucid.autograd.grad(out.square().sum(), [x], create_graph=True)
    first.float().square().sum().backward()
    assert x.grad is not None
    assert bool(lucid.isfinite(x.grad).all().item())
    assert x.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("kind", ["lstm", "lstm_proj"])
def test_states_that_take_no_gradient(kind: str, dtype: str, device: str) -> None:
    # ``c0`` is then not held: the recurrence reads it back from the cells kept.
    layer = _layer(kind, device, getattr(lucid, dtype))
    x, h0, c0 = _operands(kind, layer)

    def first(create_graph: bool) -> lucid.Tensor:
        out, _ = layer(x, (h0.detach(), c0.detach()))
        (g,) = lucid.autograd.grad(out.square().sum(), [x], create_graph=create_graph)
        return g.detach().to(device="cpu").to(lucid.float64)

    want = first(False)
    tolerance = {"float32": 1e-5, "float16": 2.0**-6, "bfloat16": 2.0**-3}[dtype]
    assert float((first(True) - want).abs().max().item()) <= tolerance * float(
        want.abs().max().item()
    )
