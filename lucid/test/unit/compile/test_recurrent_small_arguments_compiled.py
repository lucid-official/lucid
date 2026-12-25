"""Compiled recurrent layers keep small states, in relative error (LCD-1195).

``nn.LSTM`` was lowered to MPSGraph's LSTM op, whose own ``tanh`` answers 0 for
1e-9: a compiled LSTM was 1% off at inputs of 1e-2 and all zeros at 1e-9, within
an absolute tolerance of everything that compared compiled with eager.  Here each
recurrent layer is compiled, value and parameter gradient, and compared with
eager relative to the size of the tensor compared.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import pytest

import lucid
import lucid.nn as nn
from lucid.compile import make_step
from lucid.compile._core.fallback import CompileFallbackWarning

_SCALES = (1e-9, 1e-7, 1e-4, 1e-2, 1.0, 1e2)
_STEPS, _BATCH, _INPUT, _HIDDEN = 5, 3, 4, 8

# "lstm_out" reads the output alone: the form that was lowered, since reading
# ``c_n`` already fell back.
_LAYERS: dict[str, Callable[..., nn.Module]] = {
    "lstm": nn.LSTM,
    "lstm_out": nn.LSTM,
    "gru": nn.GRU,
    "rnn": nn.RNN,
}


@dataclass(frozen=True)
class _Dtype:
    name: str
    # Five steps of products and sums, in units of the dtype's epsilon.
    tolerance: float
    # Below the smallest of these a half is subnormal, with no relative accuracy.
    scales: tuple[float, ...]


_DTYPES = (
    _Dtype("float32", 32 * 2.0**-23, _SCALES),
    _Dtype("float16", 16 * 2.0**-10, tuple(s for s in _SCALES if s >= 1e-4)),
)

_CASES = [
    pytest.param(layer, dtype, scale, id=f"{layer}-{dtype.name}-{scale:g}")
    for layer in _LAYERS
    for dtype in _DTYPES
    for scale in dtype.scales
]


class _Recurrent(nn.Module):
    """The layer with zero biases, so that small inputs give small states."""

    def __init__(self, layer: str, dtype: _Dtype, device: str) -> None:
        super().__init__()
        self._output_only = layer == "lstm_out"
        lucid.manual_seed(0)
        self.layer = _LAYERS[layer](_INPUT, _HIDDEN)
        with lucid.no_grad():
            for name, param in self.layer.named_parameters():
                if name.startswith("bias"):
                    param.zero_()
        self.to(device=device, dtype=getattr(lucid, dtype.name))

    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, ...]:
        out, state = self.layer(x)
        if self._output_only:
            return (out,)
        return (out, *state) if isinstance(state, tuple) else (out, state)


def _input(dtype: _Dtype, scale: float, device: str) -> lucid.Tensor:
    lucid.manual_seed(1)
    x = lucid.randn(_STEPS, _BATCH, _INPUT, device=device) * scale
    return x.to(getattr(lucid, dtype.name))


def _off(got: lucid.Tensor, want: lucid.Tensor, tolerance: float) -> float:
    """The largest difference over the largest element of ``want``, in tolerances."""
    size = float(want.abs().max().item())
    gap = float((got - want).abs().max().item())
    if size == 0.0:
        return gap
    return gap / size / tolerance


def _loss(out: tuple[lucid.Tensor, ...], weight: lucid.Tensor) -> lucid.Tensor:
    # The outputs and the last state (the cell state of an LSTM).
    return (out[0] * weight).sum() + out[-1].sum()


@pytest.mark.parametrize(("layer", "dtype", "scale"), _CASES)
def test_compiled_recurrent_value_is_eagers(
    layer: str, dtype: _Dtype, scale: float, device_gpu_only: str
) -> None:
    model = _Recurrent(layer, dtype, device_gpu_only).eval()
    x = _input(dtype, scale, device_gpu_only)
    compiled = lucid.compile(model)
    with lucid.no_grad(), warnings.catch_warnings():
        # An LSTM is not lowered and falls back; its answer is held all the same.
        warnings.simplefilter("ignore", CompileFallbackWarning)
        want = model(x)
        compiled(x)
        got = compiled(x)
    for index, (g, w) in enumerate(zip(got, want, strict=True)):
        assert _off(g, w, dtype.tolerance) <= 1.0, f"output {index}"


@pytest.mark.parametrize(("layer", "dtype", "scale"), _CASES)
def test_compiled_recurrent_gradient_is_eagers(
    layer: str, dtype: _Dtype, scale: float, device_gpu_only: str
) -> None:
    eager = _Recurrent(layer, dtype, device_gpu_only)
    model = _Recurrent(layer, dtype, device_gpu_only)
    x = _input(dtype, scale, device_gpu_only)
    weight = lucid.linspace(-1.0, 1.0, _HIDDEN, device=device_gpu_only).to(x.dtype)

    _loss(eager(x), weight).backward()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        step = make_step(model, _loss)
        step(x, weight).backward()
    # GRU and RNN must be held to this compiled, not through a fallback.
    assert layer.startswith("lstm") or not step.eager_only

    want = dict(eager.named_parameters())
    for name, param in model.named_parameters():
        assert param.grad is not None and want[name].grad is not None, name
        assert _off(param.grad, want[name].grad, dtype.tolerance) <= 1.0, name
