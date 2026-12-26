"""A compiled half chain rounds once, and that is not the worse answer (LCD-1272).

Eager rounds a float16 / bfloat16 value after every operation; a fused kernel holds the
intermediate values in float32.  The two therefore differ in the last bits, which the
docstrings of ``lucid.compile`` and ``compile_optimizer`` state as a limit.  These tests
hold the other half of that statement: the compiled answer is no further from float64.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="compiled programs run on Metal")

_T = lucid.Tensor
_HALVES = pytest.mark.parametrize(
    "dtype", [lucid.float16, lucid.bfloat16], ids=["float16", "bfloat16"]
)
# Both errors are means over 4096 values; a tie moves by far less than this.
_TIE = 1.02


def _draws(count: int, scale: float = 1.0) -> list[_T]:
    lucid.manual_seed(0)
    return [lucid.randn(4096, dtype=lucid.float64) * scale for _ in range(count)]


def _error(got: _T, exact: _T) -> float:
    return (got.detach().cpu().to(lucid.float64) - exact.detach()).abs().mean().item()


_CHAINS: dict[str, Callable[[_T, _T, _T], _T]] = {
    "sum-of-three": lambda a, b, c: (a + b) + c,
    "multiply-add": lambda a, b, c: a * b + c,
    "affine": lambda a, b, c: (a - b) * c + a,
}


@_HALVES
@pytest.mark.parametrize("name", list(_CHAINS))
def test_a_fused_half_chain_is_no_less_accurate(name: str, dtype: lucid.dtype) -> None:
    fn = _CHAINS[name]
    halves = [x.to(dtype) for x in _draws(3)]
    exact = fn(*(x.to(lucid.float64) for x in halves))
    on_gpu = [x.to("metal") for x in halves]
    eager, compiled = _error(fn(*on_gpu), exact), _error(lucid.compile(fn)(*on_gpu), exact)
    assert compiled <= eager * _TIE


_OPTIMIZERS: dict[str, Callable[[list[nn.Parameter]], optim.Optimizer]] = {
    "sgd": lambda ps: optim.SGD(ps, lr=0.1, momentum=0.9),
    "adam": lambda ps: optim.Adam(ps, lr=0.1, eps=1e-3),
    "rmsprop": lambda ps: optim.RMSprop(ps, lr=0.1, eps=1e-3),
}


@_HALVES
@pytest.mark.parametrize("name", list(_OPTIMIZERS))
def test_a_compiled_half_step_is_no_less_accurate(name: str, dtype: lucid.dtype) -> None:
    start, *grads = (x.to(dtype) for x in _draws(3, scale=0.3))

    def after_two_steps(run_dtype: lucid.dtype, device: str, compiled: bool) -> _T:
        p = nn.Parameter(start.to(run_dtype).to(device))
        opt = _OPTIMIZERS[name]([p])
        step = lucid.compile.compile_optimizer(opt) if compiled else opt
        for g in grads:
            p.grad = g.to(run_dtype).to(device)
            step.step()
        return p

    exact = after_two_steps(lucid.float64, "cpu", compiled=False)
    eager = _error(after_two_steps(dtype, "metal", compiled=False), exact)
    assert _error(after_two_steps(dtype, "metal", compiled=True), exact) <= eager * _TIE
