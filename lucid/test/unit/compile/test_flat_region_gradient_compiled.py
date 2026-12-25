"""A compiled step drops the gradient of a flat region, as the eager one does.

The eager rules are pinned in
``unit/autograd/test_flat_region_gradient.py``; here the incoming gradient is
planted through the loss and both steps must move the parameter alike
(LCD-1212).
"""

import math
import warnings

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
import lucid.optim as optim
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.compile._entry.function import compiled_step

_NAN = float("nan")
_INF = float("inf")
_PERIOD = [5.0, -5.0, 0.0, 0.5, _NAN, 2.0, -2.0, 3.0, -3.0, 6.0, 1.0, -1.0, 0.2, 0.3, 7.0, -7.0]


_OPS = {
    "clamp": lambda x: lucid.clamp(x, 0.0, 1.0),
    "relu6": F.relu6,
    "hardsigmoid": F.hardsigmoid,
    "hardswish": F.hardswish,
    "maximum": lambda x: lucid.maximum(x, lucid.full_like(x, 0.2)),
    "minimum": lambda x: lucid.minimum(x, lucid.full_like(x, 0.2)),
    "max": lambda x: lucid.max(x).reshape(1),
    "min": lambda x: lucid.min(x).reshape(1),
    "trace": lambda x: lucid.trace(x.reshape(8, 8)).reshape(1),
    "diagonal": lambda x: lucid.diagonal(x.reshape(8, 8)),
}


class _Scaled(nn.Module):
    def __init__(self, op, device: str) -> None:
        super().__init__()
        self.a = nn.Parameter(lucid.tensor(_PERIOD * 4, device=device))
        self.op = op

    def forward(self, x):
        return self.op(self.a * x)


def _step(op, device: str, incoming: float, compiled: bool) -> list[float]:
    model = _Scaled(op, device)
    opt = optim.SGD(model.parameters(), lr=1.0)
    x = lucid.ones((1,), device=device)
    with lucid.no_grad():
        seed = lucid.full(model(x).shape, incoming, device=device)

    def loss(out):
        return (out * seed).sum()

    if compiled:
        compiled_step(model, x, loss)
    else:
        loss(model(x)).backward()
    opt.step()
    return model.a.detach().tolist()


@pytest.mark.parametrize("incoming", [_INF, _NAN, -3.0])
@pytest.mark.parametrize("name", list(_OPS))
def test_compiled_matches_eager(name, incoming, device_gpu_only):
    eager = _step(_OPS[name], device_gpu_only, incoming, compiled=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        got = _step(_OPS[name], device_gpu_only, incoming, compiled=True)
    for i, (g, w) in enumerate(zip(got, eager, strict=True)):
        if math.isnan(w):
            assert math.isnan(g), (i, g, w)
        else:
            assert g == pytest.approx(w, rel=1e-6), (i, g, w)
