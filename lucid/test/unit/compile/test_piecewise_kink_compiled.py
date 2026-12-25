"""A compiled step gives prelu and margin_ranking_loss the eager gradient at a kink.

The eager rules are held to the reference in
``unit/autograd/test_piecewise_kink_parity.py`` (LCD-1213).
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
_POINTS = [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, _NAN, _INF] * 8


class _Shifted(nn.Module):
    """``x + a`` with ``a`` zero: the gradient of ``a`` is the gradient of the input."""

    def __init__(self, op: str, device: str) -> None:
        super().__init__()
        self.a = nn.Parameter(lucid.zeros(64, device=device))
        self.w = nn.Parameter(lucid.tensor([0.25], device=device))
        self.op = op

    def forward(self, x):
        y = x + self.a
        if self.op == "prelu":
            return F.prelu(y, self.w)
        ones = lucid.ones_like(y)
        return (
            F.margin_ranking_loss(y, lucid.zeros_like(y), ones, margin=0.5, reduction="none")
            * self.w
        )


def _step(op: str, device: str, compiled: bool) -> list[float]:
    model = _Shifted(op, device)
    opt = optim.SGD(model.parameters(), lr=1.0)
    x = lucid.tensor(_POINTS, device=device)

    def loss(out):
        return out.sum()

    if compiled:
        compiled_step(model, x, loss)
    else:
        loss(model(x)).backward()
    opt.step()
    return model.a.detach().tolist() + model.w.detach().tolist()


@pytest.mark.parametrize("op", ["prelu", "margin_ranking_loss"])
def test_compiled_matches_eager(op: str, device_gpu_only: str) -> None:
    eager = _step(op, device_gpu_only, compiled=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        got = _step(op, device_gpu_only, compiled=True)
    for i, (g, w) in enumerate(zip(got, eager, strict=True)):
        if math.isnan(w):
            assert math.isnan(g), (i, g, w)
        else:
            assert g == pytest.approx(w, rel=1e-6), (i, g, w)
