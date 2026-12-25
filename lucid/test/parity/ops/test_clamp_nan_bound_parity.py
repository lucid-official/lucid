"""NaN, infinite and inverted clamp bounds against the reference (LCD-1192)."""

import math
from types import ModuleType

import pytest

import lucid
import lucid.nn.functional as F

_NAN = math.nan
_INF = math.inf
_VALUES = [-1.5, 0.0, 2.0, _NAN, _INF, -_INF]
_BOUNDS = [(_NAN, 1.0), (-1.0, _NAN), (_NAN, _NAN), (-_INF, _INF), (-1.0, 1.0)]
_CLAMP_ONLY = [(_NAN, None), (None, _NAN), (_INF, None), (None, -_INF), (1.0, -1.0)]


def _same(got: list[float], want: list[float]) -> None:
    for g, w in zip(got, want, strict=True):
        assert g == w or (math.isnan(g) and math.isnan(w)), (got, want)


@pytest.mark.parity
@pytest.mark.parametrize(("lo", "hi"), _BOUNDS + _CLAMP_ONLY, ids=str)
def test_clamp_matches_the_reference(
    ref: ModuleType, device: str, lo: float | None, hi: float | None
) -> None:
    x = lucid.tensor(_VALUES, device=device)
    x.requires_grad = True
    r = ref.tensor(_VALUES, requires_grad=True)
    out, want = lucid.clamp(x, lo, hi), ref.clamp(r, lo, hi)
    out.sum().backward()
    want.sum().backward()
    _same(out.tolist(), want.tolist())
    assert x.grad is not None
    _same(x.grad.tolist(), r.grad.tolist())


@pytest.mark.parity
@pytest.mark.parametrize(("lo", "hi"), _BOUNDS, ids=str)
def test_hardtanh_values_match_the_reference(
    ref: ModuleType, device: str, lo: float, hi: float
) -> None:
    got = F.hardtanh(lucid.tensor(_VALUES, device=device), lo, hi)
    want = ref.nn.functional.hardtanh(ref.tensor(_VALUES), lo, hi)
    _same(got.tolist(), want.tolist())


@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    reason="LCD-1192: hardtanh's gradient is zero at a NaN bound and at a NaN input",
)
@pytest.mark.parametrize(("lo", "hi"), [b for b in _BOUNDS if b != (-_INF, _INF)], ids=str)
def test_hardtanh_gradient_matches_the_reference(
    ref: ModuleType, device: str, lo: float, hi: float
) -> None:
    x = lucid.tensor(_VALUES, device=device)
    x.requires_grad = True
    r = ref.tensor(_VALUES, requires_grad=True)
    F.hardtanh(x, lo, hi).sum().backward()
    ref.nn.functional.hardtanh(r, lo, hi).sum().backward()
    assert x.grad is not None
    _same(x.grad.tolist(), r.grad.tolist())
