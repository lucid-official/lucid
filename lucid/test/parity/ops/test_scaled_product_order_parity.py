"""``addcmul``, ``addcdiv`` and ``addr`` scale their first factor first (LCD-1102).

``value * t1 * t2`` near the end of the range is finite or infinite by the order of the two
products, so each case puts the large number in another place.
"""

from typing import Any

import pytest

import lucid

pytestmark = pytest.mark.parity

_LARGE = {"float16": 6e4, "bfloat16": 3e38, "float32": 3e38, "float64": 1.5e308}
# (t1, t2, value) with "L" for the large number.  Every full product is L / 2.
_PLACES = [("L", 2.0, 0.25), ("L", 0.25, 2.0), (2.0, 0.25, "L"), (0.25, 2.0, "L"), (2.0, "L", 0.25)]
_OPS = ["addcmul", "addcdiv", "addr"]


def _call(lib: Any, op: str, dtype: str, t1: float, t2: float, value: float, **where: Any) -> float:
    kind = getattr(lib, dtype)

    def vector(x: float) -> Any:
        return lib.tensor([x], dtype=kind, **where)

    if op == "addr":
        zero = lib.zeros(1, 1, dtype=kind, **where)
        return float(lib.addr(zero, vector(t1), vector(t2), alpha=value).item())
    return float(getattr(lib, op)(vector(0.0), vector(t1), vector(t2), value=value).item())


@pytest.mark.parametrize("place", _PLACES, ids=str)
@pytest.mark.parametrize("dtype", sorted(_LARGE))
@pytest.mark.parametrize("op", _OPS)
def test_the_product_overflows_where_the_reference_does(
    ref: Any, device: str, op: str, dtype: str, place: tuple[float | str, ...]
) -> None:
    if device == "metal" and dtype == "float64":
        pytest.skip("Metal has no float64")
    t1, t2, value = (_LARGE[dtype] if x == "L" else float(x) for x in place)
    if op == "addcdiv":
        if place[1] == "L":
            pytest.skip("the divisor would be subnormal, which Metal reads as 0")
        t2 = 1 / t2
    got = _call(lucid, op, dtype, t1, t2, value, device=device)
    assert got == _call(ref, op, dtype, t1, t2, value)
