"""An exported clamp with a NaN bound answers NaN, as eager does (LCD-1192)."""

import math

import pytest

import lucid
import lucid.coreml as cml
import lucid.nn as nn
from lucid._C import engine as _C_engine

pytestmark = pytest.mark.skipif(
    not hasattr(_C_engine, "coreml"), reason="the engine was built without the Core ML writer"
)


class _Clamp(nn.Module):
    def __init__(self, lo: float | None, hi: float | None) -> None:
        super().__init__()
        self._bounds = (lo, hi)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return lucid.clamp(x, *self._bounds)


@pytest.mark.parametrize(("lo", "hi"), [(math.nan, None), (-1.0, math.nan)], ids=str)
def test_a_nan_bound_exports_as_nan(lo: float | None, hi: float | None, tmp_path: object) -> None:
    x = lucid.tensor([[-1.5, 0.0, 2.0]])
    exported = cml.export(_Clamp(lo, hi).eval(), x, f"{tmp_path}/clip.mlpackage")
    try:
        got = exported.predict(x)
    finally:
        exported.close()
    assert got.shape == x.shape
    assert bool(lucid.isnan(got).all().item()), got
