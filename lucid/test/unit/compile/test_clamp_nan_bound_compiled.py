"""A compiled clamp with a NaN bound answers NaN, as eager does (LCD-1192)."""

import math
import warnings
from collections.abc import Callable

import pytest

import lucid
import lucid.nn.functional as F
from lucid.compile._core.fallback import CompileFallbackWarning

_NAN = math.nan

_OPS: dict[str, Callable[[lucid.Tensor], lucid.Tensor]] = {
    "min": lambda t: lucid.clamp(t, min=_NAN),
    "max": lambda t: lucid.clamp(t, max=_NAN),
    "min-finite-max": lambda t: lucid.clamp(t, _NAN, 1.0),
    "hardtanh": lambda t: F.hardtanh(t, -1.0, _NAN),
}


@pytest.mark.xfail(strict=True, reason="LCD-1192: the compiled clip drops a NaN bound")
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("name", list(_OPS))
def test_a_compiled_nan_bound(device_gpu_only: str, name: str, dtype: str) -> None:
    x = lucid.tensor([-1.5, 0.0, 2.0], dtype=getattr(lucid, dtype), device=device_gpu_only)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        out = lucid.compile(_OPS[name])(x)
    assert bool(lucid.isnan(out).all().item()), out
