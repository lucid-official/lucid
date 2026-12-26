"""A hidden key of an exported attention has weight exactly 0 (LCD-1268).

The emitter hid the future of ``is_causal=True`` with ``-1e4``, so a package attended to it
when the visible scores were lower than that.  A causal mask with a cache offset or an
``attn_mask`` arrives as a traced ``-inf`` mask; a query with no visible key answers zeros,
as eager does.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.coreml as cml
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.test._helpers.compare import assert_close

pytestmark = pytest.mark.skipif(
    not hasattr(_C_engine, "coreml"), reason="the engine was built without the Core ML writer"
)


class _Attend(nn.Module):
    """Queries of ``x`` against keys whose first row scores far below the others."""

    def __init__(self, keys: int, **kwargs: object) -> None:
        super().__init__()
        self.kwargs = kwargs
        signs = [[-1.0, -1.0]] + [[1.0, 1.0]] * (keys - 1)
        self.register_buffer("signs", lucid.tensor(signs))
        self.register_buffer("v", lucid.arange(keys * 2).float().reshape(1, 1, keys, 2))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        k = self.signs * x[..., :1, :1]
        return F.scaled_dot_product_attention(x, k, self.v, **self.kwargs)


def _causal() -> nn.Module:
    return _Attend(4, is_causal=True)


def _cache_offset() -> nn.Module:
    """Four queries after two cached keys: not square, so the mask is traced."""
    return _Attend(6, is_causal=True)


def _bool_mask_with_a_dead_row() -> nn.Module:
    keep = lucid.tril(lucid.ones(4, 4, dtype=lucid.bool_), -1)
    return _Attend(4, attn_mask=keep)


def _float_mask_and_causal() -> nn.Module:
    bias = lucid.zeros(4, 4)
    bias = lucid.masked_fill(bias, lucid.eye(4) > 0.5, float("-inf"))
    return _Attend(4, attn_mask=bias, is_causal=True)


_CASES: dict[str, Callable[[], nn.Module]] = {
    "causal": _causal,
    "cache-offset": _cache_offset,
    "dead-row": _bool_mask_with_a_dead_row,
    "float-mask-causal": _float_mask_and_causal,
}


@pytest.mark.parametrize("units", [cml.ComputeUnits.CPU_ONLY, cml.ComputeUnits.ALL], ids=str)
@pytest.mark.parametrize("precision", [cml.Precision.FLOAT16, cml.Precision.FLOAT32], ids=str)
@pytest.mark.parametrize("scale", [1.0, 100.0, 150.0])
@pytest.mark.parametrize("name", list(_CASES))
def test_a_hidden_key_is_never_attended(
    name: str, scale: float, precision: cml.Precision, units: cml.ComputeUnits, tmp_path: Path
) -> None:
    model = _CASES[name]().eval()
    x = lucid.ones(1, 1, 4, 2) * scale
    want = model(x)
    path = str(tmp_path / "m.mlpackage")
    with cml.export(model, x, path, precision=precision, compute_units=units) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    assert bool(lucid.isfinite(answer).all().item()), answer.tolist()
    assert answer.reshape(-1).tolist() == pytest.approx(want.reshape(-1).tolist(), abs=2e-2)


class _Extrema(nn.Module):
    """Rows that are all one infinity, mixed rows and a finite row."""

    def __init__(self, half: bool) -> None:
        super().__init__()
        self.half_operand = half

    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, ...]:
        if self.half_operand:
            x = x.half()
        found = x.amax(dim=-1), x.amin(dim=-1), x.amax(dim=0, keepdim=True)
        return tuple(v.float() for v in found)


@pytest.mark.parametrize("half", [False, True], ids=["body", "half-operand"])
@pytest.mark.parametrize("precision", [cml.Precision.FLOAT16, cml.Precision.FLOAT32], ids=str)
def test_an_all_infinite_slice_reduces_to_infinity(
    precision: cml.Precision, half: bool, tmp_path: Path
) -> None:
    """An explicit half operand keeps its type in a float32 body, and so does its bound."""
    low, high = float("-inf"), float("inf")
    x = lucid.tensor([[low, low], [high, high], [low, 2.0], [high, 2.0], [1.0, 2.0]])
    model = _Extrema(half).eval()
    path = str(tmp_path / "m.mlpackage")
    with cml.export(
        model, x, path, precision=precision, compute_units=cml.ComputeUnits.CPU_ONLY
    ) as package:
        answer = package.predict(x)
    assert isinstance(answer, dict)
    for got, want in zip(answer.values(), model(x), strict=True):
        assert got.tolist() == want.tolist()


class _Triangle(nn.Module):
    """Both triangles of a bool, an integer and a float matrix."""

    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, ...]:
        flags, whole = x > 0.0, x.to(lucid.int32)
        kept = lucid.tril(flags, -1).to(lucid.int32), lucid.triu(flags).to(lucid.int32)
        return (*kept, lucid.tril(whole), lucid.triu(whole, 1), lucid.tril(x), lucid.triu(x, 1))


def test_a_triangle_of_any_dtype_exports(tmp_path: Path) -> None:
    x = lucid.tensor([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0], [-7.0, 8.0, 9.0]])
    model = _Triangle().eval()
    path = str(tmp_path / "m.mlpackage")
    with cml.export(model, x, path, compute_units=cml.ComputeUnits.CPU_ONLY) as package:
        answer = package.predict(x)
    assert isinstance(answer, dict)
    for got, want in zip(answer.values(), model(x), strict=True):
        assert got.tolist() == want.tolist()


class _SelfAttend(nn.Module):
    """Unmasked attention of the input over itself."""

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return F.scaled_dot_product_attention(x, x, x + 1.0)


@pytest.mark.parametrize(
    "units",
    [cml.ComputeUnits.CPU_ONLY, cml.ComputeUnits.CPU_AND_GPU, cml.ComputeUnits.ALL],
    ids=str,
)
@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16], ids=str)
def test_scores_past_the_half_range_stay_finite(
    dtype: lucid.dtype, units: cml.ComputeUnits, tmp_path: Path
) -> None:
    """``q @ k`` is 102400 here, infinite in float16; scaled by ``1/16`` it fits."""
    x = lucid.full((1, 4, 256), 20.0, dtype=dtype)
    model, path = _SelfAttend().eval(), tmp_path / "m.mlpackage"
    with cml.export(
        model, x, path, precision=cml.Precision.FLOAT16, compute_units=units
    ) as package:
        assert_close(package.predict(x), model(x), atol=2e-2)
