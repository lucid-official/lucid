"""A compiled complex matrix product takes eager's form (LCD-1310).

Eager Metal forms it from four real products for large matrices and for large batches of
small ones, from MLX's three elsewhere, and the two differ at an infinite part.  Each case
here has one, on both sides of every threshold.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.compile._entry.step import make_step
from lucid.test.unit.compile._helpers import COMPILE_DEVICE


def _metal_ok() -> bool:
    try:
        lucid.zeros(1).to(COMPILE_DEVICE)
    except Exception:  # noqa: BLE001 — any failure means no Metal here
        return False
    return True


pytestmark = pytest.mark.skipif(not _metal_ok(), reason="Metal unavailable")


def _operand(shape: tuple[int, ...], special: float | None, seed: int) -> lucid.Tensor:
    lucid.manual_seed(seed)
    re = lucid.randn(*shape, device=COMPILE_DEVICE)
    im = lucid.randn(*shape, device=COMPILE_DEVICE)
    if special is not None:
        flat = re.reshape(-1).clone()
        flat[1] = special
        re = flat.reshape(*shape)
    return lucid.complex(re, im)


def _same(got: lucid.Tensor, want: lucid.Tensor) -> None:
    assert got.shape == want.shape
    for part in (lucid.real, lucid.imag):
        g, w = part(got), part(want)
        close = (g - w).abs() <= 1e-3 * (1 + w.abs())
        same = lucid.where(lucid.isfinite(w), close, (g == w) | (lucid.isnan(g) & lucid.isnan(w)))
        assert bool(same.all().item()), int((~same).sum().item())


def _matmul(a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
    return a @ b


_CASES: dict[str, tuple[Callable[..., lucid.Tensor], tuple[int, ...], tuple[int, ...]]] = {
    "rows-under-large": (_matmul, (767, 768), (768, 768)),
    "inner-axis-under-large": (_matmul, (768, 767), (767, 768)),
    "columns-under-large": (_matmul, (768, 768), (768, 767)),
    "large": (_matmul, (768, 768), (768, 768)),
    "large-batched": (_matmul, (2, 768, 768), (768, 768)),
    "batch-under": (_matmul, (31, 8, 8), (31, 8, 8)),
    "batch": (_matmul, (32, 8, 8), (32, 8, 8)),
    "batch-one-matrix": (_matmul, (32, 8, 8), (8, 8)),
    "batch-broadcast": (_matmul, (4, 1, 8, 8), (8, 8, 8)),
    "small-side": (_matmul, (32, 32, 32), (32, 32, 32)),
    "small-side-over": (_matmul, (32, 33, 33), (32, 33, 33)),
    "batch-two-rows": (_matmul, (32, 2, 8), (32, 8, 2)),
    "inner-under-large": (lucid.linalg.inner, (767, 768), (768, 768)),
    "inner-large": (lucid.linalg.inner, (768, 768), (768, 768)),
    "inner-large-flattened": (lucid.linalg.inner, (24, 32, 768), (768, 768)),
    "inner-batch": (lucid.linalg.inner, (32, 8, 8), (8, 8)),
}


@pytest.mark.parametrize("special", [None, float("inf"), float("nan")])
@pytest.mark.parametrize("name", _CASES)
def test_a_complex_product_matches_eager(name: str, special: float | None) -> None:
    fn, a_shape, b_shape = _CASES[name]
    a, b = _operand(a_shape, special, 1), _operand(b_shape, None, 2)
    compiled = lucid.compile(fn)
    with lucid.no_grad():
        _same(compiled(a, b), fn(a, b))
    assert not compiled.cache_info()["eager_only"]


class _Imag(nn.Module):
    """A real loss of a complex product, so a step lowers it."""

    def __init__(self, b: lucid.Tensor) -> None:
        super().__init__()
        self.p = nn.Parameter(lucid.ones(1, device=COMPILE_DEVICE))
        self.register_buffer("b", b)

    def forward(self, a: lucid.Tensor) -> lucid.Tensor:
        y = lucid.imag(a @ self.b)
        return lucid.nan_to_num(y, nan=7.0, posinf=9.0, neginf=-9.0) * self.p


@pytest.mark.parametrize("shape", [(32, 8, 8), (768, 768)])
def test_a_step_forms_the_product_as_eager_does(shape: tuple[int, ...]) -> None:
    a, b = _operand(shape, float("inf"), 1), _operand(shape, None, 2)
    step = make_step(_Imag(b), lambda y: y.sum())
    got = step(a)
    assert not step.eager_only
    want = _Imag(b)(a).sum()
    assert got.item() == pytest.approx(want.item(), rel=1e-4)


class _Product(nn.Module):
    def forward(self, a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
        return a @ b


def _dynamic_keys(sizes: tuple[int, ...], side: int) -> list[bool]:
    compiled = lucid.compile(_Product(), dynamic=True)
    with lucid.no_grad():
        for batch in sizes:
            a = _operand((batch, side, side), float("inf"), 1)
            b = _operand((batch, side, side), None, 2)
            _same(compiled(a, b), a @ b)
    assert not compiled.cache_info()["eager_only"]
    return [key.dynamic for key in compiled.cache_info()["keys"]]


def test_a_batch_the_form_depends_on_compiles_per_size() -> None:
    assert not any(_dynamic_keys((8, 16, 31, 32, 40), 8))


def test_a_batch_the_form_does_not_depend_on_stays_symbolic() -> None:
    assert any(_dynamic_keys((2, 3, 4), 33))


def test_eager_and_compiled_ask_one_owner() -> None:
    sources = Path(lucid.__file__).parent / "_C"
    if not (sources / "backend").is_dir():
        pytest.skip("no engine sources beside this installation")
    owner = sources / "backend" / "ComplexMatmulForm.h"
    for user in (
        sources / "backend" / "gpu" / "ComplexMatmul.h",
        sources / "compile" / "OpEmitters" / "_ComplexProduct.h",
    ):
        assert "complex_matmul_form_of(" in user.read_text()
    defines = [
        path
        for path in sources.rglob("*.h")
        if "constexpr std::int64_t kComplexMatmul" in path.read_text()
    ]
    assert defines == [owner]
