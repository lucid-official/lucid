"""``scatter_reduce`` of a complex tensor on Metal: every reduction the reference accepts (LCD-1138).

The reference reduces a complex tensor by ``sum``, ``mean`` and ``prod`` and refuses ``amax`` and
``amin`` (a complex number has no order).  On Metal ``sum`` and ``mean`` already answered — MLX's
scatter-add has no complex64 form, so ``scatter_add`` runs on the real and the imaginary parts —
and ``prod`` raised ``[scatter] GPU scatter does not yet support complex64``.  MLX has no
scatter-multiply for complex, and a product cannot be split into parts, so ``prod`` is a kernel of
its own (``lucid/_C/backend/gpu/ComplexScatterProd.h``): one thread per fibre of the base, updates
applied in index order, ``held = held * update`` by the plain formula, like the CPU loop.

What is held here, on CPU and Metal against the reference:

* every layout the scatter takes (1-d, 2-d on either axis, 3-d with an index narrower than the
  base, a negative ``dim``, negative indices, an ``int32`` index, a strided ``src``, 0-d, empty);
* ``include_self`` both ways;
* the special values: every ordered pair of ``{inf, -inf, nan, 0, -0, 1, -2, 1e30}`` per lane
  through one multiply, and random triples through two updates to the same position (the order);
* determinism, and Metal against the CPU stream on a heavily colliding index;
* policy B (Metal drops an out-of-range update, and an infinite held lane survives it) and the
  strict mode that restores the CPU's ``IndexError``.

The gradient is held in ``autograd/test_complex_scatter_prod_gradient.py``.
"""

from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import pytest

import lucid
from lucid.test._fixtures.devices import metal_available

_INF, _NAN = float("inf"), float("nan")
_TOL = {"rtol": 3e-4, "atol": 2e-5}

_METAL = pytest.mark.skipif(not metal_available(), reason="needs Metal")


def _complex(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _numpy(t: object) -> np.ndarray:
    if isinstance(t, lucid.Tensor):
        return np.asarray(t.detach().to("cpu").numpy())
    return np.asarray(t.detach().resolve_conj().resolve_neg().numpy())  # type: ignore[attr-defined]


def _assert_same(got: np.ndarray, want: np.ndarray) -> None:
    """Real and imaginary lanes apart: NaN equals NaN, an infinity equals the same infinity."""
    assert got.shape == want.shape
    np.testing.assert_allclose(got.real, want.real, **_TOL)
    np.testing.assert_allclose(got.imag, want.imag, **_TOL)


def _values(lib: ModuleType, arr: np.ndarray, device: str) -> object:
    if lib is lucid:
        return lucid.tensor(arr, dtype=lucid.complex64, device=device)
    return lib.tensor(arr, dtype=lib.complex64)  # type: ignore[attr-defined]


def _index(lib: ModuleType, idx: np.ndarray, device: str, dtype: str = "int64") -> object:
    if lib is lucid:
        return lucid.tensor(idx, dtype=getattr(lucid, dtype), device=device)
    return lib.tensor(idx, dtype=getattr(lib, dtype))  # type: ignore[attr-defined]


@dataclass(frozen=True)
class _Layout:
    """One scatter: ``base``, ``index`` and ``src`` (any strides) and the ``dim`` they use."""

    name: str
    base: tuple[int, ...]
    index: np.ndarray
    src: tuple[int, ...]
    dim: int
    index_dtype: str = "int64"
    transpose_src: bool = False


def _layouts() -> list[_Layout]:
    rng = np.random.default_rng(7)
    return [
        _Layout("1d-duplicates", (5,), np.array([0, 0, 3, 0, 3, 1, 3]), (7,), 0),
        _Layout("1d-one-position", (1,), np.zeros(40, dtype=np.int64), (40,), 0),
        _Layout("2d-dim0", (4, 3), rng.integers(0, 4, (6, 3)), (6, 3), 0),
        _Layout("2d-dim1", (3, 5), rng.integers(0, 5, (3, 7)), (3, 7), 1),
        _Layout("2d-negative-dim", (3, 4), rng.integers(0, 4, (3, 5)), (3, 5), -1),
        _Layout(
            "3d-index-narrower-than-base", (2, 4, 3), rng.integers(0, 4, (1, 6, 2)), (2, 6, 3), 1
        ),
        _Layout("3d-middle-axis", (3, 4, 5), rng.integers(0, 4, (3, 9, 5)), (3, 9, 5), 1),
        _Layout("int32-index", (4, 3), rng.integers(0, 4, (6, 3)), (6, 3), 0, index_dtype="int32"),
        _Layout("strided-src", (4, 3), rng.integers(0, 4, (6, 3)), (3, 6), 0, transpose_src=True),
        _Layout("empty-index", (4, 3), np.zeros((0, 3), dtype=np.int64), (0, 3), 0),
        _Layout("empty-base", (0, 3), np.zeros((0, 3), dtype=np.int64), (0, 3), 0),
    ]


_LAYOUTS = _layouts()


def _operands(lib: ModuleType, layout: _Layout, device: str) -> tuple[object, object, object]:
    rng = np.random.default_rng(11)
    base = _values(lib, _complex(rng, *layout.base), device)
    src_arr = _complex(rng, *layout.src)
    src = _values(lib, src_arr, device)
    if layout.transpose_src:
        src = src.transpose(0, 1)  # type: ignore[attr-defined]
    return base, _index(lib, layout.index, device, layout.index_dtype), src


@pytest.mark.parity
@pytest.mark.parametrize("include_self", [True, False])
@pytest.mark.parametrize("reduce", ["prod", "sum", "mean"])
@pytest.mark.parametrize("layout", _LAYOUTS, ids=lambda layout: layout.name)
def test_complex_scatter_reduce_matches_the_reference(
    ref: ModuleType, device: str, layout: _Layout, reduce: str, include_self: bool
) -> None:
    def run(lib: ModuleType) -> np.ndarray:
        base, index, src = _operands(lib, layout, device)
        return _numpy(
            lib.scatter_reduce(  # type: ignore[attr-defined]
                base, layout.dim, index, src, reduce, include_self=include_self
            )
        )

    _assert_same(run(lucid), run(ref))


@pytest.mark.parametrize("include_self", [True, False])
def test_negative_indices_count_from_the_end(device: str, include_self: bool) -> None:
    """The reference refuses a negative index; here ``-k`` names ``extent - k``, as ``gather`` does."""
    rng = np.random.default_rng(17)
    base_arr, src_arr = _complex(rng, 6), _complex(rng, 6)

    def run(position: list[int]) -> list[complex]:
        return lucid.scatter_reduce(
            lucid.tensor(base_arr, dtype=lucid.complex64, device=device),
            0,
            lucid.tensor(position, dtype=lucid.int64, device=device),
            lucid.tensor(src_arr, dtype=lucid.complex64, device=device),
            "prod",
            include_self=include_self,
        ).tolist()

    assert run([-1, -6, 0, -1, 5, -3]) == run([5, 0, 0, 5, 5, 3])


@pytest.mark.parity
@pytest.mark.parametrize("include_self", [True, False])
def test_zero_d_complex_scatter_prod_matches_the_reference(
    ref: ModuleType, device: str, include_self: bool
) -> None:
    def run(lib: ModuleType) -> np.ndarray:
        base = _values(lib, np.array(1.5 - 2j, dtype=np.complex64), device)
        src = _values(lib, np.array(-0.5 + 3j, dtype=np.complex64), device)
        index = _index(lib, np.array(0), device)
        return _numpy(
            lib.scatter_reduce(base, 0, index, src, "prod", include_self=include_self)  # type: ignore[attr-defined]
        )

    _assert_same(run(lucid), run(ref))


@pytest.mark.parametrize("include_self", [True, False])
def test_untouched_positions_keep_the_base_exactly(device: str, include_self: bool) -> None:
    """A position no index names is the base's value, bit for bit, even where it is not finite."""
    values = [complex(_INF, 1.0), complex(-0.0, _NAN), 2 + 3j, complex(1.0, -_INF)]
    base = lucid.tensor(values, dtype=lucid.complex64, device=device)
    index = lucid.tensor([2, 2], dtype=lucid.int64, device=device)
    src = lucid.tensor([1 + 1j, 2 - 1j], dtype=lucid.complex64, device=device)
    out = lucid.scatter_reduce(base, 0, index, src, "prod", include_self=include_self).tolist()
    for k in (0, 1, 3):
        assert repr(out[k].real) == repr(values[k].real)
        assert repr(out[k].imag) == repr(values[k].imag)


@pytest.mark.parametrize("reduce", ["amax", "amin"])
@pytest.mark.parametrize("include_self", [True, False])
def test_amax_and_amin_refuse_a_complex_tensor_on_every_device(
    device: str, reduce: str, include_self: bool
) -> None:
    """The reference refuses them too: a complex number has no order."""
    base = lucid.zeros(4, dtype=lucid.complex64, device=device)
    index = lucid.tensor([0, 1], dtype=lucid.int64, device=device)
    src = lucid.ones(2, dtype=lucid.complex64, device=device)
    with pytest.raises(NotImplementedError, match="no order on complex"):
        lucid.scatter_reduce(base, 0, index, src, reduce, include_self=include_self)


# ── the other complex scatters share the owner; they are held here too ───────


def _scatter_add(lib: ModuleType, b: object, i: object, s: object) -> object:
    return b.scatter_add(0, i, s)  # type: ignore[attr-defined]


def _scatter(lib: ModuleType, b: object, i: object, s: object) -> object:
    return b.scatter(0, i, s)  # type: ignore[attr-defined]


_OTHER_SCATTERS: dict[str, tuple[Callable[..., object], bool]] = {
    # name -> (op, whether the index may repeat: an overwrite with a repeat is order-dependent)
    "scatter_add": (_scatter_add, True),
    "scatter": (_scatter, False),
}


@pytest.mark.parity
@pytest.mark.parametrize("name", sorted(_OTHER_SCATTERS))
def test_other_complex_scatters_match_the_reference(
    ref: ModuleType, device: str, name: str
) -> None:
    op, repeats = _OTHER_SCATTERS[name]
    rng = np.random.default_rng(3)
    base_arr, src_arr = _complex(rng, 5, 3), _complex(rng, 5, 3)
    columns = [rng.permutation(5) for _ in range(3)]
    idx_arr = np.stack(columns, axis=1)
    if repeats:
        idx_arr = rng.integers(0, 5, (5, 3))

    def run(lib: ModuleType) -> np.ndarray:
        return _numpy(
            op(
                lib,
                _values(lib, base_arr, device),
                _index(lib, idx_arr, device),
                _values(lib, src_arr, device),
            )
        )

    _assert_same(run(lucid), run(ref))


@pytest.mark.parity
def test_index_add_and_index_copy_match_the_reference(ref: ModuleType, device: str) -> None:
    rng = np.random.default_rng(5)
    base_arr, src_arr = _complex(rng, 4, 3), _complex(rng, 3, 3)
    position = np.array([2, 0, 2])

    def run(lib: ModuleType) -> list[np.ndarray]:
        base, src = _values(lib, base_arr, device), _values(lib, src_arr, device)
        index = _index(lib, position, device)
        added = lib.index_add(base, 0, index, src)  # type: ignore[attr-defined]
        copied = lib.index_copy(base, 0, _index(lib, np.array([3, 1, 0]), device), src)  # type: ignore[attr-defined]
        return [_numpy(added), _numpy(copied)]

    for got, want in zip(run(lucid), run(ref), strict=True):
        _assert_same(got, want)


# ── special values ───────────────────────────────────────────────────────────

_LANE = [_INF, -_INF, _NAN, 0.0, -0.0, 1.0, -2.0, 1e30]
_VALUES = np.array([complex(re, im) for re in _LANE for im in _LANE], dtype=np.complex64)
_N = len(_VALUES)
_LEFT = np.repeat(_VALUES, _N)
_RIGHT = np.tile(_VALUES, _N)


@pytest.mark.parity
@pytest.mark.parametrize("include_self", [True, False])
def test_every_special_pair_through_one_update_matches_the_reference(
    ref: ModuleType, device: str, include_self: bool
) -> None:
    """``base * update`` at every ordered pair: an infinity times a zero is NaN in both lanes, and
    ``include_self=False`` starts from ``1 + 0j``, which turns an infinite lane NaN as in the reference.
    """
    position = np.arange(len(_LEFT))

    def run(lib: ModuleType) -> np.ndarray:
        return _numpy(
            lib.scatter_reduce(  # type: ignore[attr-defined]
                _values(lib, _LEFT, device),
                0,
                _index(lib, position, device),
                _values(lib, _RIGHT, device),
                "prod",
                include_self=include_self,
            )
        )

    _assert_same(run(lucid), run(ref))


@pytest.mark.parity
def test_special_triples_through_two_updates_keep_the_index_order(
    ref: ModuleType, device: str
) -> None:
    """``(base * first) * second``: the second update lands on what the first left, so a NaN or an
    infinity made by one multiply is what the next one multiplies."""
    rng = np.random.default_rng(13)
    count = 4000
    pick = [rng.integers(0, _N, count) for _ in range(3)]
    base_arr, first, second = (_VALUES[p] for p in pick)
    position = np.concatenate([np.arange(count), np.arange(count)])
    updates = np.concatenate([first, second])

    def run(lib: ModuleType) -> np.ndarray:
        return _numpy(
            lib.scatter_reduce(  # type: ignore[attr-defined]
                _values(lib, base_arr, device),
                0,
                _index(lib, position, device),
                _values(lib, updates, device),
                "prod",
            )
        )

    _assert_same(run(lucid), run(ref))


# ── determinism and the two streams ──────────────────────────────────────────


def _colliding() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(21)
    return _complex(rng, 7, 5), rng.integers(0, 7, (2000, 5)), _complex(rng, 2000, 5) * 0.2 + 1


def test_a_colliding_product_is_bit_identical_from_run_to_run(device: str) -> None:
    base, index, src = _colliding()

    def run() -> list[list[complex]]:
        out = lucid.scatter_reduce(
            lucid.tensor(base, dtype=lucid.complex64, device=device),
            0,
            lucid.tensor(index, dtype=lucid.int64, device=device),
            lucid.tensor(src, dtype=lucid.complex64, device=device),
            "prod",
        )
        return out.tolist()

    first = run()
    for _ in range(4):
        assert run() == first


@_METAL
def test_metal_agrees_with_the_cpu_stream_on_a_heavily_colliding_index() -> None:
    """Both walk the updates in index order, so they multiply in the same order: what is left is the
    rounding of a fused multiply-add, not the order of the threads."""
    base, index, src = _colliding()

    def run(device: str) -> np.ndarray:
        return _numpy(
            lucid.scatter_reduce(
                lucid.tensor(base, dtype=lucid.complex64, device=device),
                0,
                lucid.tensor(index, dtype=lucid.int64, device=device),
                lucid.tensor(src, dtype=lucid.complex64, device=device),
                "prod",
            )
        )

    got, want = run("metal"), run("cpu")
    np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-5)


# ── policy B and strict mode ─────────────────────────────────────────────────


def _out_of_range_run(device: str, bad: int) -> list[complex]:
    base = lucid.tensor([complex(_INF, 1.0), 2 + 0j, 3 + 0j], dtype=lucid.complex64, device=device)
    index = lucid.tensor([bad, 1], dtype=lucid.int64, device=device)
    src = lucid.tensor([9 + 9j, 2 + 0j], dtype=lucid.complex64, device=device)
    return lucid.scatter_reduce(base, 0, index, src, "prod").tolist()


@_METAL
@pytest.mark.parametrize("bad", [3, 2**40, -4])
def test_metal_drops_an_out_of_range_update_and_leaves_an_infinite_lane_alone(bad: int) -> None:
    """``3`` and ``-4`` would land on a real position after a modulo (0 and 2); the update must be
    skipped, not multiplied by one, which turns ``inf + 1j`` into ``inf + nan j``."""
    out = _out_of_range_run("metal", bad)
    assert out[0] == complex(_INF, 1.0)
    assert out[1:] == [4 + 0j, 3 + 0j]


@pytest.mark.parametrize("bad", [3, -4])
def test_the_cpu_refuses_an_out_of_range_update(bad: int) -> None:
    with pytest.raises(IndexError):
        _out_of_range_run("cpu", bad)


@_METAL
@pytest.mark.parametrize("bad", [3, 2**40, -4])
def test_strict_mode_refuses_in_the_cpus_words(monkeypatch: pytest.MonkeyPatch, bad: int) -> None:
    monkeypatch.setenv("LUCID_STRICT_INDEX", "1")
    messages = []
    for device in ("cpu", "metal"):
        with pytest.raises(IndexError) as info:
            _out_of_range_run(device, bad)
        messages.append(str(info.value))
    assert messages[0] == messages[1]
