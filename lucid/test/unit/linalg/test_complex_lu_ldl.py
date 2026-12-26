"""``lu_factor`` / ``lu_solve`` and the symmetric ``ldl_factor`` take complex operands (LCD-1098).

The three engine ops listed ``F32`` / ``F64`` in their dtype gate and the CPU backend
listed them in its kernel dispatch, so a complex matrix raised ``NotImplementedError``
(``lu_factor.a: only F32/F64 supported``) although LAPACK has ``?getrf`` / ``?getrs`` /
``?sytrf`` in the complex precisions.  ``lu`` and the ``*_ex`` variants go through the same
ops.  ``lu_solve`` refused complex too, so a complex factor could not be solved from at all.

What is held here, on every device / width the stream can hold (Metal has ``complex64``
only; MLX has no ``complex128``):

* the factors against a closed form — ``P L U = A`` rebuilt in NumPy — and against the
  reference, pivots and ``info`` included;
* ``lu_factor`` then ``lu_solve`` for all four ``left`` / ``adjoint`` spellings, and
  ``ldl_factor`` then ``ldl_solve``, against ``np.linalg.solve`` and the reference;
* the gradients against the reference.  The convention is the conjugate one of
  ``autograd/ComplexGrad.h`` (``z.grad`` is ``dL/dx + i dL/dy``), so every transpose of the
  real formulas is a conjugate transpose, in the packed-factor backward as in
  ``lu_solve``'s own node;
* the boundaries: empty matrices, a transposed view, a batch with a broadcast right-hand
  side, a singular matrix reported through ``info``.

``hermitian=True`` on a complex matrix is the Hermitian ``A = L D Lᴴ`` (``?hetrf``, LCD-1131),
with ``ldl_solve`` sweeping ``Lᴴ`` and reading each 2x2 block of ``D`` as Hermitian.  A complex
``LD`` has no derivative (the reference defines none for any dtype), which its backward says.
"""

from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
import lucid.linalg as LA
from lucid.test._fixtures.devices import device_dtype_params

_COMPLEX = (lucid.complex64, lucid.complex128)
_PLACEMENTS = device_dtype_params(_COMPLEX)

#: Comparison tolerance by dtype.  The inputs are rounded to the dtype first, so what is
#: left is the kernels' own rounding; the matrices are well enough conditioned for it.
_TOL = {"complex64": {"rtol": 2e-3, "atol": 2e-4}, "complex128": {"rtol": 1e-10, "atol": 1e-11}}

#: Square, wide, tall and batched; the rectangular ones are ``getrf``'s ``m != n`` case.
_SHAPES = [(1, 1), (3, 3), (4, 4), (3, 5), (5, 3), (2, 3, 3), (2, 4, 3)]
_SHAPE_IDS = ["x".join(map(str, s)) for s in _SHAPES]


def _name(dtype: lucid.dtype) -> str:
    return str(dtype).removeprefix("lucid.")


def _rand(shape: tuple[int, ...], seed: int, name: str) -> np.ndarray:
    """A complex128 array whose entries are exactly representable in ``name``."""
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return arr.astype(name).astype(np.complex128)


def _well_conditioned(n: int, seed: int, name: str, batch: tuple[int, ...] = ()) -> np.ndarray:
    """A square system a ``complex64`` solve answers to ``_TOL``: random, shifted off zero."""
    return _rand((*batch, n, n), seed, name) + 2.0 * np.eye(n)


def _symmetric(
    n: int, seed: int, name: str, *, zero_diagonal: bool = False, batch: tuple[int, ...] = ()
) -> np.ndarray:
    """A complex *symmetric* (not Hermitian) matrix, ``A == A.T``."""
    a = _rand((*batch, n, n), seed, name)
    a = a + np.swapaxes(a, -1, -2)
    if zero_diagonal:  # no 1x1 pivot to take: Bunch-Kaufman opens 2x2 blocks
        a = a - np.eye(n) * np.diagonal(a, axis1=-2, axis2=-1)[..., None]
    return a


def _t(lib: ModuleType, arr: np.ndarray, name: str, device: str, *, grad: bool = False) -> Any:
    if lib is lucid:
        return lucid.tensor(arr, dtype=getattr(lucid, name), device=device, requires_grad=grad)
    return lib.tensor(arr, dtype=getattr(lib, name), requires_grad=grad)


def _numpy(t: Any) -> np.ndarray:
    """A tensor of either framework (or an array already) as a NumPy array."""
    if isinstance(t, np.ndarray):
        return t
    if isinstance(t, lucid.Tensor):
        return np.asarray(t.detach().to("cpu").numpy())
    return np.asarray(t.detach().resolve_conj().resolve_neg().numpy())


def _close(got: Any, want: np.ndarray, name: str, *, scale: float = 1.0) -> None:
    tol = _TOL[name]
    np.testing.assert_allclose(
        _numpy(got), want, rtol=tol["rtol"] * scale, atol=tol["atol"] * scale
    )


def _rebuild(lu: np.ndarray, piv: np.ndarray) -> np.ndarray:
    """``P L U`` of one packed factor and its 1-based pivots: the matrix that was factored."""
    m, n = lu.shape
    k = min(m, n)
    out = (np.tril(lu[:, :k], -1) + np.eye(m, k)) @ np.triu(lu[:k, :])
    for i in range(k - 1, -1, -1):  # pivots unwind last-applied-first
        j = int(piv[i]) - 1
        if i != j:
            out[[i, j]] = out[[j, i]]
    return out


def _rebuild_batch(lu: np.ndarray, piv: np.ndarray) -> np.ndarray:
    flat_lu = lu.reshape(-1, *lu.shape[-2:])
    flat_piv = piv.reshape(-1, piv.shape[-1])
    out = np.stack([_rebuild(a, p) for a, p in zip(flat_lu, flat_piv, strict=True)])
    return out.reshape(lu.shape)


def _op(a: np.ndarray, adjoint: bool) -> np.ndarray:
    return np.swapaxes(a, -1, -2).conj() if adjoint else a


def _loss(lib: ModuleType, out: Any, weight: np.ndarray, name: str, device: str) -> Any:
    """The real loss ``Re sum(conj(w) * out)``, whose gradient with respect to ``out`` is ``w``."""
    w = _t(lib, weight, name, device)
    return lib.real(lib.conj(w) * out).sum()


# ── lu_factor ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
def test_lu_factor_gives_back_the_matrix(shape: tuple[int, ...], device: str, dtype: lucid.dtype):
    """``P L U`` of the packed factor is ``A``; the pivot vector has one entry per step."""
    name = _name(dtype)
    a = _rand(shape, sum(shape), name)
    lu, piv = LA.lu_factor(_t(lucid, a, name, device))
    assert lu.dtype == dtype and lu.device.type == device
    assert tuple(lu.shape) == shape
    assert piv.dtype == lucid.int32
    assert tuple(piv.shape) == (*shape[:-2], min(shape[-2:]))
    _close(_t(lucid, _rebuild_batch(_numpy(lu), _numpy(piv)), name, "cpu"), a, name)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
def test_lu_factor_matches_the_reference(
    ref: ModuleType, shape: tuple[int, ...], device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _rand(shape, sum(shape) + 1, name)
    lu, piv, info = LA.lu_factor_ex(_t(lucid, a, name, device))
    want_lu, want_piv, want_info = ref.linalg.lu_factor_ex(_t(ref, a, name, device))
    _close(lu, _numpy(want_lu), name)
    assert piv.tolist() == want_piv.tolist()
    assert info.tolist() == want_info.tolist()


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_a_singular_matrix_is_reported_through_info(device: str, dtype: lucid.dtype) -> None:
    """``cgetrf`` completes on a rank-deficient matrix and says where the zero pivot is."""
    name = _name(dtype)
    a = np.array([[1, 2j], [2, 4j]])  # row 2 = 2 * row 1: U[2, 2] is exactly zero
    lu, piv, info = LA.lu_factor_ex(_t(lucid, a, name, device))
    assert int(info) == 2
    _close(_t(lucid, _rebuild(_numpy(lu), _numpy(piv)), name, "cpu"), a, name)
    with pytest.raises(LA.LinAlgError, match=r"U\[2,2\] is zero"):
        LA.lu_factor(_t(lucid, a, name, device))


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0), (2, 0, 0)])
def test_an_empty_complex_matrix_factors_to_empty_factors(
    shape: tuple[int, ...], device: str, dtype: lucid.dtype
) -> None:
    lu, piv, info = LA.lu_factor_ex(lucid.zeros(*shape, dtype=dtype, device=device))
    assert tuple(lu.shape) == shape and lu.dtype == dtype
    assert tuple(piv.shape) == (*shape[:-2], min(shape[-2:]))
    assert tuple(info.shape) == shape[:-2]


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_a_transposed_view_factors_as_its_values(device: str, dtype: lucid.dtype) -> None:
    """A view (a stride swap on the CPU, a copy on Metal) is read through its strides."""
    name = _name(dtype)
    a = _rand((4, 4), 11, name)
    lu, piv = LA.lu_factor(_t(lucid, a, name, device).mT)
    _close(_t(lucid, _rebuild(_numpy(lu), _numpy(piv)), name, "cpu"), a.T, name)


def test_the_two_devices_factor_alike(cross_device_pair: tuple[str, str]) -> None:
    """Metal runs the CPU backend's LAPACK on a copy, so the factors are the same bits."""
    cpu, metal = cross_device_pair
    a = _rand((2, 4, 4), 12, "complex64")
    lu_c, piv_c, info_c = LA.lu_factor_ex(_t(lucid, a, "complex64", cpu))
    lu_m, piv_m, info_m = LA.lu_factor_ex(_t(lucid, a, "complex64", metal))
    np.testing.assert_array_equal(_numpy(lu_c), _numpy(lu_m))
    assert piv_c.tolist() == piv_m.tolist() and info_c.tolist() == info_m.tolist()


# ── lu (the explicit P, L, U) ────────────────────────────────────────────────


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
def test_lu_matches_the_reference(
    ref: ModuleType, shape: tuple[int, ...], device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _rand(shape, sum(shape) + 2, name)
    got = LA.lu(_t(lucid, a, name, device))
    want = ref.linalg.lu(_t(ref, a, name, device))
    for g, w in zip(got, want, strict=True):
        assert g.dtype == dtype
        _close(g, _numpy(w), name)
    p, low, up = (_numpy(t) for t in got)
    np.testing.assert_allclose(p @ low @ up, a, rtol=_TOL[name]["rtol"], atol=_TOL[name]["atol"])


# ── lu_solve: the factor of lu_factor, solved from ───────────────────────────


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("adjoint", [False, True], ids=["A", "AH"])
@pytest.mark.parametrize("left", [True, False], ids=["left", "right"])
def test_lu_factor_then_lu_solve_solves_the_system(
    left: bool, adjoint: bool, device: str, dtype: lucid.dtype
) -> None:
    """``A X = B``, ``Aᴴ X = B``, ``X A = B`` and ``X Aᴴ = B``; the ``adjoint`` is the
    conjugate transpose, so a complex ``Aᴴ`` is not ``Aᵀ``."""
    name = _name(dtype)
    a = _well_conditioned(4, 21, name)
    b = _rand((4, 3) if left else (3, 4), 22, name)
    lu, piv = LA.lu_factor(_t(lucid, a, name, device))
    x = LA.lu_solve(lu, piv, _t(lucid, b, name, device), left=left, adjoint=adjoint)
    assert x.dtype == dtype and x.device.type == device
    op = _op(a, adjoint)
    want = np.linalg.solve(op, b) if left else np.linalg.solve(op.T, b.T).T
    _close(x, want, name, scale=10)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("adjoint", [False, True], ids=["A", "AH"])
@pytest.mark.parametrize("left", [True, False], ids=["left", "right"])
def test_lu_solve_matches_the_reference(
    ref: ModuleType, left: bool, adjoint: bool, device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _well_conditioned(4, 23, name)
    b = _rand((4, 3) if left else (3, 4), 24, name)
    lu, piv = LA.lu_factor(_t(lucid, a, name, device))
    got = LA.lu_solve(lu, piv, _t(lucid, b, name, device), left=left, adjoint=adjoint)
    rlu, rpiv = ref.linalg.lu_factor(_t(ref, a, name, device))
    want = ref.linalg.lu_solve(rlu, rpiv, _t(ref, b, name, device), left=left, adjoint=adjoint)
    _close(got, _numpy(want), name, scale=10)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_lu_solve_broadcasts_a_batch_against_one_right_hand_side(
    device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _well_conditioned(3, 25, name, batch=(2,))
    b = _rand((3, 2), 26, name)
    lu, piv = LA.lu_factor(_t(lucid, a, name, device))
    x = LA.lu_solve(lu, piv, _t(lucid, b, name, device))
    assert tuple(x.shape) == (2, 3, 2)
    _close(x, np.linalg.solve(a, np.broadcast_to(b, (2, 3, 2))), name, scale=10)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_lu_solve_of_an_empty_system_is_empty(device: str, dtype: lucid.dtype) -> None:
    lu, piv = LA.lu_factor(lucid.zeros(0, 0, dtype=dtype, device=device))
    x = LA.lu_solve(lu, piv, lucid.zeros(0, 3, dtype=dtype, device=device))
    assert tuple(x.shape) == (0, 3) and x.dtype == dtype


# ── the gradients ────────────────────────────────────────────────────────────


def _grads(lib: ModuleType, loss: Any, inputs: list[Any]) -> list[np.ndarray]:
    return [_numpy(g) for g in lib.autograd.grad(loss, inputs)]


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
def test_lu_factor_gradient_matches_the_reference(
    ref: ModuleType, shape: tuple[int, ...], device: str, dtype: lucid.dtype
) -> None:
    """Every transpose in the packed factor's backward is a conjugate transpose."""
    name = _name(dtype)
    a = _rand(shape, sum(shape) + 3, name)
    w = _rand(shape, sum(shape) + 4, name)
    x = _t(lucid, a, name, device, grad=True)
    rx = _t(ref, a, name, device, grad=True)
    got = _grads(lucid, _loss(lucid, LA.lu_factor(x)[0], w, name, device), [x])[0]
    want = _grads(ref, _loss(ref, ref.linalg.lu_factor(rx)[0], w, name, device), [rx])[0]
    assert x.grad is None  # autograd.grad leaves .grad alone
    _close(got, want, name, scale=10)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
def test_lu_gradient_matches_the_reference(
    ref: ModuleType, shape: tuple[int, ...], device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _rand(shape, sum(shape) + 5, name)
    x = _t(lucid, a, name, device, grad=True)
    rx = _t(ref, a, name, device, grad=True)
    _, low, up = LA.lu(x)
    _, rlow, rup = ref.linalg.lu(rx)
    wl = _rand(tuple(low.shape), sum(shape) + 6, name)
    wu = _rand(tuple(up.shape), sum(shape) + 7, name)
    got = _loss(lucid, low, wl, name, device) + _loss(lucid, up, wu, name, device)
    want = _loss(ref, rlow, wl, name, device) + _loss(ref, rup, wu, name, device)
    _close(_grads(lucid, got, [x])[0], _grads(ref, want, [rx])[0], name, scale=10)


def _factor_from_reference(
    ref: ModuleType, a: np.ndarray, name: str, device: str
) -> tuple[np.ndarray, np.ndarray]:
    """The reference's packed factor and pivots, as host arrays both frameworks are then fed."""
    lu, piv = ref.linalg.lu_factor(_t(ref, a, name, device))
    return _numpy(lu), _numpy(piv)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("adjoint", [False, True], ids=["A", "AH"])
@pytest.mark.parametrize("left", [True, False], ids=["left", "right"])
def test_lu_solve_gradient_matches_the_reference(
    ref: ModuleType, left: bool, adjoint: bool, device: str, dtype: lucid.dtype
) -> None:
    """``dB = A⁻ᴴ G`` and ``dLU = triu(R) + tril(L⁻ᴴ R Uᴴ, -1)``, ``R = -U⁻ᴴ G Xᴴ``: the
    engine node for ``left=True, adjoint=False``, its composition for the other spellings.
    Both frameworks solve from one factor, so only the backward is compared."""
    name = _name(dtype)
    lu_np, piv_np = _factor_from_reference(ref, _well_conditioned(4, 31, name), name, "cpu")
    b = _rand((4, 3) if left else (3, 4), 32, name)
    w = _rand(b.shape, 33, name)
    lu = _t(lucid, lu_np, name, device, grad=True)
    bb = _t(lucid, b, name, device, grad=True)
    piv = lucid.tensor(piv_np, dtype=lucid.int32, device=device)
    rlu = _t(ref, lu_np, name, device, grad=True)
    rb = _t(ref, b, name, device, grad=True)
    rpiv = ref.tensor(piv_np, dtype=ref.int32)
    x = LA.lu_solve(lu, piv, bb, left=left, adjoint=adjoint)
    rx = ref.linalg.lu_solve(rlu, rpiv, rb, left=left, adjoint=adjoint)
    got = _grads(lucid, _loss(lucid, x, w, name, device), [lu, bb])
    want = _grads(ref, _loss(ref, rx, w, name, device), [rlu, rb])
    for g, r in zip(got, want, strict=True):
        _close(g, r, name, scale=10)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_lu_solve_gradient_of_the_right_hand_side_is_the_adjoint_solve(
    device: str, dtype: lucid.dtype
) -> None:
    """``dB = A⁻ᴴ G`` in closed form: a complex ``A⁻ᵀ G`` would be wrong with no error."""
    name = _name(dtype)
    a = _well_conditioned(4, 34, name)
    b, w = _rand((4, 2), 35, name), _rand((4, 2), 36, name)
    lu, piv = LA.lu_factor(_t(lucid, a, name, device))
    bb = _t(lucid, b, name, device, grad=True)
    loss = _loss(lucid, LA.lu_solve(lu, piv, bb), w, name, device)
    (got,) = lucid.autograd.grad(loss, [bb])
    _close(got, np.linalg.solve(a.conj().T, w), name, scale=10)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_the_gradient_through_factor_and_solve_reaches_the_input(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    """``lu_factor`` -> ``lu_solve`` in one graph: ``A`` and ``B`` both receive the
    reference's gradient (the solve's node into the factor's)."""
    name = _name(dtype)
    a, b = _well_conditioned(4, 37, name), _rand((4, 2), 38, name)
    w = _rand((4, 2), 39, name)
    x, bb = _t(lucid, a, name, device, grad=True), _t(lucid, b, name, device, grad=True)
    rx, rb = _t(ref, a, name, device, grad=True), _t(ref, b, name, device, grad=True)
    lu, piv = LA.lu_factor(x)
    rlu, rpiv = ref.linalg.lu_factor(rx)
    got = _grads(lucid, _loss(lucid, LA.lu_solve(lu, piv, bb), w, name, device), [x, bb])
    want = _grads(ref, _loss(ref, ref.linalg.lu_solve(rlu, rpiv, rb), w, name, device), [rx, rb])
    for g, r in zip(got, want, strict=True):
        _close(g, r, name, scale=10)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_lu_solve_differentiates_twice_as_the_reference_does(
    ref: ModuleType, device: str, dtype: lucid.dtype
) -> None:
    """The node's graph-mode backward (``create_graph``) carries the same conjugations."""
    name = _name(dtype)
    lu_np, piv_np = _factor_from_reference(ref, _well_conditioned(3, 41, name), name, "cpu")
    b = _rand((3, 2), 42, name)
    w, v, u = (_rand(s, 43 + i, name) for i, s in enumerate([(3, 2), (3, 2), (3, 3)]))

    def second(lib: ModuleType, lu: Any, piv: Any, bb: Any) -> list[np.ndarray]:
        first = _loss(lib, lib.linalg.lu_solve(lu, piv, bb), w, name, device)
        d_lu, d_b = lib.autograd.grad(first, [lu, bb], create_graph=True)
        total = _loss(lib, d_b, v, name, device) + _loss(lib, d_lu, u, name, device)
        return _grads(lib, total, [lu, bb])

    lu = _t(lucid, lu_np, name, device, grad=True)
    bb = _t(lucid, b, name, device, grad=True)
    piv = lucid.tensor(piv_np, dtype=lucid.int32, device=device)
    rlu = _t(ref, lu_np, name, device, grad=True)
    rb = _t(ref, b, name, device, grad=True)
    rpiv = ref.tensor(piv_np, dtype=ref.int32)
    for g, r in zip(second(lucid, lu, piv, bb), second(ref, rlu, rpiv, rb), strict=True):
        _close(g, r, name, scale=100)


@pytest.mark.parity
@pytest.mark.parametrize("device", ["cpu"])
def test_the_real_adjoint_spellings_are_unchanged(ref: ModuleType, device: str) -> None:
    """``Aᴴ`` is ``Aᵀ`` for a real dtype, so the conjugate-transpose spelling of the
    adjoint and right-hand solves must leave the real answers where they were."""
    rng = np.random.default_rng(51)
    a = rng.standard_normal((4, 4)) + 3 * np.eye(4)
    b_left, b_right = rng.standard_normal((4, 2)), rng.standard_normal((2, 4))
    lu, piv = LA.lu_factor(lucid.tensor(a, dtype=lucid.float64, device=device))
    rlu, rpiv = ref.linalg.lu_factor(ref.tensor(a, dtype=ref.float64))
    for left, adjoint in [(True, True), (False, False), (False, True)]:
        b = b_left if left else b_right
        got = LA.lu_solve(lu, piv, lucid.tensor(b, dtype=lucid.float64), left=left, adjoint=adjoint)
        want = ref.linalg.lu_solve(
            rlu, rpiv, ref.tensor(b, dtype=ref.float64), left=left, adjoint=adjoint
        )
        np.testing.assert_allclose(_numpy(got), _numpy(want), rtol=1e-10)


# ── the symmetric ldl_factor ─────────────────────────────────────────────────

_LDL_CASES = [
    ("3", {"n": 3}),
    ("5", {"n": 5}),
    ("zero-diagonal-4", {"n": 4, "zero_diagonal": True}),
    ("zero-diagonal-6", {"n": 6, "zero_diagonal": True}),
]


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize(("case", "kw"), _LDL_CASES, ids=[c[0] for c in _LDL_CASES])
def test_ldl_factor_then_ldl_solve_solves_the_symmetric_system(
    case: str, kw: dict[str, Any], device: str, dtype: lucid.dtype
) -> None:
    """The factor is of the symmetric ``A = L D Lᵀ`` (no conjugation); a zero diagonal has
    no 1x1 pivot, so those cases solve through 2x2 blocks of ``D``."""
    name = _name(dtype)
    a = _symmetric(seed=61 + kw["n"], name=name, **kw)
    b = _rand((kw["n"], 3), 62, name)
    ld, piv = LA.ldl_factor(_t(lucid, a, name, device))
    assert ld.dtype == dtype and piv.dtype == lucid.int32
    if kw.get("zero_diagonal"):
        assert (_numpy(piv) < 0).any()
    x = LA.ldl_solve(ld, piv, _t(lucid, b, name, device))
    assert x.dtype == dtype
    _close(x, np.linalg.solve(a, b), name, scale=100)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize(("case", "kw"), _LDL_CASES, ids=[c[0] for c in _LDL_CASES])
def test_ldl_matches_the_reference(
    ref: ModuleType, case: str, kw: dict[str, Any], device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _symmetric(seed=63 + kw["n"], name=name, **kw)
    b = _rand((kw["n"], 2), 64, name)
    ld, piv, info = LA.ldl_factor_ex(_t(lucid, a, name, device))
    want_ld, want_piv, want_info = ref.linalg.ldl_factor_ex(_t(ref, a, name, device))
    # sytrf leaves the strict upper triangle as it found it; only the lower is the factor.
    _close(ld, np.tril(_numpy(want_ld)), name, scale=10)
    assert piv.tolist() == want_piv.tolist()
    assert info.tolist() == want_info.tolist()
    got = LA.ldl_solve(ld, piv, _t(lucid, b, name, device))
    rld, rpiv = ref.linalg.ldl_factor(_t(ref, a, name, device))
    want = ref.linalg.ldl_solve(rld, rpiv, _t(ref, b, name, device))
    _close(got, _numpy(want), name, scale=100)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_ldl_solves_a_batch_with_mixed_pivots(device: str, dtype: lucid.dtype) -> None:
    name = _name(dtype)
    a = np.stack([_symmetric(4, 65, name), _symmetric(4, 66, name, zero_diagonal=True)])
    b = _rand((4, 2), 67, name)
    ld, piv = LA.ldl_factor(_t(lucid, a, name, device))
    x = LA.ldl_solve(ld, piv, _t(lucid, b, name, device))
    _close(x, np.linalg.solve(a, np.broadcast_to(b, (2, 4, 2))), name, scale=100)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_ldl_solve_gradient_of_the_right_hand_side_is_the_adjoint_solve(
    device: str, dtype: lucid.dtype
) -> None:
    """``dB = A⁻ᴴ G``, with the factor read from ``A`` — through the CPU's complex
    ``gather`` / ``diagonal`` backward, and Metal's."""
    name = _name(dtype)
    a = _symmetric(4, 68, name, zero_diagonal=True)
    b, w = _rand((4, 2), 69, name), _rand((4, 2), 70, name)
    ld, piv = LA.ldl_factor(_t(lucid, a, name, device))
    bb = _t(lucid, b, name, device, grad=True)
    loss = _loss(lucid, LA.ldl_solve(ld, piv, bb), w, name, device)
    (got,) = lucid.autograd.grad(loss, [bb])
    _close(got, np.linalg.solve(a.conj().T, w), name, scale=100)


def _hermitian(
    n: int, seed: int, name: str, *, zero_diagonal: bool = False, batch: tuple[int, ...] = ()
) -> np.ndarray:
    """A complex *Hermitian* matrix, ``A == A.conj().T``, with a real diagonal."""
    a = _rand((*batch, n, n), seed, name)
    a = a + np.swapaxes(a, -1, -2).conj()
    if zero_diagonal:  # no 1x1 pivot to take: Bunch-Kaufman opens 2x2 blocks
        a = a - np.eye(n) * np.diagonal(a, axis1=-2, axis2=-1)[..., None]
    return a


def _rebuild_hermitian(ld: np.ndarray, piv: np.ndarray) -> np.ndarray:
    """``M D Mᴴ`` of one packed ``hetrf`` factor: ``M = P₁L₁ P₂L₂ ⋯``, step by step."""
    n = ld.shape[-1]
    m = np.eye(n, dtype=np.complex128)
    d = np.zeros((n, n), dtype=np.complex128)
    k = 0
    while k < n:
        size = 1 if piv[k] > 0 else 2
        row = k + size - 1
        other = abs(int(piv[k])) - 1
        p = np.eye(n)
        p[[row, other]] = p[[other, row]]
        step = np.eye(n, dtype=np.complex128)
        step[k + size :, k : k + size] = ld[k + size :, k : k + size]
        m = m @ p @ step
        d[k, k] = ld[k, k].real
        if size == 2:
            d[k + 1, k + 1] = ld[k + 1, k + 1].real
            d[k + 1, k] = ld[k + 1, k]
            d[k, k + 1] = np.conj(ld[k + 1, k])
        k += size
    return m @ d @ m.conj().T


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize(("case", "kw"), _LDL_CASES, ids=[c[0] for c in _LDL_CASES])
def test_hermitian_ldl_factor_gives_back_the_matrix_and_solves(
    case: str, kw: dict[str, Any], device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _hermitian(seed=81 + kw["n"], name=name, **kw)
    b = _rand((kw["n"], 3), 82, name)
    ld, piv = LA.ldl_factor(_t(lucid, a, name, device), hermitian=True)
    assert ld.dtype == dtype and piv.dtype == lucid.int32
    if kw.get("zero_diagonal"):
        assert (_numpy(piv) < 0).any()
    _close(_rebuild_hermitian(_numpy(ld), _numpy(piv)), a, name, scale=10)
    x = LA.ldl_solve(ld, piv, _t(lucid, b, name, device), hermitian=True)
    assert x.dtype == dtype
    _close(x, np.linalg.solve(a, b), name, scale=100)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_hermitian_ldl_reads_the_lower_triangle_and_a_real_diagonal(
    device: str, dtype: lucid.dtype
) -> None:
    """The upper triangle and the diagonal's imaginary parts are not part of a Hermitian matrix."""
    name = _name(dtype)
    a = _hermitian(4, 83, name)
    junk = a + np.triu(_rand((4, 4), 84, name), 1) + 1j * np.eye(4)
    b = _rand((4, 2), 85, name)
    ld, piv = LA.ldl_factor(_t(lucid, junk, name, device), hermitian=True)
    x = LA.ldl_solve(ld, piv, _t(lucid, b, name, device), hermitian=True)
    _close(x, np.linalg.solve(a, b), name, scale=100)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_hermitian_ldl_solves_a_batch_with_mixed_pivots(device: str, dtype: lucid.dtype) -> None:
    name = _name(dtype)
    a = np.stack([_hermitian(4, 86, name), _hermitian(4, 87, name, zero_diagonal=True)])
    b = _rand((4, 2), 88, name)
    ld, piv = LA.ldl_factor(_t(lucid, a, name, device), hermitian=True)
    x = LA.ldl_solve(ld, piv, _t(lucid, b, name, device), hermitian=True)
    _close(x, np.linalg.solve(a, np.broadcast_to(b, (2, 4, 2))), name, scale=100)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_hermitian_ldl_solve_gradient_of_the_right_hand_side_is_the_adjoint_solve(
    device: str, dtype: lucid.dtype
) -> None:
    """``A`` is Hermitian, so ``dB = A⁻ᴴ G = A⁻¹ G``."""
    name = _name(dtype)
    a = _hermitian(4, 89, name, zero_diagonal=True)
    b, w = _rand((4, 2), 90, name), _rand((4, 2), 91, name)
    ld, piv = LA.ldl_factor(_t(lucid, a, name, device), hermitian=True)
    bb = _t(lucid, b, name, device, grad=True)
    out = LA.ldl_solve(ld, piv, bb, hermitian=True)
    (got,) = lucid.autograd.grad(_loss(lucid, out, w, name, device), [bb])
    _close(got, np.linalg.solve(a, w), name, scale=100)


@pytest.mark.parity
@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize(("case", "kw"), _LDL_CASES, ids=[c[0] for c in _LDL_CASES])
def test_hermitian_ldl_matches_the_reference(
    ref: ModuleType, case: str, kw: dict[str, Any], device: str, dtype: lucid.dtype
) -> None:
    name = _name(dtype)
    a = _hermitian(seed=93 + kw["n"], name=name, **kw)
    b = _rand((kw["n"], 2), 94, name)
    ld, piv, info = LA.ldl_factor_ex(_t(lucid, a, name, device), hermitian=True)
    want_ld, want_piv, want_info = ref.linalg.ldl_factor_ex(
        _t(ref, a, name, device), hermitian=True
    )
    _close(ld, np.tril(_numpy(want_ld)), name, scale=10)
    assert piv.tolist() == want_piv.tolist()
    assert info.tolist() == want_info.tolist()
    got = LA.ldl_solve(ld, piv, _t(lucid, b, name, device), hermitian=True)
    rld, rpiv = ref.linalg.ldl_factor(_t(ref, a, name, device), hermitian=True)
    want = ref.linalg.ldl_solve(rld, rpiv, _t(ref, b, name, device), hermitian=True)
    _close(got, _numpy(want), name, scale=100)


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_a_singular_hermitian_matrix_is_reported_through_info(
    device: str, dtype: lucid.dtype
) -> None:
    zero = lucid.zeros(3, 3, dtype=dtype, device=device)
    _, _, info = LA.ldl_factor_ex(zero, hermitian=True)
    assert int(info) > 0
    with pytest.raises(LA.LinAlgError):
        LA.ldl_factor(zero, hermitian=True)


@pytest.mark.parametrize("hermitian", [False, True])
def test_a_real_matrix_is_factored_either_way(hermitian: bool, device: str) -> None:
    """Symmetric and Hermitian are one and the same for a real matrix."""
    a = lucid.tensor([[4.0, 1.0], [1.0, 3.0]], device=device)
    ld, piv = LA.ldl_factor(a, hermitian=hermitian)
    assert tuple(ld.shape) == (2, 2) and piv.tolist() == [1, 2]


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
@pytest.mark.parametrize("hermitian", [False, True])
def test_a_complex_ldl_factor_has_no_derivative_and_says_so(
    hermitian: bool, device: str, dtype: lucid.dtype
):
    """The reference defines none, for any dtype.  The factor stays attached to ``A`` — a
    detached one would train nothing without a word — and its backward refuses."""
    name = _name(dtype)
    a = _t(lucid, _symmetric(3, 72, name), name, device, grad=True)
    ld, _ = LA.ldl_factor(a, hermitian=hermitian)
    assert ld.requires_grad
    with pytest.raises(NotImplementedError, match="no derivative"):
        lucid.real(ld).sum().backward()


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_an_empty_complex_matrix_has_an_empty_ldl_factor(device: str, dtype: lucid.dtype) -> None:
    ld, piv, info = LA.ldl_factor_ex(lucid.zeros(0, 0, dtype=dtype, device=device))
    assert tuple(ld.shape) == (0, 0) and tuple(piv.shape) == (0,) and tuple(info.shape) == ()


# ── the CPU backward kernels the complex solve rides on ──────────────────────


@pytest.mark.parametrize(("device", "dtype"), _PLACEMENTS)
def test_gather_and_diagonal_have_a_complex_backward(device: str, dtype: lucid.dtype) -> None:
    """``ldl_solve`` reads rows with ``gather`` and ``D`` with ``diagonal``; on the CPU both
    backwards listed float32 / float64 only, so a complex ``ldl_solve`` could not train."""
    name = _name(dtype)
    x = _t(lucid, _rand((3, 3), 73, name), name, device, grad=True)
    index = lucid.tensor([[0, 0, 2], [2, 1, 1], [1, 1, 1]], dtype=lucid.int64, device=device)
    w = _rand((3, 3), 74, name)
    (g,) = lucid.autograd.grad(_loss(lucid, lucid.gather(x, 0, index), w, name, device), [x])
    want = np.zeros((3, 3), dtype=np.complex128)
    np.add.at(want, (_numpy(index), np.arange(3)[None, :]), w)  # dim 0: row index[i, j], column j
    _close(g, want, name)
    (d,) = lucid.autograd.grad(_loss(lucid, x.diagonal(dim1=-2, dim2=-1), w[0], name, device), [x])
    _close(d, np.diag(w[0]), name)
