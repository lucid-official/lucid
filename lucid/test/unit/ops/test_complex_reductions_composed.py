"""Complex operands of the variances, the log-sum-exps and the losses (LCD-667).

``var`` / ``std`` / ``var_mean`` / ``std_mean``, ``logsumexp``, ``logcumsumexp`` and the
losses that take a complex pair: ``l1_loss``, a weighted ``mse_loss``,
``poisson_nll_loss``, ``gaussian_nll_loss`` and ``triplet_margin_loss``.  Closed forms
first, then values and gradients against the reference.
"""

import warnings
from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.devices import device_dtype_params

_PLACEMENTS = device_dtype_params((lucid.complex64, lucid.complex128))
_INF = float("inf")


def _draw(seed: int, *shape: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.7 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


_X, _Y, _Z = _draw(1, 3, 4), _draw(2, 3, 4), _draw(3, 3, 4)
_W = np.abs(_draw(4, 3, 4))


def _part(dtype: lucid.dtype) -> lucid.dtype:
    return lucid.float32 if dtype == lucid.complex64 else lucid.float64


def _tensor(a: np.ndarray, dtype: lucid.dtype, device: str) -> lucid.Tensor:
    kind = dtype if np.iscomplexobj(a) else _part(dtype)
    return lucid.tensor(a.tolist(), dtype=kind, device=device).reshape(a.shape)


def _array(t: lucid.Tensor) -> np.ndarray:
    return np.asarray(t.detach().to("cpu").numpy())


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_variance_is_real_and_taken_of_the_moduli(device: str, dtype: lucid.dtype) -> None:
    x = _tensor(_X, dtype, device)
    spread = (np.abs(_X - _X.mean(1, keepdims=True)) ** 2).sum(1)
    for got, expected in (
        (lucid.var(x, 1), spread / 3),
        (lucid.std(x, 1, correction=0), np.sqrt(spread / 4)),
        (lucid.var_mean(x, 1)[0], spread / 3),
        (lucid.std_mean(x, 1)[0], np.sqrt(spread / 3)),
    ):
        assert got.dtype == _part(dtype)
        np.testing.assert_allclose(_array(got), expected, rtol=1e-5)
    mean = lucid.var_mean(x, 1)[1]
    assert mean.dtype == dtype
    np.testing.assert_allclose(_array(mean), _X.mean(1), rtol=1e-5)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_variance_of_too_few_elements(device: str, dtype: lucid.dtype) -> None:
    one = _tensor(_X[:1], dtype, device)
    with pytest.warns(UserWarning, match="degrees of freedom"):
        assert np.isnan(_array(lucid.var(one, 0))).all()
    empty = _tensor(_X[:0], dtype, device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isnan(_array(lucid.var(empty, 0))).all()


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_logsumexp_and_its_scan(device: str, dtype: lucid.dtype) -> None:
    x = _tensor(_X, dtype, device)
    np.testing.assert_allclose(_array(lucid.logsumexp(x, 1)), np.log(np.exp(_X).sum(1)), rtol=1e-5)
    np.testing.assert_allclose(
        np.exp(_array(lucid.logcumsumexp(x, 1))), np.exp(_X).cumsum(1), rtol=1e-5
    )
    big = _tensor(np.array([1000 + 1j, 999 + 2j]), dtype, device)
    expected = 1000 + np.log(np.exp(1j) + np.exp(-1 + 2j))
    np.testing.assert_allclose(_array(lucid.logsumexp(big, 0)), expected, rtol=1e-6)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_logsumexp_at_the_infinities(device: str, dtype: lucid.dtype) -> None:
    def of(*values: complex) -> complex:
        return complex(_array(lucid.logsumexp(_tensor(np.array(values), dtype, device), 0)))

    assert of(complex(_INF, 0), 1 + 0j).real == _INF
    assert of(complex(-_INF, 0), 1 + 1j) == pytest.approx(1 + 1j)
    assert of(complex(-_INF, 0), complex(-_INF, 0)).real == -_INF
    nothing = lucid.logsumexp(lucid.zeros(0, 3, dtype=dtype, device=device), 0)
    assert _array(nothing).real.tolist() == [-_INF] * 3


_Loss = Callable[..., Any]

#: name -> (``fn(lib, functional, *operands)``, operands, closed form)
_LOSSES: dict[str, tuple[_Loss, tuple[np.ndarray, ...], np.ndarray]] = {
    "l1": (lambda L, G, a, b: G.l1_loss(a, b), (_X, _Y), np.abs(_X - _Y).mean()),
    "l1_weighted": (
        lambda L, G, a, b, w: G.l1_loss(a, b, weight=w, reduction="sum"),
        (_X, _Y, _W),
        (np.abs(_X - _Y) * _W).sum(),
    ),
    "mse_weighted_mean": (
        lambda L, G, a, b, w: G.mse_loss(a, b, weight=w),
        (_X, _Y, _W),
        ((_X - _Y) ** 2 * _W).sum() / _W.sum(),
    ),
    "mse_complex_weight": (
        lambda L, G, a, b, w: G.mse_loss(a, b, weight=w),
        (_X, _Y, _Z),
        ((_X - _Y) ** 2 * _Z).sum() / _Z.sum(),
    ),
    "smooth_l1_beta_0": (
        lambda L, G, a, b: G.smooth_l1_loss(a, b, beta=0.0),
        (_X, _Y),
        np.abs(_X - _Y).mean(),
    ),
    "poisson": (
        lambda L, G, a, b: G.poisson_nll_loss(a, b),
        (_X, _Y),
        (np.exp(_X) - _Y * _X).mean(),
    ),
    "poisson_rate": (
        lambda L, G, a, b: G.poisson_nll_loss(a, b, log_input=False),
        (_X, _Y),
        (_X - _Y * np.log(_X + 1e-8)).mean(),
    ),
    "gaussian": (
        lambda L, G, a, b, v: G.gaussian_nll_loss(a, b, v, reduction="none"),
        (_X, _Y, _W),
        0.5 * (np.log(np.maximum(_W, 1e-6)) + (_X - _Y) ** 2 / np.maximum(_W, 1e-6)),
    ),
    "triplet": (
        lambda L, G, a, b, c: G.triplet_margin_loss(a, b, c, reduction="none"),
        (_X, _Y, _Z),
        np.maximum(
            np.linalg.norm(_X - _Y + 1e-6, axis=1) - np.linalg.norm(_X - _Z + 1e-6, axis=1) + 1, 0
        ),
    ),
}


@pytest.mark.parametrize("name", list(_LOSSES))
@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_loss_closed_form(name: str, device: str, dtype: lucid.dtype) -> None:
    fn, values, expected = _LOSSES[name]
    got = fn(lucid, F, *(_tensor(v, dtype, device) for v in values))
    assert got.is_complex() == np.iscomplexobj(expected)
    np.testing.assert_allclose(_array(got), expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(
    "call",
    [
        lambda x, w: F.mse_loss(x, x),
        lambda x, w: F.smooth_l1_loss(x, x),
        lambda x, w: F.poisson_nll_loss(x, x, full=True),
        lambda x, w: F.gaussian_nll_loss(x, x, 1.0),
    ],
    ids=["mse_unweighted", "smooth_l1", "poisson_full", "gaussian_number_var"],
)
def test_what_the_reference_refuses_is_refused(
    call: Callable[[lucid.Tensor, lucid.Tensor], Any],
) -> None:
    x = _tensor(_X, lucid.complex64, "cpu")
    with pytest.raises(NotImplementedError):
        call(x, x)


@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_compiled_reductions_answer_as_eager(device: str, dtype: lucid.dtype) -> None:
    def run(x: lucid.Tensor) -> lucid.Tensor:
        return lucid.var(x, 1) + lucid.logsumexp(x, 1).real + F.l1_loss(x, x * 2)

    x = _tensor(_X, dtype, device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the fallback to eager says so
        compiled = lucid.compile(run)
        compiled(x)
        got = compiled(x)
    np.testing.assert_allclose(_array(got), _array(run(x)), rtol=1e-5)


_REFERENCE_CASES: dict[str, tuple[_Loss, tuple[np.ndarray, ...]]] = {
    **{name: (fn, values) for name, (fn, values, _) in _LOSSES.items()},
    "var": (lambda L, G, a: L.var(a, 1), (_X,)),
    "std": (lambda L, G, a: L.std(a, 0, correction=0), (_X,)),
    "var_mean": (lambda L, G, a: L.var_mean(a, 0)[0] + L.var_mean(a, 0)[1], (_X,)),
    "std_mean": (lambda L, G, a: L.std_mean(a)[0] + L.std_mean(a)[1], (_X,)),
    "logsumexp": (lambda L, G, a: L.logsumexp(a, 1), (_X * 3,)),
    "logsumexp_both": (lambda L, G, a: L.logsumexp(a, (0, 1), True), (_X * 3,)),
    "logcumsumexp": (lambda L, G, a: L.logcumsumexp(a, 1), (_X * 3,)),
    "logcumsumexp_ties": (
        lambda L, G, a: L.logcumsumexp(a, 0),
        (np.array([1 + 5j, 1 + 1j, 1 + 3j]),),
    ),
}


@pytest.mark.parity
@pytest.mark.parametrize("name", list(_REFERENCE_CASES))
@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_matches_the_reference(ref: ModuleType, name: str, device: str, dtype: lucid.dtype) -> None:
    fn, values = _REFERENCE_CASES[name]
    theirs = [
        ref.tensor(
            v,
            dtype=getattr(ref, str(_tensor(v, dtype, "cpu").dtype).split(".")[-1]),
            requires_grad=True,
        )
        for v in values
    ]
    ours = [_tensor(v, dtype, device).requires_grad_(True) for v in values]
    expected = fn(ref, ref.nn.functional, *theirs)
    got = fn(lucid, F, *ours)
    tol = 2e-4 if dtype == lucid.complex64 else 1e-10
    assert str(got.dtype).split(".")[-1] == str(expected.dtype).split(".")[-1]
    np.testing.assert_allclose(
        _array(got), expected.detach().resolve_conj().numpy(), rtol=tol, atol=tol
    )
    (expected * expected.conj()).real.sum().backward()
    (got * got.conj()).real.sum().backward()
    for mine, his in zip(ours, theirs, strict=True):
        assert mine.grad is not None
        np.testing.assert_allclose(
            _array(mine.grad), his.grad.resolve_conj().numpy(), rtol=10 * tol, atol=10 * tol
        )


@pytest.mark.parity
@pytest.mark.parametrize("op", ["var", "lerp"])
@pytest.mark.parametrize("device,dtype", _PLACEMENTS)
def test_second_derivative_matches_the_reference(
    ref: ModuleType, op: str, device: str, dtype: lucid.dtype
) -> None:
    def second(lib: ModuleType, x: Any, end: Any) -> Any:
        y = lib.var(x) if op == "var" else lib.lerp(x, end, 0.3 + 0.2j)
        outer = (y * y.conj()).real.sum() if y.is_complex() else y * y
        (first,) = lib.autograd.grad(outer, x, create_graph=True)
        (out,) = lib.autograd.grad((first * first.conj()).real.sum(), x)
        return out

    name = str(dtype).split(".")[-1]
    theirs = second(
        ref,
        ref.tensor(_X, dtype=getattr(ref, name), requires_grad=True),
        ref.tensor(_Y, dtype=getattr(ref, name)),
    )
    ours = second(
        lucid, _tensor(_X, dtype, device).requires_grad_(True), _tensor(_Y, dtype, device)
    )
    np.testing.assert_allclose(_array(ours), theirs.resolve_conj().numpy(), rtol=1e-3, atol=1e-5)
