"""LCD-1050: the CPU kernels of the Dirichlet / Beta and Gamma KL answer as the plain forms do.

``lucid/distributions/_stirling_kl.py`` states each KL once in plain ops; an eager CPU call runs
the engine's kernel of the same form (``lucid/_C/backend/cpu/GammaKl.h``).  The plain form is the
oracle here: values and every slope, over magnitudes and ratios of the parameters, on both sides of
each branch.  Its own accuracy is ``test_gamma_family_large_parameters.py``'s job.
"""

import itertools
import math
from collections.abc import Callable, Sequence

import pytest

import lucid
import lucid.distributions as D
from lucid._C import engine as _C_engine
from lucid.distributions import _stirling_kl as KL

_DTYPES = (lucid.float32, lucid.float64)
_EPS = {lucid.float32: 2.0**-23, lucid.float64: 2.0**-52}
# float32 is computed in double: it agrees with the double reading to the last bits.  float64 runs
# other libm calls than the array ops (vForce), and a value that is the remainder of terms of size
# 100 keeps their ulps.
_ULPS = {lucid.float32: 16.0, lucid.float64: 512.0}

_TOTALS = (1e-30, 1e-8, 1e-2, 0.7, 5.0, 9.0, 11.0, 40.0, 3e3, 1e8, 1e20, 1e37)
_RATIOS = (1.0, 1.0000002, 1.01, 1.6, 4.0, 30.0, 1e3, 1e6)

Rows = list[list[float]]
Forward = Callable[..., lucid.Tensor]


def _shares(k: int) -> list[float]:
    weights = [1.0 / (i + 1) for i in range(k)]
    return [w / sum(weights) for w in weights]


def _dirichlet_rows(k: int) -> tuple[Rows, Rows]:
    """``(a, b)`` rows of ``k`` components: every total by every ratio, in three patterns."""
    a_rows: Rows = []
    b_rows: Rows = []
    for total, ratio in itertools.product(_TOTALS, _RATIOS):
        a = [total * s for s in _shares(k)]
        alternating = [x * ratio if i % 2 == 0 else x / ratio for i, x in enumerate(a)]
        for b in ([x * ratio for x in a], [x / ratio for x in a], alternating):
            a_rows.append(a)
            b_rows.append(b)
    return a_rows, b_rows


def _gamma_columns() -> Rows:
    rows: Rows = []
    for total, ratio in itertools.product(_TOTALS, _RATIOS):
        for a_q in (total * ratio, total / ratio, total):
            for b_p, b_q in ((1.0, 1.0), (2.0, 2.0 * ratio), (3.0, 3.0 / ratio)):
                rows.append([total, b_p, a_q, b_q])
    return [list(column) for column in zip(*rows)]


def _inside(columns: Sequence[Rows | list[float]], dtype: lucid.dtype) -> list[list[object]]:
    """The batch elements whose parameters are positive and finite in ``dtype``.

    One element outside keeps the whole call on the plain form (``_runs_kernel``), which would
    leave nothing to compare.
    """
    held = [lucid.tensor(c, dtype=dtype) for c in columns]
    ok = [(x > 0.0) & (x < math.inf) for x in held]
    flat = [o.reshape(o.shape[0], -1).to(dtype).amin(dim=1).tolist() for o in ok]
    keep = [all(v) for v in zip(*flat)]
    kept = [[row for row, k in zip(c, keep) if k] for c in columns]
    assert KL._runs_kernel(*(lucid.tensor(c, dtype=dtype) for c in kept))
    assert sum(keep) > len(keep) // 2
    return kept


def _value_and_slopes(
    forward: Forward, columns: Sequence[object], dtype: lucid.dtype
) -> tuple[list[float], list[list[float]]]:
    """Per batch element, the value and the slopes of ``sum`` to every operand."""
    xs = [lucid.tensor(c, dtype=dtype, requires_grad=True) for c in columns]
    out = forward(*xs)
    grads = lucid.autograd.grad(out.sum(), xs)
    flat = [g.reshape(out.numel(), -1).tolist() for g in grads]
    return out.tolist(), [sum((g[i] for g in flat), []) for i in range(out.numel())]


def _reference(
    forward: Forward, columns: Sequence[object], dtype: lucid.dtype
) -> tuple[list[float], list[list[float]]]:
    """The plain form on the operands as ``dtype`` holds them, read in float64.

    A float32 kernel computes in double, so the float32 plain ops are no oracle for its last bits:
    their own rounding is the larger one.  The answer is rounded back to ``dtype``.
    """
    held = [lucid.tensor(c, dtype=dtype).to(lucid.float64).tolist() for c in columns]
    values, slopes = _value_and_slopes(forward, held, lucid.float64)
    return (
        lucid.tensor(values, dtype=dtype).tolist(),
        lucid.tensor(slopes, dtype=dtype).tolist(),
    )


def _dirichlet(fn: Forward) -> Forward:
    """``fn`` of ``(K, *batch)`` components, over rows ``(batch, K)``."""
    return lambda a, b: fn(a.T, b.T)


def _assert_same(
    got: tuple[list[float], list[list[float]]],
    want: tuple[list[float], list[list[float]]],
    params: list[list[float]],
    dtype: lucid.dtype,
) -> None:
    """Equal to ``_ULPS``: of ``max(|value|, 1)``, and per slope of ``max(|slope|, 1/param)``."""
    bound = _ULPS[dtype] * _EPS[dtype]
    bad = []
    for row, (value, slopes) in enumerate(zip(*got)):
        ref_value, ref_slopes = want[0][row], want[1][row]
        finite = [abs(s) for s in ref_slopes if math.isfinite(s)]
        scale = max(finite, default=0.0)
        pairs = [(value, ref_value, 1.0)]
        pairs += [
            (s, r, max(scale, 1.0 / abs(p))) for s, r, p in zip(slopes, ref_slopes, params[row])
        ]
        for slot, (x, y, floor) in enumerate(pairs):
            same = x == y or (math.isnan(x) and math.isnan(y))
            if not same and not abs(x - y) <= bound * max(abs(y), floor):
                bad.append((params[row], slot, x, y))
    assert not bad, f"{len(bad)} differ, first {bad[:3]}"


def _held(columns: Rows, dtype: lucid.dtype) -> Rows:
    """The operands as ``dtype`` holds them."""
    return [lucid.tensor(c, dtype=dtype).tolist() for c in columns]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("k", [2, 3, 50])
def test_dirichlet_kernel_is_the_plain_form(k: int, dtype: lucid.dtype) -> None:
    a, b = _inside(_dirichlet_rows(k), dtype)
    got = _value_and_slopes(_dirichlet(KL._dirichlet_kl_components), [a, b], dtype)
    want = _reference(_dirichlet(KL._dirichlet_kl_plain), [a, b], dtype)
    held_a, held_b = (lucid.tensor(x, dtype=dtype).tolist() for x in (a, b))
    _assert_same(got, want, [p + q for p, q in zip(held_a, held_b)], dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_dirichlet_kernel_of_one_category_adds_no_noise(dtype: lucid.dtype) -> None:
    """One category is one law, so every number is truly 0: the kernel is no farther than plain."""
    a, b = _inside(_dirichlet_rows(1), dtype)
    got = _value_and_slopes(_dirichlet(KL._dirichlet_kl_components), [a, b], dtype)
    want = _reference(_dirichlet(KL._dirichlet_kl_plain), [a, b], dtype)
    bound = _ULPS[dtype] * _EPS[dtype]
    for row, (x,) in enumerate(_held(a, dtype)):
        assert abs(got[0][row]) <= max(abs(want[0][row]), bound)
        for s, r in zip(got[1][row], want[1][row]):
            assert abs(s) <= (1.0 + bound) * abs(r) + bound / x, (row, s, r)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_gamma_kernel_is_the_plain_form(dtype: lucid.dtype) -> None:
    columns = _inside(_gamma_columns(), dtype)
    got = _value_and_slopes(KL._gamma_kl_impl, columns, dtype)
    want = _reference(KL._gamma_kl_plain, columns, dtype)
    _assert_same(got, want, [list(r) for r in zip(*_held(columns, dtype))], dtype)


# (a_p, b_p, a_q, b_q) of subnormal float32 operands, where the plain ops give NaN.  KL by mpmath
# at 400 digits, from the float32 operands.
_SUBNORMAL_GAMMA = (
    ((1e-45, 1e-45, 1e-45, 0.5), 0.5),
    ((1e-45, 1e-45, 1e-38, 1e-45), 7136221.219),
    ((1e-38, 1.0, 1e-38, 2.0), 3.0685279950862631e-39),
)


@pytest.mark.parametrize(("params", "want"), _SUBNORMAL_GAMMA)
def test_gamma_kernel_keeps_subnormal_parameters(params: tuple[float, ...], want: float) -> None:
    got = KL._gamma_kl_impl(*(lucid.tensor(p, dtype=lucid.float32) for p in params)).item()
    assert got == pytest.approx(want, rel=1e-6, abs=1e-44)


_SPECIAL = (0.0, math.inf, math.nan, -1.0)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_an_invalid_parameter_answers_as_the_plain_form(dtype: lucid.dtype) -> None:
    """NaN positions included: such a call stays on the plain form."""
    for bad, slot in itertools.product(_SPECIAL, range(4)):
        params = [3.0, 2.0, 5.0, 1.5]
        params[slot] = bad
        columns = [[p, 4.0] for p in params]
        got = _value_and_slopes(KL._gamma_kl_impl, columns, dtype)
        want = _value_and_slopes(KL._gamma_kl_plain, columns, dtype)
        assert repr(got) == repr(want), (bad, slot)
        a = [[params[0], params[1]], [2.0, 4.0]]
        b = [[params[2], params[3]], [3.0, 1.0]]
        got = _value_and_slopes(_dirichlet(KL._dirichlet_kl_components), [a, b], dtype)
        want = _value_and_slopes(_dirichlet(KL._dirichlet_kl_plain), [a, b], dtype)
        assert repr(got) == repr(want), (bad, slot)


def _laws(dtype: lucid.dtype) -> dict[str, tuple[Forward, Forward, list[lucid.Tensor]]]:
    """``name -> (kernel, plain, operands)`` on moderate, unequal laws."""
    lucid.manual_seed(0)

    def draw(*shape: int) -> lucid.Tensor:
        return (0.3 + 30.0 * lucid.rand(*shape, dtype=dtype)).requires_grad_()

    return {
        "dirichlet": (
            KL._dirichlet_kl_components,
            KL._dirichlet_kl_plain,
            [draw(3, 4), draw(3, 4)],
        ),
        "gamma": (KL._gamma_kl_impl, KL._gamma_kl_plain, [draw(4) for _ in range(4)]),
    }


def _close(got: lucid.Tensor, want: lucid.Tensor, dtype: lucid.dtype) -> None:
    assert got.shape == want.shape
    scale = 1.0 + float(want.abs().max().item())
    assert float((got - want).abs().max().item()) <= 64 * _EPS[dtype] * scale


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("law", ["dirichlet", "gamma"])
def test_second_derivatives(law: str, dtype: lucid.dtype) -> None:
    kernel, plain, xs = _laws(dtype)[law]
    seconds = []
    for forward in (kernel, plain):
        first = lucid.autograd.grad(forward(*xs).sum(), xs, create_graph=True)
        total = first[0].sum()
        for g in first[1:]:
            total = total + (g * g).sum()
        seconds.append(lucid.autograd.grad(total, xs))
    for got, want in zip(*seconds):
        _close(got, want, dtype)


@pytest.mark.parametrize("law", ["dirichlet", "gamma"])
def test_func_grad_and_vmap(law: str) -> None:
    kernel, plain, xs = _laws(lucid.float64)[law]
    held = [x.detach() for x in xs]
    for argnum in range(len(held)):
        got = lucid.func.grad(lambda *p: kernel(*p).sum(), argnums=argnum)(*held)
        want = lucid.func.grad(lambda *p: plain(*p).sum(), argnums=argnum)(*held)
        _close(got, want, lucid.float64)
    batched = [lucid.stack([x, x + 1.0]) for x in held]
    mapped = lucid.func.vmap(kernel)(*batched)
    _close(mapped, lucid.stack([kernel(*(b[i] for b in batched)) for i in range(2)]), lucid.float64)


@pytest.mark.parametrize("law", ["dirichlet", "gamma"])
def test_compiled_is_eager(law: str) -> None:
    if not lucid.metal.is_available():
        pytest.skip("compiled functions run on Metal")
    kernel, _, xs = _laws(lucid.float32)[law]
    held = [x.detach().to("metal") for x in xs]
    compiled = lucid.compile(lambda *p: kernel(*p))(*held)
    _close(compiled.to("cpu"), kernel(*(x.to("cpu") for x in held)), lucid.float32)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_broadcast_and_non_contiguous_operands(dtype: lucid.dtype) -> None:
    _, _, (a, b) = _laws(dtype)["dirichlet"]
    a, b = a.detach(), b.detach()
    # Rows of a batch, and one law shared by all of them.
    p = D.Dirichlet(a, validate_args=False)
    q = D.Dirichlet(b[:1], validate_args=False)
    got = D.kl_divergence(p, q)
    _close(got, lucid.stack([KL._dirichlet_kl_plain(a[i], b[0]) for i in range(3)]), dtype)
    swapped = KL._dirichlet_kl_components(a.T, b.T)
    _close(swapped, KL._dirichlet_kl_plain(a.T.contiguous(), b.T.contiguous()), dtype)
    scale = D.Gamma(a, b[0, 0], validate_args=False)
    other = D.Gamma(b[0], a, validate_args=False)
    _close(
        D.kl_divergence(scale, other),
        KL._gamma_kl_plain(a, b[0, 0].expand(3, 4), b[0].expand(3, 4).contiguous(), a.contiguous()),
        dtype,
    )


def test_empty_batches_and_event_size_zero() -> None:
    empty = lucid.zeros(3, 0, dtype=lucid.float32) + 1.0
    assert KL._dirichlet_kl_components(empty, empty).shape == (0,)
    # An event size of 0 stays on the plain form, which refuses it.
    none = lucid.zeros(0, 2, dtype=lucid.float32)
    for forward in (KL._dirichlet_kl_components, KL._dirichlet_kl_plain):
        with pytest.raises(IndexError):
            forward(none, none)
    x = lucid.zeros(0, dtype=lucid.float32)
    assert KL._gamma_kl_impl(x, x, x, x).shape == (0,)


def test_an_eager_cpu_beta_kl_is_a_few_engine_calls() -> None:
    a = 1.0 + lucid.rand(64)
    b = 1.0 + lucid.rand(64)
    p = D.Beta(a, b, validate_args=False)
    q = D.Beta(b, a, validate_args=False)
    with lucid.profiler.profile() as prof:
        D.kl_divergence(p, q)
    assert len(list(prof.events())) <= 25


def _ones(*shape: int, dtype: lucid.dtype = lucid.float32, device: str = "cpu") -> lucid.Tensor:
    return lucid.ones(*shape, dtype=dtype, device=device)


def test_the_engine_ops_refuse_what_they_cannot_read() -> None:
    a = _ones(3, 2)._impl
    wrong = (
        _ones(3, 3),
        _ones(3, 2, dtype=lucid.float64),
    )
    for b in wrong:
        with pytest.raises(Exception):
            _C_engine.dirichlet_kl_value(a, b._impl)
    half = _ones(3, 2, dtype=lucid.float16)._impl
    with pytest.raises(Exception):
        _C_engine.dirichlet_kl_value(half, half)
    with pytest.raises(Exception):
        _C_engine.dirichlet_kl_backward(a, a, _ones(3)._impl)
    with pytest.raises(Exception):
        _C_engine.gamma_kl_value(a, a, a, _ones(2, 3)._impl)
    with pytest.raises(Exception):
        _C_engine.gamma_kl_backward(a, a, a, a, _ones(3)._impl)
    if lucid.metal.is_available():
        on_metal = _ones(3, 2, device="metal")._impl
        with pytest.raises(Exception):
            _C_engine.dirichlet_kl_value(on_metal, on_metal)
