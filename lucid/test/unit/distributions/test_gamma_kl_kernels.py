"""LCD-1050: the CPU kernels of the Dirichlet / Beta and Gamma KL answer as the plain forms do.

``lucid/distributions/_stirling_kl.py`` states each KL once in plain ops; an eager CPU call whose
parameters are within the kernel's range runs the engine's kernel of the same form
(``lucid/_C/backend/cpu/GammaKl.h``).  The plain form in float64 is the reference here: values and
every slope, over the whole of each range.  Its own accuracy is
``test_gamma_family_large_parameters.py``'s job.

Metal has the same kernels in float32 (``lucid/_C/backend/gpu/GammaKl.h``), which answer every
parameter.  Their bound is what the plain form reaches on Metal, both measured against the plain
form in float64 on the CPU.
"""

import itertools
import math
import random
from collections.abc import Callable, Sequence

import pytest

import lucid
import lucid.distributions as D
from lucid._C import engine as _C_engine
from lucid.distributions import _stirling_kl as KL

_DTYPES = (lucid.float32, lucid.float64)
_EPS = {lucid.float32: 2.0**-23, lucid.float64: 2.0**-52}

# Allowed |kernel - reference| of max(|reference|, floor); the floor is 1 for a value and ``1/p``
# for the slope in ``p``.  float32 is computed in double and rounds once: 8 eps32.  float64 has no
# wider reading to compare with, so a Dirichlet slope is also allowed ``_ULPS`` roundings of the two
# terms it is the difference of (:func:`_cancelled`): on a lopsided row they are 1e9 times the slope,
# and how each rounds depends on the processor's math library.
_TOL = {lucid.float32: 1e-6, lucid.float64: 1e-9}
_ULPS = 16.0

Rows = list[list[float]]
Forward = Callable[..., lucid.Tensor]


def _dirichlet(fn: Forward) -> Forward:
    """``fn`` of ``(K, *batch)`` components, over rows ``(batch, K)``."""
    return lambda a, b: fn(a.T, b.T)


# The kernels called directly, past the range gate.
_DIRICHLET = (_dirichlet(KL._DirichletKl.apply), _dirichlet(KL._dirichlet_kl_plain))
_GAMMA = (KL._GammaKl.apply, KL._gamma_kl_plain)


def _value_and_slopes(
    forward: Forward, columns: Sequence[object], dtype: lucid.dtype
) -> tuple[list[float], list[list[float]]]:
    """Per batch element, the value and the slopes of ``sum`` to every operand."""
    xs = [lucid.tensor(c, dtype=dtype, requires_grad=True) for c in columns]
    out = forward(*xs)
    grads = lucid.autograd.grad(out.sum(), xs)
    flat = [g.reshape(out.numel(), -1).tolist() for g in grads]
    return out.tolist(), [sum((g[i] for g in flat), []) for i in range(out.numel())]


def _draw(rng: random.Random, low: float, high: float, width: int, rows: int) -> Rows:
    """Log-uniform and independent in every component."""
    return [[10.0 ** rng.uniform(low, high) for _ in range(width)] for _ in range(rows)]


def _near(rng: random.Random, x: float, low: float, high: float) -> float:
    """``x`` moved by a relative 1e-7 to 0.5, kept inside the range."""
    moved = x * (1.0 + rng.choice((-1.0, 1.0)) * 10.0 ** rng.uniform(-7.0, -0.3))
    return min(max(moved, 10.0**low), 10.0**high)


def _cancelled(a: list[float], b: list[float]) -> list[float]:
    """Per component, the size of the terms in ``(a - b) psi'(a) - (A - B) psi'(A)``."""

    def trigamma(x: float) -> float:  # within a factor of 2
        return 1.0 / x + 1.0 / x**2

    whole = abs(sum(a) - sum(b)) * trigamma(sum(a))
    return [abs(x - y) * trigamma(x) + whole for x, y in zip(a, b)]


def _assert_matches(
    kernel: Forward, plain: Forward, columns: Sequence[object], dtype: lucid.dtype
) -> None:
    held = [lucid.tensor(c, dtype=dtype).to(lucid.float64).tolist() for c in columns]
    got = _value_and_slopes(kernel, held, dtype)
    want = _value_and_slopes(plain, held, lucid.float64)
    bad = []
    for row, (value, slopes) in enumerate(zip(*got)):
        params = [p for c in held for p in (c[row] if isinstance(c[row], list) else [c[row]])]
        floors = [1.0] + [1.0 / p for p in params]
        slack = [0.0] * len(floors)
        if dtype == lucid.float64 and isinstance(held[0][row], list):
            terms = _cancelled(held[0][row], held[1][row])
            slack[1 : 1 + len(terms)] = [_ULPS * _EPS[dtype] * term for term in terms]
        pairs = zip([value, *slopes], [want[0][row], *want[1][row]], floors, slack)
        for slot, (x, y, floor, extra) in enumerate(pairs):
            # Past the dtype's range only the infinity of the same sign will do.
            y = lucid.tensor(y, dtype=dtype).item()
            allowed = _TOL[dtype] * max(abs(y), floor) + extra
            if x != y and not abs(x - y) <= allowed:
                bad.append((params, slot, x, y))
    assert not bad, f"{len(bad)} differ, first {bad[:3]}"


def _ranges(bounds: tuple[float, float]) -> tuple[tuple[float, float], ...]:
    """The whole range, and the ordinary one where the branches meet."""
    return ((math.log10(bounds[0]), math.log10(bounds[1])), (-2.0, 3.0))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("k", [1, 2, 3, 10])
def test_kernel_matches_over_its_whole_range(k: int, dtype: lucid.dtype) -> None:
    """Dirichlet (``k = 2`` is the Beta).  Every third row is a pair of close laws."""
    rng = random.Random(100 + k)
    for low, high in _ranges(KL._DIRICHLET_KERNEL_RANGE):
        a = _draw(rng, low, high, k, 600)
        b = _draw(rng, low, high, k, 600)
        for i in range(0, 600, 3):
            b[i] = [_near(rng, x, low, high) for x in a[i]]
        _assert_matches(*_DIRICHLET, [a, b], dtype)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_gamma_kernel_matches_over_its_whole_range(dtype: lucid.dtype) -> None:
    rng = random.Random(4)
    for low, high in _ranges(KL._GAMMA_KERNEL_RANGE):
        rows = _draw(rng, low, high, 4, 1500)
        for i in range(0, 1500, 3):
            rows[i][2:] = [_near(rng, x, low, high) for x in rows[i][:2]]
        _assert_matches(*_GAMMA, [list(c) for c in zip(*rows)], dtype)


# Rows the first kernels got wrong: lopsided or extreme parameters, and float32 sums that overflow.
_HARD_DIRICHLET = (
    ([73.3356, 1.5377e-20], [5.6417e18, 2.4957e-5]),
    ([1e-30, 100.0], [1e-33, 1e30]),
    ([1.6833e-16, 1.773e-35], [2.3623e-5, 4.9956e-11]),
    ([9.99, 5.7], [9.99, 2e-308]),
    ([9.99, 51565.0, 7.2e14, 1.001], [1.26e-308, 1.001, 7.2e14, 1.0]),
    ([3e38, 3e38], [1.0, 2.0]),
    ([3.3e38, 1e-30, 3.3e38, 3.3e38], [93.7, 2.1e-42, 0.31, 5.87e14]),
)
_HARD_GAMMA = (
    (9.99, 0.41, 10.0, 1e-160),
    (9.99, 0.41, 10.0, 1e-290),
    (4.07, 1e-45, 4.64, 2.3e-308),
    (0.83, 5.04, 1.25e308, 2.0),
)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_rows_outside_the_range_answer_as_the_plain_form(dtype: lucid.dtype) -> None:
    def public(a: lucid.Tensor, b: lucid.Tensor) -> lucid.Tensor:
        return D.kl_divergence(
            D.Dirichlet(a, validate_args=False), D.Dirichlet(b, validate_args=False)
        )

    for a, b in _HARD_DIRICHLET:
        got = _value_and_slopes(public, [[a], [b]], dtype)
        want = _value_and_slopes(_dirichlet(KL._dirichlet_kl_plain), [[a], [b]], dtype)
        assert repr(got) == repr(want), (a, b)
    for row in _HARD_GAMMA:
        columns = [[p] for p in row]
        got = _value_and_slopes(KL._gamma_kl_impl, columns, dtype)
        want = _value_and_slopes(KL._gamma_kl_plain, columns, dtype)
        assert repr(got) == repr(want), row


# Lopsided rows inside the range, where the reverse pass must pair the terms that cancel.
_LOPSIDED = (
    ([1e-6, 100.0], [1e-9, 1e8]),
    ([10.0, 1e-8], [1e8, 1e-8]),
    ([73.0, 1e-3], [1e12, 1e-3]),
    ([2.0, 1e-6], [1e12, 1e-5]),
    ([9.99, 5.7], [9.99, 1e-12]),
)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(("a", "b"), _LOPSIDED)
def test_lopsided_rows_keep_their_slopes(
    a: list[float], b: list[float], dtype: lucid.dtype
) -> None:
    _assert_matches(*_DIRICHLET, [[a], [b]], dtype)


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
    wrong = (_ones(3, 3), _ones(3, 2, dtype=lucid.float64))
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
        halves = _ones(3, 2, dtype=lucid.float16, device="metal")._impl
        with pytest.raises(Exception):
            _C_engine.dirichlet_kl_value(halves, halves)
        many = _ones(65, 2, device="metal")._impl
        with pytest.raises(Exception):
            _C_engine.dirichlet_kl_value(many, many)
        with pytest.raises(Exception):
            _C_engine.dirichlet_kl_backward(many, many, _ones(2, device="metal")._impl)


# ── Metal ──────────────────────────────────────────────────────────────

_metal = pytest.mark.skipif(not lucid.metal.is_available(), reason="needs Metal")


def _on_metal(forward: Forward, columns: Sequence[object]) -> tuple[list[float], list[list[float]]]:
    xs = [lucid.tensor(c, dtype=lucid.float32, device="metal").requires_grad_() for c in columns]
    out = forward(*xs)
    grads = lucid.autograd.grad(out.sum(), xs)
    flat = [g.to("cpu").reshape(out.numel(), -1).tolist() for g in grads]
    return out.to("cpu").tolist(), [sum((g[i] for g in flat), []) for i in range(out.numel())]


def _row_errors(
    got: tuple[list[float], list[list[float]]],
    want: tuple[list[float], list[list[float]]],
    held: Sequence[list[object]],
) -> list[float]:
    """Per batch element, the worst error in float32 epsilons of value and slopes."""
    out = []
    for row in range(len(want[0])):
        params = [p for c in held for p in (c[row] if isinstance(c[row], list) else [c[row]])]
        floors = [1.0] + [1.0 / p for p in params]
        worst = 0.0
        for x, y, floor in zip([got[0][row], *got[1][row]], [want[0][row], *want[1][row]], floors):
            y = lucid.tensor(y, dtype=lucid.float32).item()
            if x == y or (math.isnan(x) and math.isnan(y)):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                worst = math.inf
                continue
            worst = max(worst, abs(x - y) / (_EPS[lucid.float32] * max(abs(y), floor)))
        out.append(worst)
    return out


def _assert_finite_where_plain_is(
    got: tuple[list[float], list[list[float]]],
    plain: tuple[list[float], list[list[float]]],
    want: tuple[list[float], list[list[float]]],
) -> None:
    """No allowance: the kernel is finite where plain and float64 (read in float32) both are."""
    bad = []
    for row in range(len(want[0])):
        triples = zip(
            [got[0][row], *got[1][row]],
            [plain[0][row], *plain[1][row]],
            [want[0][row], *want[1][row]],
        )
        for slot, (x, p, y) in enumerate(triples):
            y = lucid.tensor(y, dtype=lucid.float32).item()
            if math.isfinite(p) and math.isfinite(y) and not math.isfinite(x):
                bad.append((row, slot, x, p, y))
    assert not bad, f"{len(bad)} not finite, first {bad[:3]}"


def _assert_no_worse_than_plain(
    kernel: Forward, plain: Forward, columns: Sequence[object], whole: bool
) -> None:
    held = [lucid.tensor(c, dtype=lucid.float32).to(lucid.float64).tolist() for c in columns]
    want = _value_and_slopes(plain, held, lucid.float64)
    got, on_plain = _on_metal(kernel, held), _on_metal(plain, held)
    _assert_finite_where_plain_is(got, on_plain, want)
    ours = _row_errors(got, want, held)
    theirs = _row_errors(on_plain, want, held)
    # Row for row, up to the noise of two orders of the same rounding: at most 1 in 100 rows
    # (ill-conditioned ones) is more than four times the plain form's.
    worse = [i for i, (x, y) in enumerate(zip(ours, theirs)) if x > max(4.0 * y, 64.0)]
    assert len(worse) <= len(ours) // 100, (len(worse), [ours[i] for i in worse[:5]])
    if not whole:
        assert max(ours) <= 2.0 * max(theirs) + 64.0, (max(ours), max(theirs))


_METAL_RANGES = (((-2.0, 3.0), False), ((-6.0, 6.0), False), ((-37.0, 37.0), True))


@_metal
@pytest.mark.parametrize("k", [1, 2, 3, 10])
def test_metal_dirichlet_is_no_worse_than_plain(k: int) -> None:
    rng = random.Random(100 + k)
    for (low, high), whole in _METAL_RANGES:
        a = _draw(rng, low, high, k, 600)
        b = _draw(rng, low, high, k, 600)
        for i in range(0, 600, 3):
            b[i] = [_near(rng, x, low, high) for x in a[i]]
        _assert_no_worse_than_plain(*_DIRICHLET, [a, b], whole)


@_metal
def test_metal_gamma_is_no_worse_than_plain() -> None:
    rng = random.Random(4)
    for (low, high), whole in _METAL_RANGES:
        rows = _draw(rng, low, high, 4, 1500)
        for i in range(0, 1500, 3):
            rows[i][2:] = [_near(rng, x, low, high) for x in rows[i][:2]]
        _assert_no_worse_than_plain(*_GAMMA, [list(c) for c in zip(*rows)], whole)


@_metal
@pytest.mark.parametrize(("a", "b"), _LOPSIDED)
def test_metal_lopsided_rows(a: list[float], b: list[float]) -> None:
    _assert_no_worse_than_plain(*_DIRICHLET, [[a], [b]], True)


# (ap, bp, aq, bq) whose slope in bp fits float32 although ap / bp does not.
_OVERFLOWING_QUOTIENTS = (
    (
        1.134386949210377e35,
        5.6815835705492646e-05,
        9.270608232053789e-28,
        1.283552675876977e-22,
    ),
    (9.83810986755364e19, 9.631066143464065e-20, 3.000756490713718e-18, 3.095046188353178e-20),
)


@_metal
@pytest.mark.parametrize("row", _OVERFLOWING_QUOTIENTS)
def test_metal_slope_of_an_overflowing_quotient(row: tuple[float, ...]) -> None:
    _assert_no_worse_than_plain(*_GAMMA, [[p] for p in row], True)


# Slopes of one column whose terms, or their partial sums, leave float32 while the slope does not.
_OVERFLOWING_TERMS = (
    (
        [1.9810086133831953e-26, 0.006691534072160721, 768.3610229492188, 1.0364476204366424e-12]
        + [1.2932782738062087e-05, 4.9530891620308e37, 5.442398753885413e-10]
        + [1.4107207878604386e23, 1.3792194155749396e-22, 2750813569024.0],
        [0.008618242107331753, 1.894020912329708e-10, 3.0258969587592996e-21, 1.2643486071259136e17]
        + [3.6235771013503194e-25, 1.0547002957746688e28, 2.023915385556115e20]
        + [0.003140732180327177, 57481.12109375, 7.0275696089083795e-06],
    ),
    (
        [2.1643990848870969e-38, 1.3692078887127002e-38, 8.104812780014498e32],
        [1.623466824883748e-37, 6.645345197243208e-38, 1765.6209716796875],
    ),
)


@_metal
@pytest.mark.parametrize("a, b", _OVERFLOWING_TERMS)
def test_metal_slope_of_overflowing_terms(a: list[float], b: list[float]) -> None:
    columns = [[a], [b]]
    got = _on_metal(_DIRICHLET[0], columns)
    want = _value_and_slopes(_DIRICHLET[1], columns, lucid.float64)
    for k, r in zip([*got[0], *got[1][0]], [*want[0], *want[1][0]]):
        if abs(r) > 3.4e38:
            assert k == math.copysign(math.inf, r)
        else:
            assert math.isfinite(k), (k, r)
            # The slots at stake; the small ones of these columns are cancellation-limited.
            assert abs(r) < 1e25 or abs(k - r) <= 1e-4 * abs(r), (k, r)


_METAL_EDGES = (0.0, 1e-44, 1e-38, 0.5, 3.0, 20.0, 1e38, math.inf, math.nan, -1.0)


def _edge_rows() -> list[list[float]]:
    """One and two of the four parameters replaced by an edge value."""
    rows = []
    for count in (1, 2):
        for slots in itertools.combinations(range(4), count):
            for values in itertools.product(_METAL_EDGES, repeat=count):
                row = [3.0, 2.0, 5.0, 15.0]
                for slot, value in zip(slots, values):
                    row[slot] = value
                rows.append(row)
    return rows


def _assert_same_limits(kernel: Forward, plain: Forward, columns: Sequence[object]) -> None:
    got = _on_metal(kernel, columns)
    want = _on_metal(plain, columns)
    held = [lucid.tensor(c, dtype=lucid.float32).to(lucid.float64).tolist() for c in columns]
    exact = _value_and_slopes(plain, held, lucid.float64)
    for row, params in enumerate(_edge_rows()):
        invalid = any(not (math.isfinite(p) and p >= 0.0) for p in params)
        pairs = zip([got[0][row], *got[1][row]], [want[0][row], *want[1][row]])
        for slot, (x, y) in enumerate(pairs):
            # A slope of an invalid row may be nan in one form and an infinity in the other.
            if invalid and slot and not (math.isfinite(x) and math.isfinite(y)):
                continue
            same = x == y or (math.isnan(x) and math.isnan(y))
            if same or abs(x - y) <= 1e-5 * max(1.0, abs(y)):
                continue
            # Elsewhere only nearer to float64 than the plain form (whose reverse pass can
            # overflow where the slope itself fits).
            truth = lucid.tensor([exact[0][row], *exact[1][row]][slot], dtype=lucid.float32).item()
            nearer = math.isnan(y) or abs(x - truth) <= abs(y - truth)
            assert nearer and math.isfinite(truth), (params, slot, x, y, truth)


@_metal
def test_metal_edge_parameters_answer_as_the_plain_form() -> None:
    rows = _edge_rows()
    _assert_same_limits(*_GAMMA, [list(c) for c in zip(*rows)])
    _assert_same_limits(*_DIRICHLET, [[r[:2] for r in rows], [r[2:] for r in rows]])


@_metal
def test_metal_reaches_the_kernels_without_a_host_read(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object) -> None:
        raise AssertionError("the plain form ran")

    monkeypatch.setattr(KL, "_dirichlet_kl_plain", refuse)
    monkeypatch.setattr(KL, "_gamma_kl_plain", refuse)
    # A zero, a NaN and a negative row in the batch: nothing is inspected on the host.
    a = lucid.tensor([[2.0, 0.0, math.nan], [3.0, 1.0, -1.0]], device="metal").requires_grad_()
    b = lucid.ones(2, 3, device="metal").requires_grad_()
    syncs = _C_engine.host_sync_count()
    out = KL._dirichlet_kl_components(a, b) + KL._gamma_kl_impl(a, b, b, a).sum(dim=0)
    lucid.autograd.grad(out.sum(), [a, b])
    assert _C_engine.host_sync_count() == syncs


@_metal
def test_metal_many_components_and_single_elements() -> None:
    lucid.manual_seed(0)
    for shape in ((64, 3), (2, 1), (1, 1), (3,)):
        a = (0.3 + 30.0 * lucid.rand(*shape, device="metal")).requires_grad_()
        b = (0.3 + 30.0 * lucid.rand(*shape, device="metal")).requires_grad_()
        got = KL._dirichlet_kl_components(a, b)
        want = KL._dirichlet_kl_plain(a, b)
        _close(got.to("cpu"), want.to("cpu"), lucid.float32)
    x = lucid.tensor(2.0, device="metal")
    _close(
        KL._gamma_kl_impl(x, x, x + 1.0, x).to("cpu"),
        KL._gamma_kl_plain(x, x, x + 1.0, x).to("cpu"),
        lucid.float32,
    )
    # More components than one thread holds take the plain form.
    many = lucid.ones(65, 2, device="metal")
    assert KL._dirichlet_kl_components(many, many * 2.0).shape == (2,)
    empty = lucid.ones(3, 0, device="metal")
    assert KL._dirichlet_kl_components(empty, empty).shape == (0,)
    none = empty[0]
    assert KL._gamma_kl_impl(none, none, none, none).shape == (0,)


@_metal
@pytest.mark.parametrize("law", ["dirichlet", "gamma"])
def test_metal_strided_second_order_and_vmap(law: str) -> None:
    kernel, plain, xs = _laws(lucid.float32)[law]
    held = [x.detach().to("metal") for x in xs]
    strided = [lucid.stack([x, x + 1.0], dim=-1)[..., 0] for x in held]
    _close(kernel(*strided).to("cpu"), plain(*held).to("cpu"), lucid.float32)
    batched = [lucid.stack([x, x + 1.0]) for x in held]
    mapped = lucid.func.vmap(kernel)(*batched)
    _close(
        mapped.to("cpu"),
        lucid.stack([plain(*(b[i] for b in batched)) for i in range(2)]).to("cpu"),
        lucid.float32,
    )
    seconds = []
    for forward in (kernel, plain):
        leaves = [x.detach().requires_grad_() for x in held]
        first = lucid.autograd.grad(forward(*leaves).sum(), leaves, create_graph=True)
        total = first[0].sum()
        for g in first[1:]:
            total = total + (g * g).sum()
        seconds.append(lucid.autograd.grad(total, leaves))
    for got, want in zip(*seconds):
        _close(got.to("cpu"), want.to("cpu"), lucid.float32)
