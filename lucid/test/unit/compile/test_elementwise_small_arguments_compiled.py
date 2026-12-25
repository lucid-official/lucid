"""Compiled elementwise lowerings keep small arguments, in relative error (LCD-1191).

MPSGraph's own ``tanh`` answered 0 for 1e-9 and was 40% off at 1e-7, within an
absolute tolerance of everything that compared compiled with eager.  Here each
elementwise function is compiled, value and gradient, and compared with eager
element by element over 1e-30 .. 90 of both signs, the zeros, the infinities and
NaN.

A new emitter under ``OpEmitters/elementwise`` fails ``test_every_emitter_is_listed``
until it has a case here or a reason not to.
"""

import ast
import math
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.autograd import checkpoint
from lucid.compile import make_step
from lucid.compile._core.fallback import CompileFallbackWarning
from lucid.distributions import _stirling_math as _stirling
from lucid.quantization import fake_quantize

_MAGNITUDES = (
    1e-30,
    1e-20,
    1e-12,
    1e-9,
    1e-7,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    0.1,
    0.4999,
    0.5,
    0.5001,
    1.0,
    5.0,
    9.0,
    20.0,
    90.0,
)
_POINTS = (
    *(sign * m for m in _MAGNITUDES for sign in (1.0, -1.0)),
    0.0,
    -0.0,
    math.inf,
    -math.inf,
    math.nan,
)


@dataclass(frozen=True)
class _Dtype:
    name: str
    rtol: float
    eps: float
    smallest_normal: float


_DTYPES = (
    _Dtype("float32", 1e-6, 2.0**-23, 2.0**-126),
    _Dtype("float16", 2e-3, 2.0**-10, 2.0**-14),
)

_Fn = Callable[[lucid.Tensor], lucid.Tensor]
_Fn2 = Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]


@dataclass(frozen=True)
class _Case:
    fn: _Fn
    # Absolute slack on the value, as a multiple of eps * |x|.
    value_slack: float = 0.0
    # Absolute slack on the gradient, as a multiple of eps: a derivative such
    # as 1 - y^2 carries the rounding of y.
    grad_slack: float = 4.0


# Keyed by emitter name, then by public functions that lower to several ops.
_CASES: dict[str, _Case] = {
    "neg": _Case(lucid.neg),
    "abs": _Case(lucid.abs),
    "exp": _Case(lucid.exp),
    "log": _Case(lucid.log),
    "log2": _Case(lucid.log2),
    "sqrt": _Case(lucid.sqrt),
    "rsqrt": _Case(lucid.rsqrt),
    "square": _Case(lucid.square),
    "reciprocal": _Case(lucid.reciprocal),
    "sin": _Case(lucid.sin),
    "cos": _Case(lucid.cos),
    "tan": _Case(lucid.tan),
    "sinh": _Case(lucid.sinh),
    "cosh": _Case(lucid.cosh),
    "tanh": _Case(lucid.tanh),
    "arcsin": _Case(lucid.arcsin),
    "arccos": _Case(lucid.arccos),
    "arctan": _Case(lucid.arctan),
    "erf": _Case(lucid.erf),
    "erfinv": _Case(lucid.erfinv),
    "sign": _Case(lucid.sign),
    "ceil": _Case(lucid.ceil),
    "floor": _Case(lucid.floor),
    "trunc": _Case(lucid.trunc),
    "round": _Case(lucid.round),
    "cube": _Case(lambda t: t**3),
    "cube_root": _Case(lambda t: t ** (1.0 / 3.0)),
    "pow_scalar": _Case(lambda t: t**2),
    "rpow_scalar": _Case(lambda t: 2.0**t),
    "clip": _Case(lambda t: lucid.clamp(t, -1.0, 1.0)),
    "relu": _Case(F.relu),
    "relu6": _Case(F.relu6),
    "leaky_relu": _Case(F.leaky_relu),
    "elu": _Case(F.elu),
    "selu": _Case(F.selu),
    "sigmoid": _Case(lucid.sigmoid),
    "silu": _Case(F.silu),
    "mish": _Case(F.mish),
    "softplus": _Case(F.softplus),
    "hard_sigmoid": _Case(F.hardsigmoid),
    "hard_swish": _Case(F.hardswish),
    # Where tanh has saturated, x (1 + tanh) / 2 is one rounding of tanh, and
    # its slope x^3 times one.
    "gelu": _Case(lambda t: F.gelu(t, approximate="tanh"), value_slack=1.0, grad_slack=32.0),
    "gelu_exact": _Case(F.gelu, value_slack=1.0),
    # Composed of the lowerings above (no emitter of their own).
    "expm1": _Case(lucid.expm1),
    "log1p": _Case(lucid.log1p),
    "logsigmoid": _Case(F.logsigmoid),
    "softsign": _Case(F.softsign),
    "celu": _Case(F.celu),
    # x - tanh(x) cancels, so one rounding of tanh(x) is all of a small answer.
    "tanhshrink": _Case(F.tanhshrink, value_slack=2.0),
    "asinh": _Case(lucid.asinh),
    "acosh": _Case(lucid.acosh),
    "atanh": _Case(lucid.atanh),
}

# Emitters with no case, each with why.
_TWO_OPERANDS = "two operands; no single small argument"
_PREDICATE = "answers bool; no magnitude to compare"
_NOT_A_NUMBER = "a change of dtype, not a function of the value"
_AXIS = "normalises along an axis; not elementwise"
_LEFT_OUT: dict[str, str] = {
    **dict.fromkeys(
        (
            "add",
            "sub",
            "mul",
            "div",
            "pow",
            "maximum",
            "minimum",
            "floordiv",
            "remainder",
            "fmod",
            "nextafter",
        ),
        _TWO_OPERANDS,
    ),
    **dict.fromkeys(
        (
            "isnan",
            "isinf",
            "isfinite",
            "invert",
            "equal",
            "not_equal",
            "greater",
            "greater_equal",
            "less",
            "less_equal",
        ),
        _PREDICATE,
    ),
    **dict.fromkeys(("astype", "bitcast"), _NOT_A_NUMBER),
    **dict.fromkeys(("softmax", "log_softmax"), _AXIS),
}


def test_every_emitter_is_listed() -> None:
    folder = Path(__file__).parents[3] / "_C" / "compile" / "OpEmitters" / "elementwise"
    if not folder.is_dir():
        pytest.skip("needs the C++ sources")
    source = "".join(path.read_text() for path in sorted(folder.glob("*.mm")))
    names = set(re.findall(r'op_name\(\) const override \{\s*return "(\w+)"', source))
    assert {"tanh", "sinh", "add"} <= names, "the pattern no longer finds emitters"
    unlisted = names - set(_CASES) - set(_LEFT_OUT)
    assert not unlisted, f"add a case, or a reason to leave it out: {sorted(unlisted)}"


def _agrees(got: float, want: float, rtol: float, atol: float, tiny: float) -> bool:
    if math.isnan(want):
        return math.isnan(got)
    if got == want:
        return want != 0.0 or atol > 0.0 or math.copysign(1.0, got) == math.copysign(1.0, want)
    if math.isnan(got) or math.isinf(got) or math.isinf(want):
        return False
    # A subnormal result is flushed or kept as the kernel happens to do.
    if abs(want) < tiny and abs(got) < tiny:
        return True
    return abs(got - want) <= max(rtol * abs(want), atol)


class _Holds(nn.Module):
    def __init__(self, x: lucid.Tensor, fn: _Fn) -> None:
        super().__init__()
        self.a = nn.Parameter(x)
        self._fn = fn

    def forward(self, _: lucid.Tensor) -> lucid.Tensor:
        return self._fn(self.a)


def _weighted_sum(out: lucid.Tensor, weight: lucid.Tensor) -> lucid.Tensor:
    return (out * weight).sum()


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
@pytest.mark.parametrize("name", list(_CASES))
def test_compiled_value_is_eagers_at_small_arguments(
    name: str, dtype: _Dtype, device_gpu_only: str
) -> None:
    case = _CASES[name]
    x = lucid.tensor(_POINTS, dtype=getattr(lucid, dtype.name), device=device_gpu_only)
    compiled = lucid.compile(case.fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        want = case.fn(x)
        compiled(x)
        got = compiled(x)
        # Where eager's own kernel is off, the double-precision answer decides.
        exact = case.fn(x.to("cpu").to(lucid.float64)).to(want.dtype)
    assert not compiled.cache_info()["eager_only"]

    off = []
    for at, g, w, e in zip(x.tolist(), got.tolist(), want.tolist(), exact.tolist(), strict=True):
        atol = case.value_slack * dtype.eps * abs(at) if math.isfinite(at) else 0.0
        if not any(_agrees(g, ref, dtype.rtol, atol, dtype.smallest_normal) for ref in (w, e)):
            off.append((at, g, w))
    assert not off, f"(x, compiled, eager): {off}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
@pytest.mark.parametrize("name", list(_CASES))
def test_compiled_gradient_is_eagers_at_small_arguments(
    name: str, dtype: _Dtype, device_gpu_only: str
) -> None:
    case = _CASES[name]
    x = lucid.tensor(_POINTS, dtype=getattr(lucid, dtype.name), device=device_gpu_only)
    ones = lucid.ones(len(_POINTS), dtype=x.dtype, device=device_gpu_only)

    eager = _Holds(x.clone(), case.fn)
    _weighted_sum(eager(ones), ones).backward()
    model = _Holds(x.clone(), case.fn)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        step = make_step(model, _weighted_sum)
        step(ones, ones).backward()
    assert not step.eager_only
    if eager.a.grad is None:  # a step function: eager records no gradient
        assert model.a.grad is None or not any(model.a.grad.tolist())
        return
    assert model.a.grad is not None

    # At small arguments the slopes held to this are near 1.
    atol = case.grad_slack * dtype.eps
    off = [
        (at, g, w)
        for at, g, w in zip(x.tolist(), model.a.grad.tolist(), eager.a.grad.tolist(), strict=True)
        if not _agrees(g, w, dtype.rtol, atol, dtype.smallest_normal)
    ]
    assert not off, f"(x, compiled, eager): {off}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
def test_compiled_tanh_stays_within_one_and_keeps_the_sign_of_zero(
    dtype: _Dtype, device_gpu_only: str
) -> None:
    # MPSGraph's tanh answers 1 + 2^-23 for some arguments between 8 and 10.
    near = lucid.arange(-2000, 2001, device=device_gpu_only).to(lucid.float32) * 0.005
    x = lucid.cat([near, lucid.tensor([0.0, -0.0], device=device_gpu_only)], dim=0).to(
        getattr(lucid, dtype.name)
    )
    compiled = lucid.compile(lucid.tanh)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error", CompileFallbackWarning)
        compiled(x)
        got = compiled(x).tolist()
    assert max(abs(v) for v in got) <= 1.0
    assert [math.copysign(1.0, v) for v in got[-2:]] == [1.0, -1.0]


# ── the ends of a domain (LCD-1197) ─────────────────────────────────────────────

_NEXT = 2.0**-10  # one step a float16 still tells from 1
_EDGES = (
    math.nan,
    math.inf,
    -math.inf,
    0.0,
    -0.0,
    *(sign * m for m in (1.0, 1.0 + _NEXT, 1.0 - _NEXT, 2.0) for sign in (1.0, -1.0)),
)


def _total(out: lucid.Tensor, _: lucid.Tensor) -> lucid.Tensor:
    return out.abs().sum()


@dataclass(frozen=True)
class _Edge:
    fn: _Fn
    # None is ``_EDGES`` in the dtype under test; complex and matrix operands
    # give their own, in single precision only.
    points: tuple[complex, ...] | tuple[tuple[float, ...], ...] | None = None
    # A complex operand makes the step run eagerly.
    compiles: bool = True


_CPOINTS = (
    complex(math.nan, 0.0),
    complex(math.inf, 0.0),
    complex(-math.inf, 0.0),
    1.0 + 0j,
    -1.0 + 0j,
    0j,
    1j,
    -1j,
    2.0 + 1j,
)
# Finite: a NaN or an infinity fed to a factorisation is a different question,
# and not one an abort in a test process should answer.
_SPD = ((4.0, 1.0, 1.0), (1.0, 3.0, -1.0), (1.0, -1.0, 2.0))


def _written_in_place(t: lucid.Tensor) -> lucid.Tensor:
    y = t * 1.0
    y[0] = y[1] * 2.0
    return y


def _complex_edge(fn: _Fn) -> _Edge:
    return _Edge(fn, points=_CPOINTS, compiles=False)


def _matrix_edge(fn: _Fn) -> _Edge:
    return _Edge(fn, points=_SPD)


_EDGE_CASES: dict[str, _Edge] = {
    "asinh": _Edge(lucid.asinh),
    "acosh": _Edge(lucid.acosh),
    "atanh": _Edge(lucid.atanh),
    "arcsin": _Edge(lucid.arcsin),
    "arccos": _Edge(lucid.arccos),
    "log": _Edge(lucid.log),
    "log1p": _Edge(lucid.log1p),
    "log2": _Edge(lucid.log2),
    "log10": _Edge(lucid.log10),
    "sqrt": _Edge(lucid.sqrt),
    "rsqrt": _Edge(lucid.rsqrt),
    "reciprocal": _Edge(lucid.reciprocal),
    "tan": _Edge(lucid.tan),
    "erfinv": _Edge(lucid.erfinv),
    "logit": _Edge(lucid.logit),
    "xlogy_x": _Edge(lambda t: lucid.xlogy(t, 2.0)),
    "xlogy_y": _Edge(lambda t: lucid.xlogy(2.0, t)),
    "xlogy_zero": _Edge(lambda t: lucid.xlogy(0.0, t)),
    "digamma": _Edge(lucid.digamma),
    "polygamma": _Edge(lambda t: lucid.special.polygamma(1, t)),
    "lgamma": _Edge(lucid.lgamma),
    "polygamma2": _Edge(lambda t: lucid.special.polygamma(2, t)),
    "i0": _Edge(lucid.i0),
    "entr": _Edge(lucid.special.entr),
    "erfc": _Edge(lucid.erfc),
    "erfcx": _Edge(lucid.special.erfcx),
    "ndtri": _Edge(lucid.special.ndtri),
    "bessel_y0": _Edge(lucid.special.bessel_y0),
    "bessel_y1": _Edge(lucid.special.bessel_y1),
    "modified_bessel_k0": _Edge(lucid.special.modified_bessel_k0),
    "modified_bessel_k1": _Edge(lucid.special.modified_bessel_k1),
    "scaled_modified_bessel_k0": _Edge(lucid.special.scaled_modified_bessel_k0),
    "scaled_modified_bessel_k1": _Edge(lucid.special.scaled_modified_bessel_k1),
    "bd0_x": _Edge(lambda t: _stirling._bd0(t, lucid.ones_like(t))),
    "bd0_m": _Edge(lambda t: _stirling._bd0(lucid.ones_like(t), t)),
    # ``x / m`` below the dtype's range: ``log`` of it is ``-inf`` under a dead lane's zero.
    "bd0_underflow": _Edge(
        lambda t: _stirling._bd0(t, t.detach() * 0.0 + 1e30), points=(1e-30, 1e-20, 2.0)
    ),
    "stirling_series": _Edge(_stirling._stirling_series),
    "slope_from_one": _Edge(lambda t: _stirling._slope_from_one(t, t * t, t >= 1.0)),
    "value_and_slopes": _Edge(
        lambda t: _stirling._value_and_slopes(2.0 * t, 2.0 * t, t > 0.0, t > 1.0)
    ),
    "kl_dirichlet": _Edge(
        lambda t: lucid.distributions.kl_divergence(
            lucid.distributions.Beta(t, t * 0.0 + 2.0),
            lucid.distributions.Beta(t * 0.0 + 3.0, t * 0.0 + 2.0),
        ),
        points=(0.5, 2.0, 25.0),
    ),
    "kl_gamma": _Edge(
        lambda t: lucid.distributions.kl_divergence(
            lucid.distributions.Gamma(t, t * 0.0 + 2.0),
            lucid.distributions.Gamma(t * 0.0 + 3.0, t * 0.0 + 1.0),
        ),
        points=(0.5, 2.0, 25.0),
    ),
    "trunc_quotient": _Edge(lambda t: lucid.div(t, 0.7, rounding_mode="trunc")),
    "round_decimals": _Edge(lambda t: lucid.round(t, decimals=2)),
    "lerp": _Edge(lambda t: lucid.lerp(t, t * 0.0 + 1.0, 0.5)),
    "snapshot": _Edge(_written_in_place),
    "overwritten": _Edge(lambda t: (t * 1.0).copy_(t * t)),
    "checkpoint": _Edge(lambda t: checkpoint(lucid.sqrt, t, use_reentrant=False)),
    "fake_quantize": _Edge(lambda t: fake_quantize(t, 0.01, 0, -128, 127)),
    "sgn": _complex_edge(lucid.sgn),
    "angle": _complex_edge(lucid.angle),
    "complex_power": _complex_edge(lambda t: t**0.5),
    "complex_exp2": _complex_edge(lucid.exp2),
    "complex_expm1": _complex_edge(lucid.expm1),
    "complex_log10": _complex_edge(lucid.log10),
    "complex_log1p": _complex_edge(lucid.log1p),
    "complex_sinc": _complex_edge(lucid.sinc),
    "matrix_power_zero": _matrix_edge(lambda a: lucid.linalg.matrix_power(a, 0) @ a),
    "cholesky": _matrix_edge(lucid.linalg.cholesky),
    "svd": _matrix_edge(lambda a: lucid.linalg.svd(a)[1]),
    "qr": _matrix_edge(lambda a: lucid.linalg.qr(a)[1]),
    "eigh": _matrix_edge(lambda a: lucid.linalg.eigh(a)[0]),
    "pinv": _matrix_edge(lucid.linalg.pinv),
    "slogdet": _matrix_edge(lambda a: lucid.linalg.slogdet(a)[1]),
}

# Every ``Function`` a compiled step replaces or traces, and the edge cases that
# reach it; a string is why there is none.
_FUNCTION_CASES: dict[str, tuple[str, ...] | str] = {
    "_Asinh": ("asinh",),
    "_Acosh": ("acosh",),
    "_Atanh": ("atanh",),
    "_Entr": ("entr",),
    "_Erfc": ("erfc",),
    "_Erfcx": ("erfcx",),
    "_Ndtri": ("ndtri",),
    "_I0": ("i0",),
    "_HalfLineEdge": (
        "bessel_y0",
        "bessel_y1",
        "modified_bessel_k0",
        "modified_bessel_k1",
        "scaled_modified_bessel_k0",
        "scaled_modified_bessel_k1",
    ),
    "_LogGamma": ("lgamma",),
    "_Polygamma": ("digamma", "polygamma", "polygamma2"),
    "_Bd0": ("bd0_x", "bd0_m", "bd0_underflow"),
    "_DirichletKl": ("kl_dirichlet",),
    "_GammaKl": ("kl_gamma",),
    "_StirlingSeries": ("stirling_series",),
    "_SlopeFromOne": ("slope_from_one",),
    "_ValueAndSlopes": ("value_and_slopes",),
    "_TruncQuotient": ("trunc_quotient",),
    "_RoundDecimals": ("round_decimals",),
    "_Lerp": ("lerp",),
    "_Overwritten": ("overwritten",),
    "_Snapshot": ("snapshot",),
    "_CheckpointFn": ("checkpoint",),
    "_FakeQuantizeAffine": ("fake_quantize",),
    "_Sgn": ("sgn",),
    "_Angle": ("angle",),
    "_ComplexScalarPower": ("complex_power",),
    "_ComplexExp2": ("complex_exp2",),
    "_ComplexExpm1": ("complex_expm1",),
    "_ComplexLog10": ("complex_log10",),
    "_ComplexLog1p": ("complex_log1p",),
    "_ComplexSinc": ("complex_sinc",),
    "_MatrixPowerZero": ("matrix_power_zero",),
    "_CholeskyAutograd": ("cholesky",),
    "_SVD": ("svd",),
    "_QR": ("qr",),
    "_Eigh": ("eigh",),
    "_Pinv": ("pinv",),
    "_SlogdetFromLU": ("slogdet",),
    "_StandardGamma": "a random draw; compile/_sampler_probes.py compares its law",
    "_StandardLogGamma": "a random draw; compile/_sampler_probes.py compares its law",
}

_COMPILE_MARKERS = frozenset({"_trace_form", "_traced_backward", "_exact_derivative"})


def _marked_functions() -> set[str]:
    """The ``Function`` classes of the library that carry a compile marker."""
    root = Path(__file__).resolve().parents[3]
    found: set[str] = set()
    for path in root.rglob("*.py"):
        if root / "test" in path.parents:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = {getattr(b, "id", getattr(b, "attr", None)) for b in node.bases}
            if not bases & {"Function", "_AutogradFunction"}:
                continue
            assigned = {
                t.id
                for stmt in node.body
                if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                for t in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
                if isinstance(t, ast.Name)
            }
            if assigned & _COMPILE_MARKERS:
                found.add(node.name)
    return found


def test_every_compile_marked_function_has_an_edge_case() -> None:
    marked = _marked_functions()
    assert marked == set(_FUNCTION_CASES), (
        f"add a case, or a reason: {sorted(marked - set(_FUNCTION_CASES))}; "
        f"gone: {sorted(set(_FUNCTION_CASES) - marked)}"
    )
    named = {c for cases in _FUNCTION_CASES.values() if not isinstance(cases, str) for c in cases}
    assert not named - set(_EDGE_CASES)


# Still different, each a strict xfail so that a fix shows.
_EDGE_OPEN: dict[tuple[str, str], str] = {
    ("erfinv", "float16"): "LCD-1197 found: compiled half-precision slope next to +-1 is 0.6% low"
}


def _edge_params() -> list[object]:
    out: list[object] = []
    for name, case in _EDGE_CASES.items():
        for dtype in _DTYPES if case.points is None else _DTYPES[:1]:
            why = _EDGE_OPEN.get((name, dtype.name))
            marks = [pytest.mark.xfail(strict=True, reason=why)] if why else []
            out.append(pytest.param(name, dtype, id=f"{name}-{dtype.name}", marks=marks))
    return out


def _compiled_and_eager_gradient(
    fn: _Fn, x: lucid.Tensor, loss: _Fn2 = _weighted_sum, *, compiles: bool = True
) -> tuple[list[object], list[object]]:
    ones = lucid.ones(x.shape, dtype=lucid.float32, device=x.device).to(x.dtype)
    eager = _Holds(x.clone(), fn)
    loss(eager(ones), ones).backward()
    model = _Holds(x.clone(), fn)
    with warnings.catch_warnings():
        if compiles:
            warnings.simplefilter("error", CompileFallbackWarning)
        else:
            warnings.simplefilter("ignore", CompileFallbackWarning)
        step = make_step(model, loss)
        step(ones, ones).backward()
    assert bool(step.eager_only) is not compiles
    assert eager.a.grad is not None and model.a.grad is not None
    return model.a.grad.flatten().tolist(), eager.a.grad.flatten().tolist()


def _agrees_either(got: object, want: object, rtol: float, atol: float, tiny: float) -> bool:
    if isinstance(got, complex) or isinstance(want, complex):
        g, w = complex(got), complex(want)  # type: ignore[arg-type]
        return _agrees(g.real, w.real, rtol, atol, tiny) and _agrees(
            g.imag, w.imag, rtol, atol, tiny
        )
    return _agrees(got, want, rtol, atol, tiny)  # type: ignore[arg-type]


@pytest.mark.parametrize(("name", "dtype"), _edge_params())
def test_compiled_is_eagers_at_the_ends_of_the_domain(
    name: str, dtype: _Dtype, device_gpu_only: str
) -> None:
    case = _EDGE_CASES[name]
    if case.points is None:
        x = lucid.tensor(_EDGES, dtype=getattr(lucid, dtype.name), device=device_gpu_only)
    else:
        x = lucid.tensor(case.points, device=device_gpu_only)
    compiled = lucid.compile(case.fn)
    with lucid.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("error" if case.compiles else "ignore", CompileFallbackWarning)
        want = case.fn(x).flatten().tolist()
        compiled(x)
        got = compiled(x).flatten().tolist()
    loss = _weighted_sum if case.points is None else _total
    got_grad, want_grad = _compiled_and_eager_gradient(case.fn, x, loss, compiles=case.compiles)

    # A factorisation's kernels differ in the last bits; a scalar op's do not.
    matrix = x.ndim == 2
    rtol = 1e-4 if matrix else dtype.rtol
    atol = 1e-5 if matrix else 4.0 * dtype.eps
    off = [
        (what, i, g, w)
        for what, gs, ws in (("value", got, want), ("slope", got_grad, want_grad))
        for i, (g, w) in enumerate(zip(gs, ws, strict=True))
        if not _agrees_either(g, w, rtol, atol, dtype.smallest_normal)
    ]
    assert not off, f"(which, index, compiled, eager): {off}"


# The reference's slopes where the closed form leaves the open domain.
_INF, _NAN = math.inf, math.nan
_ROOT_HALF, _ROOT_THIRD = math.sqrt(0.5), math.sqrt(1.0 / 3.0)
_ENDS = (_NAN, _INF, -_INF, 1.0, -1.0, 0.0, -0.0, 2.0, -2.0)
_SLOPES: dict[str, tuple[float, ...]] = {
    "asinh": (_NAN, 0.0, 0.0, _ROOT_HALF, _ROOT_HALF, 1.0, 1.0, 0.2**0.5, 0.2**0.5),
    "acosh": (_NAN, 0.0, 0.0, _INF, _INF, _NAN, _NAN, _ROOT_THIRD, _ROOT_THIRD),
    "atanh": (_NAN, -0.0, -0.0, _INF, _INF, 1.0, 1.0, -1.0 / 3.0, -1.0 / 3.0),
}


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
@pytest.mark.parametrize("name", list(_SLOPES))
def test_inverse_hyperbolic_slopes_at_the_ends_are_the_references(
    name: str, dtype: _Dtype, device_gpu_only: str
) -> None:
    x = lucid.tensor(_ENDS, dtype=getattr(lucid, dtype.name), device=device_gpu_only)
    got, eager = _compiled_and_eager_gradient(getattr(lucid, name), x)
    for label, slopes in (("compiled", got), ("eager", eager)):
        off = [
            (at, g, w)
            for at, g, w in zip(_ENDS, slopes, _SLOPES[name], strict=True)
            if not _agrees(g, w, dtype.rtol, dtype.eps, dtype.smallest_normal)
        ]
        assert not off, f"{label} (x, got, want): {off}"


@pytest.mark.parametrize("dtype", _DTYPES, ids=lambda d: d.name)
def test_acosh_derivatives_at_plus_and_minus_one(dtype: _Dtype, device: str) -> None:
    x = lucid.tensor([1.0, -1.0], dtype=getattr(lucid, dtype.name), device=device)
    x.requires_grad_(True)
    (first,) = lucid.autograd.grad(lucid.acosh(x).sum(), [x], create_graph=True)
    (second,) = lucid.autograd.grad(first.sum(), [x])
    assert first.tolist() == [math.inf, math.inf]
    assert second.tolist() == [-math.inf, math.inf]
