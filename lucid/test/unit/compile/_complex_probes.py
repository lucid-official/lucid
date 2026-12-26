"""Complex operands through every compiled lowering, one child process per batch.

A lowering MPSGraph cannot verify aborts the process rather than raising, so
the cases of :mod:`.test_complex_operands_compiled` run here, in a child:

    python -m lucid.test.unit.compile._complex_probes JOB...

Each job prints ``START <job>`` before it runs and ``RES <json>`` after, so an
abort is charged to the job that was running.  A job is ``kind:name``:

* ``proof`` — a name ``ComplexOperands.h`` declares: it compiles, records
  that op and equals eager;
* ``refused`` — a function that aborted or answered differently compiled:
  it equals eager (run eagerly);
* ``special`` — a declared name against eager over every ordered pair of
  non-finite and special operands;
* ``fwd`` / ``grad`` — the float cases of :mod:`._op_matrix` fed complex64,
  forward and through :func:`~lucid.compile.make_step`;
* ``graph`` — a complex value inside a larger forward or training step.
"""

import json
import sys
from collections.abc import Callable

import numpy as np

import lucid
import lucid.nn as nn
import lucid.nn.functional as F

from lucid._C import engine as _C_engine
from lucid.test.unit.compile._helpers import COMPILE_DEVICE as DEV
from lucid.test.unit.compile._op_matrix import CASES, Case, _leaves

Fn = Callable[[lucid.Tensor, lucid.Tensor], object]

_INF = float("inf")
_NAN = float("nan")

#: Eight values per class of input; ``moderate`` fills the shorter rows.
_MODERATE = [1 + 2j, -3 + 0.5j, 0.5 - 0.25j, -1 - 1j, 2 + 0j, 3j, -2 + 0j, -1j]
_ZERO = [0j, complex(-0.0, 0.0), complex(0.0, -0.0), complex(-0.0, -0.0)]
_LARGE = [200 + 1j, -200 + 1j, 1 + 200j, 1 - 200j, 100 + 100j, -100 - 100j]
_LARGE += [1e20 + 1e20j, 3e38 + 3e38j]
_TINY = [1e-20 + 1e-20j, 1e-30 - 1e-30j, 1e-38 + 0j, 1e-38j]
_NONFINITE = [complex(_INF, 0), complex(0, _INF), complex(-_INF, 1), complex(1, -_INF)]
_NONFINITE += [complex(_NAN, 0), complex(1, _NAN), complex(_INF, _INF), complex(_NAN, _NAN)]
_CLASSES = [_MODERATE, _ZERO, _LARGE, _TINY, _NONFINITE]
#: What a product or a sum is held on: past the float32 limit the two backends
#: order an overflowing sum of terms differently.
_ACCUMULATED = [_MODERATE, _ZERO, _TINY]


def _vector(values: list[complex]) -> lucid.Tensor:
    full = (values + _MODERATE)[:8]
    return lucid.complex(
        lucid.tensor([v.real for v in full]), lucid.tensor([v.imag for v in full])
    ).to(DEV)


def _mat(t: lucid.Tensor) -> lucid.Tensor:
    return t.reshape(2, 4)


def _fill(x: lucid.Tensor, value: complex) -> lucid.Tensor:
    return lucid.full((8,), value, dtype=lucid.complex64, device=x.device)


#: ``exp`` has its own branches: the range where the magnitude alone overflows
#: and the product may not, a zero or subnormal imaginary part beside it, and
#: the infinite real part beside a non-finite imaginary one.
_EXP_EDGES = [
    [89 + 1j, 89 + 1.5707963j, 100 + 3.1415927j, 89 + 3e38j, 100 + 1e-20j],
    [89 + 0j, complex(200, -0.0), complex(200, 1e-45), complex(_INF, 1e-45)],
    [complex(_INF, _INF), complex(-_INF, _INF), complex(-_INF, _NAN)],
]

#: Declared name → (a function that records it on complex values, its inputs).
PROOFS: dict[str, tuple[Fn, list[list[complex]]]] = {
    **{
        name: (fn, _CLASSES)
        for name, fn in {
            "add": lambda x, y: x + y,
            "sub": lambda x, y: x - y,
            "mul": lambda x, y: x * y,
            "neg": lambda x, y: -x,
            "square": lambda x, y: lucid.square(x),
            "isnan": lambda x, y: lucid.isnan(x),
            "isinf": lambda x, y: lucid.isinf(x),
            "isfinite": lambda x, y: lucid.isfinite(x),
            "equal": lambda x, y: x == y,
            "not_equal": lambda x, y: x != y,
            "where": lambda x, y: lucid.where(lucid.real(x) > 0, x, y),
            "masked_fill": lambda x, y: x.masked_fill(lucid.real(x) > 0, 0.0),
            "astype": lambda x, y: x.to(lucid.float32),
            "complex": lambda x, y: lucid.complex(lucid.real(x), lucid.imag(y)),
            "real": lambda x, y: lucid.real(x) * 1,
            "imag": lambda x, y: lucid.imag(x) * 1,
            "conj": lambda x, y: lucid.conj(x) * 1,
            "view_as_real": lambda x, y: lucid.view_as_real(x) * 1,
            "view_as_complex": lambda x, y: lucid.view_as_complex(
                lucid.stack([lucid.real(x), lucid.imag(y)], dim=1)
            ),
            "zeros": lambda x, y: x + lucid.zeros(8, dtype=lucid.complex64, device=DEV),
            "ones": lambda x, y: x * lucid.ones(8, dtype=lucid.complex64, device=DEV),
            "full": lambda x, y: x + _fill(x, 1 + 2j),
            "reshape": lambda x, y: x.reshape(2, 4) * 1,
            "squeeze": lambda x, y: x.unsqueeze(0).squeeze(0) * 1,
            "unsqueeze": lambda x, y: x.unsqueeze(1) * 1,
            "permute": lambda x, y: _mat(x).permute(1, 0) * 1,
            "contiguous": lambda x, y: _mat(x).mT.contiguous(),
            "broadcast_to": lambda x, y: lucid.broadcast_to(x, (3, 8)) * 1,
            "flip": lambda x, y: x.flip([0]),
            "roll": lambda x, y: lucid.roll(x, 2),
            "tril": lambda x, y: lucid.tril(_mat(x)),
            "triu": lambda x, y: lucid.triu(_mat(x), 1),
            "diagonal": lambda x, y: lucid.diagonal(_mat(x)),
            "pad": lambda x, y: F.pad(_mat(x), (1, 2)),
            "repeat": lambda x, y: lucid.repeat_interleave(x, 2),
            "split": lambda x, y: lucid.split(x, 2),
            "split_at": lambda x, y: x[1:5] * 1,
            "unbind": lambda x, y: lucid.unbind(_mat(x), 0),
            "concatenate": lambda x, y: lucid.cat([x, y]),
            "stack": lambda x, y: lucid.stack([x, y]),
            "unfold_dim": lambda x, y: x.unfold(0, 3, 2) * 1,
            "meshgrid": lambda x, y: lucid.meshgrid(x, y, indexing="ij"),
        }.items()
    },
    "exp": (lambda x, y: lucid.exp(x), _CLASSES + _EXP_EDGES),
    **{
        name: (fn, _ACCUMULATED)
        for name, fn in {
            "sum": lambda x, y: x.sum(),
            "mean": lambda x, y: x.mean(),
            "prod": lambda x, y: x.prod(dim=0),
            "matmul": lambda x, y: _mat(x) @ y.reshape(4, 2),
            "dot": lambda x, y: lucid.linalg.dot(x, y),
            "inner": lambda x, y: lucid.linalg.inner(x, y),
            "outer": lambda x, y: lucid.linalg.outer(x, y),
            "trace": lambda x, y: lucid.trace(_mat(x)),
        }.items()
    },
}

#: Name → (a function that must run eagerly, the inputs that showed why).
REFUSED: dict[str, tuple[Fn, list[complex]]] = {
    # MPSGraph aborted the process.
    "cumsum": (lambda x, y: _mat(x).cumsum(-1), _MODERATE),
    "cumprod": (lambda x, y: _mat(x).cumprod(-1), _MODERATE),
    "sort": (lambda x, y: lucid.sort(x).values, _MODERATE),
    "argsort": (lambda x, y: lucid.argsort(x), _MODERATE),
    "topk": (lambda x, y: lucid.topk(x, 2)[0], _MODERATE),
    "tile": (lambda x, y: lucid.tile(x, (2,)), _MODERATE),
    "repeat": (lambda x, y: x.repeat(2), _MODERATE),
    "scatter": (
        lambda x, y: lucid.scatter(x, 0, lucid.tensor([0, 1], device=DEV), y[:2]),
        _MODERATE,
    ),
    # Compiled, and answered something else.
    "clamp": (lambda x, y: x.clamp(0, 1), _MODERATE),
    # A vector-shaped product takes another eager kernel (_ComplexProduct.h).
    "matmul": (
        lambda x, y: _mat(x) @ y[:4].reshape(4, 1),
        [complex(_INF, _INF), 1j],
    ),
    "outer": (
        lambda x, y: lucid.linalg.outer(x[:1], y),
        [complex(_INF, _INF), 1j],
    ),
    "arcsin": (lambda x, y: lucid.arcsin(x), _MODERATE),
    "arccos": (lambda x, y: lucid.arccos(x), _MODERATE),
    "arctan": (lambda x, y: lucid.arctan(x), _LARGE),
    "sin": (lambda x, y: lucid.sin(x), _MODERATE),
    "cos": (lambda x, y: lucid.cos(x), _MODERATE),
    "sinh": (lambda x, y: lucid.sinh(x), _MODERATE),
    "cosh": (lambda x, y: lucid.cosh(x), _MODERATE),
    "tan": (lambda x, y: lucid.tan(x), _LARGE),
    "tanh": (lambda x, y: lucid.tanh(x), _LARGE),
    "sigmoid": (lambda x, y: F.sigmoid(x), _LARGE),
    "log": (lambda x, y: lucid.log(x), _TINY),
    "log2": (lambda x, y: lucid.log2(x), _TINY),
    "sqrt": (lambda x, y: lucid.sqrt(x), _LARGE),
    "rsqrt": (lambda x, y: lucid.rsqrt(x), _TINY),
    "reciprocal": (lambda x, y: lucid.reciprocal(x), _TINY),
    "div": (lambda x, y: x / y, _TINY),
    "pow": (lambda x, y: x**y, _TINY),
    "rpow": (lambda x, y: 2.0**x, _LARGE),
    "nan_to_num": (lambda x, y: lucid.nan_to_num(x), _NONFINITE),
    "maximum": (lambda x, y: lucid.maximum(x, y), _NONFINITE),
    "minimum": (lambda x, y: lucid.minimum(x, y), _NONFINITE),
    "astype_bool": (lambda x, y: x.to(lucid.bool_), _TINY),
    "all": (lambda x, y: lucid.all(x), _TINY),
}


def _differs(got: object, want: object) -> str:
    g, w = _leaves(got), _leaves(want)
    if len(g) != len(w):
        return f"{len(g)} outputs, want {len(w)}"
    for a, b in zip(g, w, strict=True):
        an, bn = a.to("cpu").numpy(), b.to("cpu").numpy()
        if an.dtype != bn.dtype or an.shape != bn.shape:
            return f"{an.dtype}{an.shape}, want {bn.dtype}{bn.shape}"
        pairs = [(an.real, bn.real), (an.imag, bn.imag)] if an.dtype.kind == "c" else [(an, bn)]
        for p, q in pairs:
            if not np.allclose(p, q, rtol=1e-3, atol=1e-5, equal_nan=True):
                return f"got {an.ravel()[:4].tolist()}, want {bn.ravel()[:4].tolist()}"
    return ""


def _forward(fn: Fn, x: lucid.Tensor, y: lucid.Tensor) -> tuple[str, bool, set[str]]:
    from lucid.compile import _tracing

    want = fn(x, y)
    with lucid.no_grad(), _tracing() as tracer:
        fn(x, y)
    compiled = lucid.compile(lambda a, b: fn(a, b))
    compiled(x, y)
    bad = _differs(compiled(x, y), want)
    eager = bool(compiled.cache_info()["eager_only"])
    return bad, eager, {node.name for node in tracer.graph.ops}


def _proof(name: str) -> str:
    fn, classes = PROOFS[name]
    for values in classes:
        x, y = _vector(values), _vector(values[::-1])
        bad, eager, ops = _forward(fn, x, y)
        if bad:
            return f"{values[0]}...: {bad}"
        if eager or name not in ops:
            return f"not proven: eager={eager}, recorded {sorted(ops)}"
    return ""


#: Real and imaginary parts of the ``special`` operands.
_SPECIAL_LANES = (_INF, -_INF, _NAN, 0.0, 1.0)
_SPECIAL = [complex(r, i) for r in _SPECIAL_LANES for i in _SPECIAL_LANES]


def _special(name: str) -> str:
    """Each pair leads the two vectors; the other lanes are ``1``."""
    fn, _ = PROOFS[name]
    compiled = lucid.compile(lambda a, b: fn(a, b))
    for a in _SPECIAL:
        for b in _SPECIAL:
            x, y = _vector([a, b] + [1 + 0j] * 6), _vector([b, a] + [1 + 0j] * 6)
            if bad := _differs(compiled(x, y), fn(x, y)):
                return f"a={a} b={b}: {bad}"
    return "ran eagerly" if compiled.cache_info()["eager_only"] else ""


def _refused(name: str) -> str:
    fn, values = REFUSED[name]
    bad, eager, _ops = _forward(fn, _vector(values), _vector(values[::-1]))
    return bad or ("" if eager else "compiled, though its lowering is not declared")


def _complex_input(shape: tuple[int, ...], kind: str, seed: int) -> lucid.Tensor:
    lucid.manual_seed(seed)
    if kind == "unit":
        real = lucid.rand(*shape) * 1.8 - 0.9
    elif kind in ("pos", "nat"):
        real = lucid.rand(*shape) * 3 + 0.3
    else:
        real = lucid.randn(*shape)
    return lucid.complex(real, lucid.randn(*shape) * 0.7).to(DEV)


_CASE_BY_NAME = {c.name: c for c in CASES if "f32" in c.dtypes and not c.random}


def _matrix_forward(name: str) -> str:
    case = _CASE_BY_NAME[name]
    x1 = _complex_input(case.shape, case.kind, 1)
    x2 = _complex_input(case.shape, case.kind, 2)
    try:
        want = case.fn(x2)
    except Exception:  # noqa: BLE001 — eager decides which ops take complex
        return ""
    compiled = lucid.compile(case.fn)
    compiled(x1)
    return _differs(compiled(x2), want)


class _Weighted(nn.Module):
    """``loss(fn(x * w))`` with a complex weight and a real scalar out."""

    def __init__(self, case: Case) -> None:
        super().__init__()
        self.w = nn.Parameter(_complex_input(case.shape, "pos", 5))
        self._fn = case.fn
        self._probes: dict[tuple[int, ...], lucid.Tensor] = {}

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        total = None
        for t in _leaves(self._fn(x * self.w)):
            if t.is_complex():
                term = lucid.real(t * self._probes[tuple(t.shape)]).sum()
            elif t.is_floating_point():
                term = (t * 0.7).sum()
            else:
                continue
            total = term if total is None else total + term
        assert total is not None
        return total

    def prepare(self, x: lucid.Tensor) -> None:
        # Built outside the trace: a tensor made on the CPU inside it would
        # refuse the trace for being mixed-device.
        with lucid.no_grad():
            for t in _leaves(self._fn(x * self.w)):
                shape = tuple(t.shape)
                probe = _complex_input(shape or (1,), "normal", 11)
                self._probes[shape] = probe.reshape(shape) if not shape else probe


def _step_differs(
    model: nn.Module, x1: lucid.Tensor, x2: lucid.Tensor, *, compiled: bool = False
) -> str:
    """Eager gradients on ``x2`` against a step traced on ``x1``."""
    for p in model.parameters():
        p.grad = None
    model(x2).backward()
    want = [None if p.grad is None else p.grad.to("cpu") for p in model.parameters()]
    step = lucid.compile.make_step(model, lambda out: out)
    for x in (x1, x2):
        for p in model.parameters():
            p.grad = None
        step(x).backward()
    if compiled and len(step.eager_only):  # type: ignore[attr-defined]
        return "the step ran eagerly"
    for p, w in zip(model.parameters(), want, strict=True):
        if (p.grad is None) != (w is None):
            return f"grad is {p.grad is not None}, eager {w is not None}"
        if w is not None and (bad := _differs(p.grad, w)):
            return f"grad: {bad}"
    return ""


def _matrix_grad(name: str) -> str:
    case = _CASE_BY_NAME[name]
    x1 = _complex_input(case.shape, case.kind, 1)
    x2 = _complex_input(case.shape, case.kind, 2)
    model = _Weighted(case)
    try:
        model.prepare(x1)
        loss = model(x2)
        if not loss.requires_grad:
            return ""
        loss.backward()
    except Exception:  # noqa: BLE001 — eager decides which ops take complex
        return ""
    return _step_differs(model, x1, x2)


class _Body(nn.Module):
    def __init__(self, fn: Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]) -> None:
        super().__init__()
        lucid.manual_seed(3)
        self.w = nn.Parameter((lucid.rand(8) + 0.5).to(DEV))
        self._fn = fn

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self._fn(self.w, x)


#: A complex value inside a larger graph.  ``w`` is a real parameter.
_GRAPHS: dict[str, Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]] = {
    # the gradient crosses a complex value: a cast, a lane, a custom backward
    "cast_to_real": lambda w, x: (lucid.complex(w, x) * w).to(lucid.float32).sum(),
    "lane": lambda w, x: lucid.real(lucid.complex(w * x, x) * lucid.complex(x, x)).sum(),
    "modulus": lambda w, x: lucid.abs(lucid.complex(w, x) * w).sum(),
    "rotary": lambda w, x: lucid.view_as_real(
        lucid.view_as_complex((w * x).reshape(4, 2)) * lucid.complex(x[:4], x[4:])
    ).sum(),
    "refused_inside": lambda w, x: lucid.abs(lucid.complex(w * x, x).cumsum(0)).sum(),
    # the complex value is off the gradient path
    "off_path": lambda w, x: (w * lucid.abs(lucid.complex(x, x).cumsum(0))).sum(),
    "off_path_compiled": lambda w, x: (
        w * lucid.real(lucid.complex(x, x) * lucid.complex(x, x))
    ).sum(),
}

#: Graphs whose training step must stay compiled: every complex lowering in
#: them is declared and no gradient crosses one.
_STAYS_COMPILED = ("off_path_compiled",)


def _graph(name: str) -> str:
    lucid.manual_seed(1)
    x1, x2 = lucid.randn(8).to(DEV), lucid.randn(8).to(DEV)
    model = _Body(_GRAPHS[name])
    if bad := _step_differs(model, x1, x2, compiled=name in _STAYS_COMPILED):
        return bad
    with lucid.no_grad():
        want = model(x2)
        compiled = lucid.compile(model)
        compiled(x1)
        return _differs(compiled(x2), want)


def jobs() -> list[str]:
    """Every job there is, in run order."""
    out = [f"proof:{n}" for n in PROOFS] + [f"refused:{n}" for n in REFUSED]
    out += [f"special:{n}" for n in PROOFS]
    out += [f"fwd:{n}" for n in _CASE_BY_NAME]
    out += [f"grad:{n}" for n in _CASE_BY_NAME]
    out += [f"graph:{n}" for n in _GRAPHS]
    return out


_KINDS: dict[str, Callable[[str], str]] = {
    "proof": _proof,
    "refused": _refused,
    "special": _special,
    "fwd": _matrix_forward,
    "grad": _matrix_grad,
    "graph": _graph,
}


def main(names: list[str]) -> None:
    """Run ``names``, reporting each as it starts and ends."""
    for job in names:
        print(f"START {job}", flush=True)
        kind, name = job.split(":", 1)
        try:
            bad = _KINDS[kind](name)
        except Exception as why:  # noqa: BLE001 — the parent reports it
            bad = f"raised {type(why).__name__}: {str(why)[:200]}"
        print("RES " + json.dumps([job, bad]), flush=True)
        _C_engine.compile.session_cache_clear()


if __name__ == "__main__":
    main(sys.argv[1:])
