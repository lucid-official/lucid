"""The last rank-5+ ops that ran MPSGraph's slice loop (LCD-920).

``detach`` / ``contiguous`` hand their input on, and were read as ops the rank pass did not
know: the rewrite of the producer in front of them was dropped, so ``(a * 2).detach() + 1``
and every composite holding a ``detach`` (``expm1``, ``lgamma``) ran in the slice loop.
``nan_to_num`` is elementwise; ``lp_normalize``, ``sort``, ``argsort``, ``topk``, ``unbind``
and ``unfold_dim`` name one axis, so the axes on each side of it merge.

The IR is read with no GPU; the values and gradients compare the rewritten graph with eager
and with the unrewritten one.  The last test reads the sources: every emitter has to be
either known to ``RankCanon.cpp`` or listed in :data:`_LEFT_OUT` with its reason.
"""

import math
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.devices import metal_available
from lucid.test.unit.compile._rank_probes import NOT_PROBED, PROBES
from lucid.test.unit.compile._rank_twins import Side, _filled, rank_ir, wide_ops
from lucid.test.unit.compile.test_rank_canonical_movement import (
    _TOL,
    _canon,
    _check_step,
    _close,
    _default_gate,
    _forward,
    _on_metal,
    _only,
    _same,
    _shape,
    _values,
    _with_nonfinite,
)

__all__ = ["_default_gate"]  # the autouse fixture that pins the lead gate

needs_metal = pytest.mark.skipif(not metal_available(), reason="compile needs Metal")

pytestmark = pytest.mark.filterwarnings(
    "error::lucid.compile._core.fallback.CompileFallbackWarning"
)

Shape = tuple[int, ...]
Op = Callable[[lucid.Tensor], lucid.Tensor]

R5: Shape = (3, 4, 2, 3, 4)
R6: Shape = (3, 2, 4, 3, 2, 4)
_SHAPES = {"rank5": R5, "rank6": R6}
_DTYPES = [lucid.float32, lucid.float16]


def _first(result: lucid.Tensor | Sequence[lucid.Tensor]) -> lucid.Tensor:
    return result if isinstance(result, lucid.Tensor) else result[0]


def _weigh(pieces: Sequence[lucid.Tensor]) -> lucid.Tensor:
    """One tensor from every piece of a multi-output op, each with its own factor."""
    out = None
    for k, piece in enumerate(pieces):
        term = piece * float(k + 1)
        out = term if out is None else out + term
    assert out is not None
    return out


#: ``(op, the recorded op it names, exact)``; ``exact`` ops only move values.
_OPS: dict[str, tuple[Op, str, bool]] = {
    "detach": (lambda t: (t * 2.0).detach() + t, "detach", True),
    "detach_product": (lambda t: (t * 2.0).detach() * t, "detach", True),
    "contiguous": (lambda t: (t.transpose(1, 2).contiguous() * 2.0), "contiguous", True),
    "nan_to_num": (
        lambda t: lucid.nan_to_num(t, nan=1.0, posinf=2.0, neginf=-2.0),
        "nan_to_num",
        True,
    ),
    "normalize_last": (lambda t: F.normalize(t, dim=-1), "lp_normalize", False),
    "normalize_mid": (lambda t: F.normalize(t, dim=1), "lp_normalize", False),
    "unbind_last": (lambda t: _weigh(lucid.unbind(t, -1)), "unbind", True),
    "unbind_mid": (lambda t: _weigh(lucid.unbind(t, 1)), "unbind", True),
    "unfold_last": (lambda t: t.unfold(-1, 2, 1), "unfold_dim", True),
    "unfold_mid": (lambda t: t.unfold(1, 2, 2), "unfold_dim", True),
    "sort_last": (lambda t: _first(lucid.sort(t, -1)), "sort", True),
    "sort_mid": (lambda t: _first(lucid.sort(t, 1)), "sort", True),
    "argsort_last": (lambda t: t * lucid.argsort(t, -1).to(t.dtype), "argsort", True),
    "topk_last": (lambda t: _first(lucid.topk(t, 2, -1)), "topk", True),
    "topk_mid": (lambda t: _first(lucid.topk(t, 2, 1)), "topk", True),
    "median": (lambda t: _first(lucid.median(t, -1)), "argsort", True),
    "kthvalue": (lambda t: _first(lucid.kthvalue(t, 2, -1)), "sort", True),
}

# ── the IR ────────────────────────────────────────────────────────────────────────────

#: Ops that may read rank 5+: a reduction reads a view for free, a squeeze is a view, and a
#: constant is not computed.
_FREE = {"sum", "squeeze", "full"}


@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
@pytest.mark.parametrize("name", sorted(_OPS))
def test_no_op_reads_or_writes_rank_5(name: str, shape_name: str) -> None:
    op, recorded, _ = _OPS[name]
    x = _filled(_SHAPES[shape_name])
    fn: Op = lambda t: op(t * 1.0) + 0.0
    ops, shapes = rank_ir(Side(fn, (x,)), "0")
    assert recorded in [n.name for n in ops]
    assert set(wide_ops(ops, shapes)) <= _FREE


def test_expm1_keeps_its_detach_in_the_rewrite() -> None:
    ops, shapes = rank_ir(Side(lambda t: lucid.expm1(t * 0.5), (_filled(R5),)), "0")
    assert set(wide_ops(ops, shapes)) <= {"zeros"}


def test_the_named_axis_runs_between_the_two_merged_runs() -> None:
    x = _filled(R5)
    assert _shape(_only(_canon(lambda t: lucid.sort(t, 2), x), "sort")) == (12, 2, 12)
    assert _shape(_only(_canon(lambda t: F.normalize(t, dim=1), x), "lp_normalize")) == (3, 4, 24)
    unfold = _only(_canon(lambda t: t.unfold(1, 2, 1), x), "unfold_dim")
    assert _shape(unfold) == (3, 3, 24, 2) and unfold.attrs["dim"] == 1
    node = _only(_canon(lambda t: lucid.topk(t, 2, 1)[0], x), "topk")
    assert [tuple(m.shape) for m in node.outputs] == [(3, 2, 24)] * 2 and node.attrs["axis"] == 1
    node = _only(_canon(lambda t: lucid.unbind(t, 2)[0], x), "unbind")
    assert [tuple(m.shape) for m in node.outputs] == [(12, 12)] * 2 and node.attrs["axis"] == 1


def test_unbind_of_a_rank_5_feed_alone_is_rewritten() -> None:
    """No op result is rank 5 here: the pass has to look at the feed."""
    ops = _canon(lambda t: lucid.unbind(t, 1)[0], _filled(R5))
    assert _shape(_only(ops, "unbind")) == (3, 24)


@pytest.mark.parametrize(
    "fn,shape,name",
    [
        (lambda t: lucid.unbind(t, -1)[0], (1, 1, 1, 1, 4), "unbind"),
        (lambda t: (t * 1.0).detach(), R5, "detach"),
    ],
    ids=["unbind-nothing-left", "detach-below-gate"],
)
def test_what_the_rule_declines(fn: Op, shape: Shape, name: str) -> None:
    gate = None if name == "detach" else "0"
    ops = _canon(fn, _filled(shape), gate=gate)
    assert len(_only(ops, name).outputs[0].shape) == len(shape) - (name == "unbind")
    assert not [n for n in ops if n.name == "reshape"]


@pytest.mark.parametrize(
    "fn,name",
    [
        (lambda t: lucid.sort(t, 0), "sort"),
        (lambda t: lucid.unbind(t, 0)[0], "unbind"),
        (lambda t: t.unfold(0, 2, 1), "unfold_dim"),
    ],
    ids=["sort", "unbind", "unfold_dim"],
)
def test_a_symbolic_batch_named_by_the_axis_is_left_alone(fn: Op, name: str) -> None:
    before = _canon(fn, _filled(R5), gate="-1")
    after = _canon(fn, _filled(R5), gate="0", dynamic=True)
    assert [tuple(m.shape) for m in _only(after, name).outputs] == [
        tuple(m.shape) for m in _only(before, name).outputs
    ]


# ── values and gradients ──────────────────────────────────────────────────────────────


@needs_metal
@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
@pytest.mark.parametrize("name", sorted(_OPS))
def test_the_forward_matches_eager_and_the_unrewritten_graph(
    name: str, shape_name: str, dtype: lucid.dtype
) -> None:
    op, _, exact = _OPS[name]
    base = _filled(_SHAPES[shape_name], 0.3)
    if name != "nan_to_num":
        x = _on_metal(base, dtype)
    elif dtype == lucid.float32:
        x = _on_metal(_with_nonfinite(base), dtype)
    else:
        # NaN only: the compiled float16 emitter keeps an infinity, with or without the pass.
        nan = lucid.full_like(base, float("nan"))
        x = _on_metal(lucid.where(base > 2.0, nan, base), dtype)
    fn: Op = lambda t: op(t * 1.0) + 0.0
    want = fn(x)
    on = _forward(fn, (x,), "0")
    off = _forward(fn, (x,), "-1")
    _close(on, want, _TOL[dtype] * 4, "rewritten vs eager")
    if exact:
        _same(on, off, "rewritten vs unrewritten")
    else:
        _close(on, off, _TOL[dtype] * 4, "rewritten vs unrewritten")


@needs_metal
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("shape_name", sorted(_SHAPES))
@pytest.mark.parametrize("name", sorted(_OPS))
def test_the_step_matches_eager_and_the_unrewritten_graph(
    name: str, shape_name: str, dtype: lucid.dtype
) -> None:
    """``detach`` rows are the gradient cut: the gradient only flows past the other operand."""
    op, _, _ = _OPS[name]
    _check_step(op, False, _SHAPES[shape_name], dtype)


# ── signed zeros, NaN and ties ────────────────────────────────────────────────────────


def _signed(values: lucid.Tensor) -> list[tuple[float, float]]:
    """Each value with its sign, so that -0.0 and +0.0 differ; NaN reads as a marker."""
    return [(2.0, 0.0) if math.isnan(v) else (v, math.copysign(1.0, v)) for v in _values(values)]


def _awkward(dtype: lucid.dtype) -> lucid.Tensor:
    """Rows along the last axis holding both zeros, NaN, both infinities and repeats."""
    row = [0.0, -0.0, 1.0, float("nan"), -0.0, 0.0, float("inf"), 1.0, float("-inf"), 0.0]
    rows = [row[k % 10] for k in range(3 * 4 * 2 * 3 * 4)]
    return _on_metal(lucid.tensor(rows).reshape(*R5), dtype)


@needs_metal
@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize("axis", [-1, 1])
@pytest.mark.parametrize("descending", [False, True])
def test_ties_zeros_and_nan_keep_eagers_order(
    descending: bool, axis: int, dtype: lucid.dtype
) -> None:
    x = _awkward(dtype)
    fns: list[Op] = [
        lambda t: _first(lucid.sort(t, axis, descending)),
        lambda t: lucid.argsort(t, axis, descending),
        lambda t: lucid.topk(t, 2, axis, largest=descending)[0],
        lambda t: lucid.topk(t, 2, axis, largest=descending)[1],
    ]
    for fn in fns:
        kernel: Op = lambda t: fn(t * 1.0)
        want = kernel(x)
        for gate in ("0", "-1"):
            assert _signed(_forward(kernel, (x,), gate)) == _signed(want), gate


# ── the sweep ─────────────────────────────────────────────────────────────────────────

_GROUPS: dict[str, str] = {
    "no tensor operand: nothing to view": "zeros ones full arange linspace rand randn randint "
    "uniform normal bernoulli meshgrid",
    "loss that reduces inside, not measured": "bce_loss nll_loss cross_entropy_loss",
    "measured level with rank 4, or elementwise then reduced": "bce_with_logits norm "
    "scaled_dot_product_attention rotary_pos_embedding",
    "operands are rank <= 4 by layout (images, matrices, vectors)": "conv1d conv2d "
    "conv_transpose1d conv_transpose2d max_pool1d max_pool2d avg_pool1d avg_pool2d "
    "interpolate_nearest_2d interpolate_bilinear interpolate_nearest_3d interpolate_trilinear "
    "grid_sample affine_grid fold unfold global_response_norm",
    "linear algebra with batch axes, not measured": "inv det qr svd eigh cholesky "
    "solve_triangular pinv matrix_power lu_factor inner outer dot tensordot trace diagonal "
    "bilinear_layer",
    "complex or bit-level lanes": "complex conj real imag view_as_complex view_as_real bitcast",
    "training-time or stateful, not measured": "batch_norm batch_norm1d batch_norm3d "
    "batch_norm_eval alpha_dropout dropoutnd dropout_stateful",
}

_LEFT_OUT = {name: reason for reason, names in _GROUPS.items() for name in names.split()}

_COMPILE = Path(__file__).parents[3] / "_C" / "compile"


def _emitter_names() -> set[str]:
    """Every op name an emitter registers: a returned ``op_name`` or a constructor argument."""
    names: set[str] = set()
    for path in (_COMPILE / "OpEmitters").rglob("*.mm"):
        text = path.read_text()
        names |= set(re.findall(r'op_name\(\) const override \{\s*return "(\w+)"', text))
        names |= set(re.findall(r'make_unique<[^;()]*>\(\s*"(\w+)"', text))
        for pair in re.findall(r'return IS_MAX \? "(\w+)" : "(\w+)"', text):
            names |= set(pair)
    return names


def test_every_emitter_is_ruled_or_listed_with_a_reason() -> None:
    emitters = _emitter_names()
    assert len(emitters) > 150, "the source pattern stopped matching the registrations"
    known = set(re.findall(r'"(\w+)"', (_COMPILE / "RankCanon.cpp").read_text()))
    assert sorted(emitters - known - set(_LEFT_OUT)) == []
    assert sorted(set(_LEFT_OUT) & known) == []
    assert sorted(set(_LEFT_OUT) - emitters) == []
    assert sorted(known & emitters - set(PROBES) - set(NOT_PROBED)) == []
    assert sorted(set(PROBES) & set(NOT_PROBED)) == []
    assert sorted((set(PROBES) | set(NOT_PROBED)) - emitters) == []


@pytest.mark.parametrize("name", sorted(PROBES))
def test_a_ruled_op_computes_nothing_at_rank_5(name: str) -> None:
    """The twin of a rank-5 call is the rank-4 one: no computing op keeps a rank-5 operand."""
    op = PROBES[name]
    x = _filled(R5)
    x = x / 3.0 if name in ("arccos", "arcsin", "erfinv") else x
    ops, shapes = rank_ir(Side(lambda t: op(t * 1.0), (x,)), "0")
    assert name in [n.name for n in ops]
    # constants are not computed, and a reduction reads a view for free
    assert set(wide_ops(ops, shapes)) <= _FREE | {"arange", "ones", "zeros", "full"}
