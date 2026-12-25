"""A trace node is popped when its op is refused, wired or not (LCD-1045, LCD-1125, LCD-1134).

Two things mint a trace node: an ``OpScopeFull`` frame and, for an op that records itself by
hand, ``compile::PendingNode`` (``lucid/_C/compile/Tracer.h``).  Both unwind through one rule
(``settle`` in ``Tracer.cpp``): an exception passing a node means the op was refused, and the
trace keeps no node for it, nor the identities its wiring claimed.  ``Tracer::on_op_enter`` is
private, so the compiler rules out a mint nothing unwinds; ``test_tracer_restored_after_throw.py``
holds the ``OpScopeFull`` cases.

What is held here:

- the refusals of ``quantized_matmul`` (Metal), one per operand it checks;
- ops refused after they wired their node: the kernel families and the ops that record
  themselves before their backward is built all check saved inputs after recording;
- a real op that nests one scope in another (``einsum`` calls ``matmul``/``reshape``) and is
  refused after an inner op has already recorded itself, so the refused node is not the last in
  the graph (the erase-from-the-middle branch) and, in the other case, so that an inner scope and
  its outer one both unwind.  An id goes back to the graph only when nothing holds it: a node
  erased from the middle leaves its id spent, so the next op draws an id no node holds.

``lucid/_C/test/compile/test_pending_node.cpp`` runs the same rule on ``PendingNode`` and
``OpScopeFull`` directly.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.backends as backends
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.compile import _tracing
from lucid.quantization import _qgemm

needs_quantized = pytest.mark.skipif(
    not (backends.quantized.available and lucid.metal.is_available()),
    reason="engine lacks quantized ops or Metal unavailable",
)


def _unwired(tracer: _C_engine.compile.Tracer) -> list[str]:
    """Names of recorded nodes that read nothing: a node nothing wired.

    Every op in these tests takes a tensor, so a node with no inputs is a placeholder an op left.
    """
    return [node.name for node in tracer.graph.ops if len(node.inputs) == 0]


def _names(tracer: _C_engine.compile.Tracer) -> list[str]:
    return [node.name for node in tracer.graph.ops]


def _record_and_expect_a_fresh_id(tracer: _C_engine.compile.Tracer, probe: lucid.Tensor) -> None:
    """Records one more op and checks its output id is none a node already holds.

    The unwind gives an id back only when the popped node drew the last one.  A node erased from the
    middle keeps its id spent, because a later live node (or its feed) already holds ids above it.
    """
    held = {
        i for node in tracer.graph.ops for i in (*node.inputs, *(out.id for out in node.outputs))
    }
    lucid.neg(probe)
    assert tracer.graph.ops[-1].outputs[0].id not in held


# ── quantized_matmul ─────────────────────────────────────────────────────────


def _quantized_operands() -> dict[str, lucid.Tensor]:
    """Packed weight, scales and biases as ordinary tensors, and as inference tensors."""
    w = lucid.randn(64, 128, device="metal")
    parts = ("w", "scales", "biases")
    plain = dict(zip(parts, _qgemm.quantize(w, group_size=64, bits=8), strict=True))
    with lucid.inference_mode():
        frozen = dict(zip(parts, _qgemm.quantize(w, group_size=64, bits=8), strict=True))
    return {**plain, **{f"{name}_inference": t for name, t in frozen.items()}}


@needs_quantized
@pytest.mark.parametrize("refused", ["w", "scales", "biases"])
def test_a_refused_quantized_matmul_leaves_no_node(refused: str) -> None:
    """The refusal comes after the node is minted and before ``wire_autograd``.

    ``x`` needs grad and one frozen operand was built under ``inference_mode``: saving an
    inference tensor for backward is refused, once per operand the op checks.
    """
    ops = _quantized_operands()
    operand = {name: ops[name] for name in ("w", "scales", "biases")}
    operand[refused] = ops[f"{refused}_inference"]
    x = lucid.randn(2, 128, device="metal", requires_grad=True)
    probe = lucid.randn(3, device="metal")
    with _tracing() as tracer:
        lucid.relu(probe)
        before = tracer.op_count()
        with pytest.raises(_C_engine.LucidError, match="Inference tensors cannot be saved"):
            _qgemm.quantized_matmul(x, operand["w"], operand["scales"], operand["biases"])
        assert tracer.op_count() == before, _names(tracer)
        assert _unwired(tracer) == []
        _record_and_expect_a_fresh_id(tracer, probe)
        assert tracer.op_count() == before + 1, "the trace stopped recording after the refusal"
    assert _names(tracer) == ["relu", "neg"]


@needs_quantized
@pytest.mark.parametrize("needs_grad", [False, True], ids=["no-grad", "grad"])
def test_a_quantized_matmul_that_runs_records_one_wired_node(needs_grad: bool) -> None:
    """The success path is unchanged: one node, all four frozen/live inputs wired."""
    ops = _quantized_operands()
    x = lucid.randn(2, 128, device="metal", requires_grad=needs_grad)
    with _tracing() as tracer:
        _qgemm.quantized_matmul(x, ops["w"], ops["scales"], ops["biases"])
    assert _names(tracer) == ["quantized_matmul"]
    assert len(tracer.graph.ops[0].inputs) == 4
    assert _unwired(tracer) == []


# ── refused after the node was wired ─────────────────────────────────────────


#: Op the refusal is in → a call that saves an inference tensor for backward, built from
#: ``(plain tracked, inference operand, inference mask, inference index, inference matrix,
#: inference leaf that requires grad, tracked matrix)``.
_WIRED_REFUSALS: dict[str, Callable[..., object]] = {
    "mul": lambda a, other, cond, idx, mat, leaf, w: lucid.mul(a, other),
    "div": lambda a, other, cond, idx, mat, leaf, w: lucid.div(a, other),
    "square": lambda a, other, cond, idx, mat, leaf, w: lucid.square(leaf),
    "matmul": lambda a, other, cond, idx, mat, leaf, w: lucid.matmul(w, mat),
    "linear": lambda a, other, cond, idx, mat, leaf, w: F.linear(mat.mT, w),
    "where": lambda a, other, cond, idx, mat, leaf, w: lucid.where(cond, a, other),
    "masked_fill": lambda a, other, cond, idx, mat, leaf, w: a.masked_fill(cond, 0.0),
    "gather": lambda a, other, cond, idx, mat, leaf, w: lucid.gather(a, 0, idx),
}


@pytest.mark.parametrize("op", list(_WIRED_REFUSALS))
def test_an_op_refused_after_wiring_leaves_no_node(op: str, device: str) -> None:
    with lucid.inference_mode():
        other = lucid.randn(4, device=device) + 2.0
        mat = lucid.randn(3, 2, device=device)
        cond = lucid.tensor([True, False, True, False], device=device)
        idx = lucid.tensor([0, 1, 2, 3], device=device)
        leaf = lucid.randn(4, device=device, requires_grad=True)
    a = lucid.randn(4, device=device, requires_grad=True)
    w = lucid.randn(2, 3, device=device, requires_grad=True)
    probe = lucid.randn(3, device=device)
    with _tracing() as tracer:
        lucid.relu(probe)
        with pytest.raises(_C_engine.LucidError, match="Inference tensors cannot be saved"):
            _WIRED_REFUSALS[op](a, other, cond, idx, mat, leaf, w)
        assert op not in _names(tracer), _names(tracer)
        _record_and_expect_a_fresh_id(tracer, probe)
    assert _names(tracer)[0] == "relu" and _names(tracer)[-1] == "neg"


# ── nested scopes and the erase from the middle ──────────────────────────────


def _einsum_operands(device: str) -> tuple[lucid.Tensor, lucid.Tensor]:
    return lucid.randn(2, 3, device=device), lucid.randn(3, 4, device=device)


def test_an_inner_scope_and_its_outer_one_both_unwind(device: str) -> None:
    """``einsum`` opens a scope, runs ``reshape`` twice, then ``matmul`` refuses mixed dtypes.

    ``matmul``'s own scope unwinds first and is the last node, so it pops; ``einsum``'s node has
    the two ``reshape`` nodes after it, so it is erased from the middle of the vector.
    """
    a, b = _einsum_operands(device)
    half = b.to(lucid.float16)
    probe = lucid.randn(3, device=device)
    with _tracing() as tracer:
        lucid.relu(probe)
        with pytest.raises(_C_engine.DtypeMismatch):
            lucid.einops.einsum("ij,jk->ik", a, half)
        names = _names(tracer)
        assert "einsum" not in names and "matmul" not in names, names
        assert names[0] == "relu" and len(names) > 1, "the inner nodes the op recorded stay"
        assert _unwired(tracer) == []
        _record_and_expect_a_fresh_id(tracer, probe)
    assert _names(tracer)[-1] == "neg"


def test_a_refusal_after_an_inner_op_finished_erases_the_outer_node_from_the_middle(
    device: str,
) -> None:
    """The third operand is refused after the first contraction recorded its ops."""
    a, b = _einsum_operands(device)
    c_int = lucid.ones((4, 5), dtype=lucid.int32, device=device)
    probe = lucid.randn(3, device=device)
    with _tracing() as tracer:
        lucid.relu(probe)
        with pytest.raises(_C_engine.DtypeMismatch):
            lucid.einops.einsum("ij,jk,kl->il", a, b, c_int)
        names = _names(tracer)
        assert "einsum" not in names, names
        assert "matmul" in names, "the first contraction ran before the refusal"
        assert _unwired(tracer) == []
        _record_and_expect_a_fresh_id(tracer, probe)
    assert _names(tracer)[-1] == "neg"
