"""A trace node an op minted and never wired is popped when the op is refused (LCD-1045, LCD-1125).

Two things mint a trace node before the op has wired its inputs: an ``OpScopeFull`` frame
and, for an op that records itself by hand, ``compile::PendingNode``
(``lucid/_C/compile/Tracer.h``).  Both unwind through one rule (``settle`` in ``Tracer.cpp``):
an exception passing a node nothing wired means the op was refused, and the trace keeps no node
for it.  ``quantized_matmul`` minted its node with a bare ``on_op_enter`` and its input checks
threw afterwards, so a refusal left an unwired ``quantized_matmul`` (``inputs=[]``) behind
(LCD-1125); ``test_tracer_restored_after_throw.py`` holds the ``OpScopeFull`` cases.

What is held here:

- the refusals of ``quantized_matmul`` (Metal), one per operand it checks;
- a real op that nests one scope in another (``einsum`` calls ``matmul``/``reshape``) and is
  refused after an inner op has already recorded itself, so the refused node is not the last in
  the graph (the erase-from-the-middle branch) and, in the other case, so that an inner scope and
  its outer one both unwind.  An id goes back to the graph only when the popped node drew the last
  one; a node erased from the middle leaves its id spent, so the next op draws an id no node holds;
- a source scan that lists every raw ``on_op_enter`` caller, so a new one cannot mint a node
  that nothing unwinds.  ``lucid/_C/test/compile/test_pending_node.cpp`` runs the same rule on
  ``PendingNode`` and ``OpScopeFull`` directly.
"""

import re
from pathlib import Path

import pytest

import lucid
import lucid.backends as backends
from lucid._C import engine as _C_engine
from lucid.compile import _tracing
from lucid.quantization import _qgemm

_ENGINE = Path(lucid.__file__).parent / "_C"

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


# ── every raw caller of on_op_enter ──────────────────────────────────────────

#: Raw ``on_op_enter`` call sites, by file, with how many and why none of them needs an unwind.
#: A node minted bare is stranded by a throw before its ``on_op_io``; the rest of the engine mints
#: through ``OpScopeFull`` or ``compile::PendingNode``, which pop it.
_RAW_CALLERS = {
    "compile/Tracer.cpp": (
        1,
        "mint(): the one raw call behind PendingNode and OpScopeFull's frame",
    ),
    "core/TensorImpl.cpp": (
        2,
        "trace_gpu_op and detach_inplace: mint, then wire in the next statements, with no "
        "throwing statement between (checked below); to move onto PendingNode",
    ),
}

#: A statement that may throw an op's refusal or an allocation of its own; none may sit between a
#: raw mint and the ``on_op_io`` that wires it.
_MAY_THROW = re.compile(r"\bthrow\b|\.fail\(|ErrorBuilder|\bcheck_\w+\(|\bValidator\b|->at\(")


def _code(text: str) -> str:
    """``text`` without comments or the text of string literals."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', text)


def _sources() -> list[Path]:
    found = sorted(p for p in _ENGINE.rglob("*") if p.suffix in {".cpp", ".h", ".mm"})
    if not found:
        pytest.skip("the engine sources are not installed")
    return [p for p in found if "test" not in p.relative_to(_ENGINE).parts]


def _raw_calls() -> dict[str, list[tuple[int, list[str]]]]:
    """``{file: [(line, the statements from the call to the next on_op_io)]}``."""
    calls: dict[str, list[tuple[int, list[str]]]] = {}
    for path in _sources():
        lines = _code(path.read_text()).splitlines()
        for i, line in enumerate(lines):
            if not re.search(r"\bon_op_enter\s*\(", line):
                continue
            if re.search(r"\bvoid\s+on_op_enter|Tracer::on_op_enter", line):
                continue  # the declaration and the definition
            window: list[str] = []
            for follow in lines[i + 1 :]:
                if re.search(r"\bon_op_io\s*\(", follow):
                    break
                window.append(follow)
            else:
                window = lines[i + 1 :]
            calls.setdefault(path.relative_to(_ENGINE).as_posix(), []).append((i + 1, window))
    return calls


def test_the_only_raw_on_op_enter_callers_are_the_ones_accounted_for() -> None:
    """A new bare mint fails here until it moves onto ``PendingNode`` or is argued for."""
    counts = {path: len(found) for path, found in _raw_calls().items()}
    expected = {path: n for path, (n, _) in _RAW_CALLERS.items()}
    assert counts == expected, (
        "raw on_op_enter callers changed; mint through compile::PendingNode (or an OpScopeFull), "
        "which pops the node when the op is refused before on_op_io wires it: "
        f"found {counts}, accounted for {expected}"
    )


def test_a_raw_mint_is_wired_before_anything_can_refuse() -> None:
    """The reason the by-hand mints in ``TensorImpl.cpp`` need no unwind: nothing throws between."""
    for path, calls in _raw_calls().items():
        if path == "compile/Tracer.cpp":
            continue
        for line, window in calls:
            assert len(window) <= 4, f"{path}:{line}: more than a statement or two before on_op_io"
            risky = [stmt for stmt in window if _MAY_THROW.search(stmt)]
            assert not risky, f"{path}:{line}: a statement that can refuse sits before on_op_io"


def test_the_quantized_matmul_mint_goes_through_pending_node() -> None:
    source = (_ENGINE / "ops" / "quantized" / "QuantizedMatmul.cpp").read_text()
    code = _code(source)
    assert re.search(r"\bPendingNode\b", code)
    assert not re.search(r"\bon_op_enter\b", code)


def test_op_scope_full_still_mints_through_the_unwinding_frame() -> None:
    """``OpScopeFull`` must reach ``on_scope_enter`` (the registry the exit hook settles)."""
    code = _code((_ENGINE / "core" / "Scope.h").read_text())
    assert re.search(r"\bon_scope_enter\s*\(", code)
    assert not re.search(r"\bon_op_enter\b", code)
