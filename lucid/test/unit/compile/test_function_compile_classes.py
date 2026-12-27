"""Every Lucid ``Function`` subclass is classified for ``lucid.compile`` (LCD-570b).

Each ``Function`` defined in ``lucid/`` (outside ``lucid/test/``) belongs to
one of five compile categories:

* ``TRACE_FORM`` — bookkeeping nodes whose compile recording takes their
  :attr:`~lucid.autograd.Function._trace_form` instead of registering the node.
* ``EXACT`` — nodes whose ``backward`` is the exact derivative of their
  recorded ``forward`` (:attr:`~lucid.autograd.Function._exact_derivative`), so
  a compiled backward may differentiate the recording when eager would also run
  ``backward``.
* ``TRACED_BACKWARD`` — nodes whose ``backward`` is traced into a
  ``VjpRegion`` (:attr:`~lucid.autograd.Function._traced_backward`) and lowered
  alongside the forward graph into the compiled executable.
* ``CUSTOM`` — nodes whose ``backward`` a compiled backward cannot run (either
  because ``backward`` is not the recorded ``forward``'s derivative, or because
  the op has no compile emitter or runs a host / nested-autograd backward).
* ``UNTRACED`` — nodes invoked only under ``untraced()`` so a compile recording
  never reaches ``Function.apply``.
* ``COMPILE_INTERNAL`` — nodes ``lucid.compile`` itself registers to execute a
  compiled step or segment.
"""

import ast
from pathlib import Path

TRACE_FORM: frozenset[str] = frozenset(
    {
        "_Snapshot",
        "_Overwritten",
        "_TruncQuotient",
        "_RoundDecimals",
        # Special edge-value backwards (LCD-772)
        # Exact slopes of the gamma-family densities' primitives (LCD-1050)
        "_StirlingSeries",
        # The reference's one-sided ``lerp`` gradient under its two-sided value (LCD-1101)
        "_Lerp",
        # Complex ``sgn`` / ``angle`` / table-exponent power: the reference's gradient order (LCD-1163)
        "_Sgn",
        "_Angle",
        "_ComplexScalarPower",
        # Complex elementary ops with the reference's value order and gradient (LCD-1167)
        "_ComplexExp2",
        "_ComplexExpm1",
        "_ComplexLog10",
        "_ComplexLog1p",
        "_ComplexSinc",
    }
)

EXACT: frozenset[str] = frozenset({"_CheckpointFn"})

TRACED_BACKWARD: frozenset[str] = frozenset(
    {
        "_MatrixPowerZero",
        # Slope-only corrections of the gamma-family densities (LCD-1054)
        "_SlopeFromOne",
        "_ValueAndSlopes",
        "_StandardGamma",
        "_StandardLogGamma",
        "_FakeQuantizeAffine",
        "_CholeskyAutograd",
        "_SVD",
        "_QR",
        "_Pinv",
        "_Eigh",
        "_SlogdetFromLU",
        "_Erfc",
        # Slopes that differ from the forward's own at NaN, poles and domain ends (LCD-1197, LCD-1211)
        "_Asinh",
        "_Acosh",
        "_Atanh",
        "_Entr",
        "_Erfcx",
        "_HalfLineEdge",
        "_I0",
        "_Ndtri",
        "_LogGamma",
        "_Polygamma",
        "_Bd0",
        # The CPU kernels of the gamma-family KL; a recording takes the plain forms (LCD-1050)
        "_DirichletKl",
        "_GammaKl",
    }
)

CUSTOM: frozenset[str] = frozenset(
    {
        # ``roi_align``: its forward reads the box coordinates on the host (LCD-1203)
        "_RoIAlignFunction",
        # FFT (no MPSGraph emitter yet)
        "_FftnAutograd",
        "_RfftnAutograd",
        "_IrfftnAutograd",
        # Linalg (complex / pivot-table factorizations without MPSGraph emitter)
        "_Eig",
        "_LUFactorGrad",
        "_LDLFactorComplexGrad",
        "_LDLFactorGrad",
        # ``lu_solve`` has no emitter; ``slogdet``'s traced backward takes ``inv`` of
        # ``Aᵀ`` instead and reaches this only in eager (LCD-954)
        "_InverseTransposeFromLU",
        # nn: the reference's hand-written backward, not its forward's derivative
        "_CrossMapLRN2d",
        # Special (host loop in forward)
        "_RegularizedGamma",
        # Host / nested-autograd ODE backward
        "_EventTimeGradient",
        "_AdjointSolve",
        # ``once_differentiable``'s tail: a node whose backward only raises
        "_DelayedError",
        # complete-mode QR's extra columns: a backward that reaches them raises (LCD-940)
        "_QrCompleteTail",
    }
)

UNTRACED: frozenset[str] = frozenset(
    {
        "_Ldexp",
        "_MetalFrexp",
        # GRU / RNN engine kernel: a recording takes the per-step loop, and is refused (LCD-1308)
        "_KernelLayer",
    }
)

COMPILE_INTERNAL: frozenset[str] = frozenset({"_CompiledStepFunction", "_SegmentFunction"})

ALL_CATEGORIES: tuple[tuple[str, frozenset[str]], ...] = (
    ("TRACE_FORM", TRACE_FORM),
    ("EXACT", EXACT),
    ("TRACED_BACKWARD", TRACED_BACKWARD),
    ("CUSTOM", CUSTOM),
    ("UNTRACED", UNTRACED),
    ("COMPILE_INTERNAL", COMPILE_INTERNAL),
)

_FUNCTION_BASES = frozenset({"Function", "_AutogradFunction"})


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _class_sets_attribute(node: ast.ClassDef, attr_name: str) -> bool:
    for stmt in node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == attr_name:
                    return True
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == attr_name:
                return True
    return False


def _scan_lucid_functions() -> tuple[set[str], set[str], set[str], set[str]]:
    """Return ``(all_functions, trace_form_set, exact_derivative_set, traced_backward_set)``."""
    root = Path(__file__).resolve().parents[3]
    test_root = root / "test"
    found: set[str] = set()
    trace_forms: set[str] = set()
    exact_derivatives: set[str] = set()
    traced_backwards: set[str] = set()
    for path in sorted(root.rglob("*.py")):
        if test_root in path.parents:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = {_base_name(b) for b in node.bases}
            if not (bases & _FUNCTION_BASES):
                continue
            found.add(node.name)
            if _class_sets_attribute(node, "_trace_form"):
                trace_forms.add(node.name)
            if _class_sets_attribute(node, "_exact_derivative"):
                exact_derivatives.add(node.name)
            if _class_sets_attribute(node, "_traced_backward"):
                traced_backwards.add(node.name)
    return found, trace_forms, exact_derivatives, traced_backwards


def test_categories_are_mutually_disjoint() -> None:
    seen: dict[str, str] = {}
    for category, members in ALL_CATEGORIES:
        for name in members:
            assert name not in seen, f"{name} is listed in both {seen[name]} and {category}"
            seen[name] = category


def test_every_lucid_function_is_classified_in_exactly_one_category() -> None:
    found, trace_forms, exact_derivatives, traced_backwards = _scan_lucid_functions()
    classified = frozenset().union(*(members for _, members in ALL_CATEGORIES))
    unclassified = sorted(found - classified)
    stale = sorted(classified - found)
    assert not unclassified, f"Unclassified Function subclasses in lucid/: {unclassified}"
    assert not stale, f"Classified names no longer in lucid/: {stale}"
    assert trace_forms == TRACE_FORM
    assert exact_derivatives == EXACT
    assert traced_backwards == TRACED_BACKWARD
