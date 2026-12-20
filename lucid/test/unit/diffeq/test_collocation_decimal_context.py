"""LCD-1156: deriving the collocation tableaux must not touch the caller's decimal context.

``lucid.diffeq._collocation`` computes in 60-digit decimal.  It used to do that
by assigning ``getcontext().prec = 60`` at import, which silently moved every
later ``Decimal`` computation of the importing thread from 28 digits to 60.
The precision now belongs to the derivation: each entry point runs under its
own ``decimal.Context``.  What these pin is both halves of that contract -- the
caller's context is never changed (not by import, not by a call, not by a call
that raises), and the numbers the derivation returns do not depend on it.
"""

import decimal
import json
import subprocess
import sys
import textwrap
from collections.abc import Callable
from decimal import Decimal

import pytest

from lucid.diffeq import _collocation, _tableau

_USER_PRECISIONS = [3, 28, 200]
_FAMILIES: list[tuple[str, Callable[[int], list[Decimal]], int]] = [
    ("gauss", _collocation.gauss_nodes, 1),
    ("radau", _collocation.radau_nodes, 1),
    ("lobatto", _collocation.lobatto_nodes, 2),
]
_STAGES = range(1, 7)

# What a child interpreter prints: the precision it saw before the import, the
# precision after, and every derived tableau as exact float bit patterns.
_CHILD = textwrap.dedent("""
    import decimal, json, sys

    {setup}
    before = decimal.getcontext().prec
    import lucid.diffeq
    from lucid.diffeq import _tableau

    tableaux = {{
        name: [
            [[x.hex() for x in row] for row in t.a],
            [x.hex() for x in t.b],
            [x.hex() for x in t.c],
        ]
        for name, t in vars(_tableau).items()
        if isinstance(t, _tableau.ButcherTableau)
    }}
    print(json.dumps([before, decimal.getcontext().prec, tableaux]))
    """)


def _tableaux_here() -> dict[str, list[object]]:
    return {
        name: [
            [[x.hex() for x in row] for row in t.a],
            [x.hex() for x in t.b],
            [x.hex() for x in t.c],
        ]
        for name, t in vars(_tableau).items()
        if isinstance(t, _tableau.ButcherTableau)
    }


def _run_child(setup: str) -> tuple[int, int, dict[str, list[object]]]:
    result = subprocess.run(
        [sys.executable, "-c", _CHILD.format(setup=setup)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    before, after, tableaux = json.loads(result.stdout)
    return before, after, tableaux


class TestImportLeavesTheContextAlone:
    """The derivation runs once per process, at the first ``lucid.diffeq`` import."""

    def test_the_default_precision_survives_the_import(self) -> None:
        before, after, _ = _run_child("")
        assert before == after == 28

    @pytest.mark.parametrize("prec", _USER_PRECISIONS)
    def test_a_precision_the_caller_chose_survives_the_import(self, prec: int) -> None:
        before, after, _ = _run_child(f"decimal.getcontext().prec = {prec}")
        assert before == after == prec

    @pytest.mark.parametrize("prec", _USER_PRECISIONS)
    def test_the_derived_tableaux_do_not_depend_on_the_callers_precision(self, prec: int) -> None:
        _, _, tableaux = _run_child(f"decimal.getcontext().prec = {prec}")
        assert tableaux == _tableaux_here()

    def test_an_edited_default_context_changes_neither_the_import_nor_the_result(self) -> None:
        """A caller who tightened ``DefaultContext`` (precision, and ``Inexact`` as an error).

        Building the derivation's own ``Context`` from ``DefaultContext`` would inherit that, and
        the first division in the derivation would then raise ``Inexact``.
        """
        setup = textwrap.dedent("""
            decimal.DefaultContext.prec = 5
            decimal.DefaultContext.traps[decimal.Inexact] = True
            decimal.setcontext(decimal.Context())
            assert decimal.getcontext().prec == 5
            """)
        before, after, tableaux = _run_child(setup)
        assert before == after == 5
        assert tableaux == _tableaux_here()

    def test_the_callers_own_arithmetic_keeps_its_digits_after_the_import(self) -> None:
        # Not a restatement of the precision check: this is what a caller sees.
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import decimal; import lucid.diffeq; "
                "print(decimal.Decimal(1) / decimal.Decimal(3))",
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "0." + "3" * 28


@pytest.mark.parametrize("prec", _USER_PRECISIONS)
class TestCallsLeaveTheContextAlone:
    @pytest.mark.parametrize(("name", "nodes_of", "first"), _FAMILIES)
    def test_nodes_and_tableau_restore_the_callers_context(
        self, prec: int, name: str, nodes_of: Callable[[int], list[Decimal]], first: int
    ) -> None:
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            for stages in range(max(first, 2), 7):
                nodes = nodes_of(stages)
                _collocation.collocation_tableau(nodes)
                assert decimal.getcontext().prec == prec, (name, stages)

    @pytest.mark.parametrize(("name", "nodes_of", "first"), _FAMILIES)
    def test_results_are_the_same_whatever_precision_the_caller_runs_at(
        self, prec: int, name: str, nodes_of: Callable[[int], list[Decimal]], first: int
    ) -> None:
        for stages in _STAGES:
            if stages < first:
                continue
            baseline = nodes_of(stages)
            baseline_tableau = _collocation.collocation_tableau(baseline)
            with decimal.localcontext() as ctx:
                ctx.prec = prec
                nodes = nodes_of(stages)
                tableau = _collocation.collocation_tableau(nodes)
            assert [str(n) for n in nodes] == [str(n) for n in baseline], (name, stages)
            a, b = tableau
            base_a, base_b = baseline_tableau
            assert [x.hex() for row in a for x in row] == [x.hex() for row in base_a for x in row]
            assert [x.hex() for x in b] == [x.hex() for x in base_b]

    def test_a_call_that_raises_restores_the_callers_context(self, prec: int) -> None:
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            with pytest.raises(ValueError):
                _collocation.lobatto_nodes(1)
            assert decimal.getcontext().prec == prec

    def test_the_callers_arithmetic_is_unaffected_by_a_call(self, prec: int) -> None:
        with decimal.localcontext() as ctx:
            ctx.prec = prec
            _collocation.collocation_tableau(_collocation.gauss_nodes(3))
            assert str(Decimal(1) / Decimal(3)) == "0." + "3" * prec


def test_the_nodes_keep_the_derivations_precision_for_a_low_precision_caller() -> None:
    """The 60 digits are real: a caller at 3 digits still gets the root to ~1e-50."""
    with decimal.localcontext() as ctx:
        ctx.prec = 3
        nodes = _collocation.gauss_nodes(2)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        closed_form = (1 - 1 / Decimal(3).sqrt()) / 2
        assert abs(nodes[0] - closed_form) < Decimal("1E-50")


def test_the_module_constants_are_exact_powers_of_ten() -> None:
    assert _collocation._CONVERGED == Decimal("1E-50")
    assert _collocation._BRACKET == Decimal("1E-8")
    assert _collocation._CONTEXT.prec == _collocation._PRECISION == 60
