"""``dtype_contract.json`` says where every symbol it has no verdict for went (LCD-1066).

The generator replays the audit's own invocation against the reference.  A symbol whose call the
reference answered at no dtype used to vanish from the file -- it was in neither ``symbols`` nor
``unmapped`` -- so no sweep could see it, and nothing said it was missing.  ``histogramdd`` was
one: the reference's ``bins`` has no default, so the signature-derived ``histogramdd(x)`` that
Lucid answers is a call the reference cannot run.  Such a symbol is now listed under
``unmeasured``, and ``histogramdd`` has a call of its own and a verdict.
"""

import json

from lucid.test.unit.ops import _dtype_sweep as sweep

_SECTIONS = ("symbols", "unmapped", "unmeasured")


def _sections() -> dict[str, set[str]]:
    """The symbols of each section of the checked-in contract."""
    raw = json.loads(sweep.CONTRACT_PATH.read_text())
    return {name: set(raw[name]) for name in _SECTIONS}


def test_no_symbol_is_in_two_sections() -> None:
    sections = _sections()
    for first in _SECTIONS:
        for second in _SECTIONS:
            if first < second:
                assert not sections[first] & sections[second], (first, second)


def test_histogramdd_has_a_verdict() -> None:
    contract = sweep.Contract.load()
    assert contract.symbols["lucid.histogramdd"] == ["float32", "float64"]
    # Its integers and its bool are refused by the reference's kernel, so the sweeps ask Lucid.
    assert contract.int_refusals["lucid.histogramdd"] == "NotImplementedError"
    assert contract.bool_refusals["lucid.histogramdd"] == "NotImplementedError"
    assert "lucid.histogramdd" in sweep.probes()


def test_a_symbol_the_reference_could_not_replay_is_listed_not_dropped() -> None:
    # The reference's ``mv`` needs a vector where the audit's call passes a matrix.
    sections = _sections()
    assert "lucid.mv" in sections["unmeasured"]
    assert "lucid.mv" not in sections["symbols"]


def test_a_scan_with_its_dim_is_measured() -> None:
    # The audit names ``dim`` since both sides require it (LCD-1193).
    sections = _sections()
    assert "lucid.cumsum" in sections["symbols"]
    assert "lucid.cumsum" not in sections["unmeasured"]
