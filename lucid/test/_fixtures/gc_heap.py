"""A small heap for the tests that collect in loops (LCD-1178).

A full ``gc.collect()`` or ``gc.get_objects()`` costs time in proportion to
every object the process holds.  Late in a long run that is what tens of
thousands of earlier tests left alive: the hook-lifetime file took 17 s
alone, 88 s behind 3.3 million tracked objects, and 400 s in the CI gate.

A module opts in with ``pytestmark = pytest.mark.usefixtures("frozen_gc_heap")``.
What was alive before the module is collected once and then frozen: the
collector neither walks it nor lists it, so both calls see only what the
module's own tests made.  A reference from a frozen object still counts, so
a leak into a registry that predates the module is still seen as alive.
"""

import gc
from collections.abc import Iterator

import pytest


@pytest.fixture(scope="module")
def frozen_gc_heap() -> Iterator[None]:
    """Freeze the heap that predates this module for as long as it runs."""
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()
