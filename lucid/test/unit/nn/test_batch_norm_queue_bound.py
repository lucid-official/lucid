"""Work queued without a wait, by a loop that reads nothing, stays bounded.

A forward in training mode schedules the running-statistics update without
waiting for it, so recalibrating under ``no_grad`` used to queue steps faster
than the GPU ran them, each one keeping its buffers (LCD-1327).  A loop of
backward passes that accumulate did the same.
"""

import pytest

import lucid
import lucid.nn as nn
from lucid.test.unit.compile._footprint import footprint_mb

pytestmark = [
    pytest.mark.skipif(not lucid.metal.is_available(), reason="needs Metal"),
    pytest.mark.requires_unsanitized_memory,
]

_STEPS = 30


def test_unread_training_forwards_do_not_pile_up() -> None:
    lucid.metal.empty_cache()
    layers: list[nn.Module] = [nn.Conv2d(3, 48, 3, padding=1)]
    for _ in range(6):
        layers += [nn.Conv2d(48, 48, 3, padding=1), nn.BatchNorm2d(48)]
    model = nn.Sequential(*layers).to("metal")
    x = lucid.randn(8, 3, 48, 48, device="metal")
    before = footprint_mb()

    peak = before
    for step in range(_STEPS):
        with lucid.no_grad():
            model(x)
        if step % 5 == 4:
            peak = max(peak, footprint_mb())
    assert peak - before < 700.0


@pytest.mark.parametrize(
    ("bias", "named"),
    [
        pytest.param(True, False, id="backward"),
        # Every held gradient is then a large array.
        pytest.param(False, False, id="no bias"),
        # The held gradients are scheduled from Python, as new objects.
        pytest.param(True, True, id="backward inputs"),
    ],
)
def test_unread_accumulating_passes_do_not_pile_up(bias: bool, named: bool) -> None:
    lucid.metal.empty_cache()
    model = nn.Sequential(
        nn.Linear(1024, 1024, bias=bias), nn.ReLU(), nn.Linear(1024, 1024, bias=bias)
    ).to("metal")
    x = lucid.randn(512, 1024, device="metal")
    inputs = list(model.parameters()) if named else None
    before = footprint_mb()

    peak = before
    for step in range(_STEPS * 4):
        (model(x) ** 2).mean().backward(inputs=inputs)
        if step % 5 == 4:
            peak = max(peak, footprint_mb())
    assert peak - before < 550.0
