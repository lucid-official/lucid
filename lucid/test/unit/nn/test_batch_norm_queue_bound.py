"""Work queued without a wait, by a loop that reads nothing, stays bounded.

A forward in training mode schedules the running-statistics update without
waiting for it, so recalibrating under ``no_grad`` used to queue steps faster
than the GPU ran them, each one keeping its buffers (LCD-1327).  A loop of
backward passes that accumulate did the same.
"""

import subprocess
import sys

import pytest

import lucid

pytestmark = [
    pytest.mark.skipif(not lucid.metal.is_available(), reason="needs Metal"),
    pytest.mark.requires_unsanitized_memory,
]

# In a process of its own: an earlier case's peak would raise the baseline.
_FOOTPRINT = """
import sys
import lucid, lucid.nn as nn
from lucid.test.unit.compile._footprint import footprint_mb


def recalibrate():
    layers = [nn.Conv2d(3, 48, 3, padding=1)]
    for _ in range(6):
        layers += [nn.Conv2d(48, 48, 3, padding=1), nn.BatchNorm2d(48)]
    model = nn.Sequential(*layers).to("metal")
    x = lucid.randn(8, 3, 48, 48, device="metal")

    def step():
        with lucid.no_grad():
            model(x)

    return step, 30


def accumulate(bias, named):
    model = nn.Sequential(
        nn.Linear(1024, 1024, bias=bias), nn.ReLU(), nn.Linear(1024, 1024, bias=bias)
    ).to("metal")
    x = lucid.randn(512, 1024, device="metal")
    inputs = list(model.parameters()) if named else None
    return lambda: (model(x) ** 2).mean().backward(inputs=inputs), 120


case = sys.argv[1]
if case == "batch norm":
    step, steps = recalibrate()
else:
    step, steps = accumulate(case != "no bias", case == "backward inputs")
before = peak = footprint_mb()
for i in range(steps):
    step()
    if i % 5 == 4:
        peak = max(peak, footprint_mb())
print(peak - before)
"""


@pytest.mark.parametrize(
    ("case", "limit"),
    [
        ("batch norm", 700.0),
        ("backward", 550.0),
        # Every held gradient is then a large array.
        ("no bias", 550.0),
        # The held gradients are scheduled from Python, as new objects.
        ("backward inputs", 550.0),
    ],
)
def test_unread_work_does_not_pile_up(case: str, limit: float) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _FOOTPRINT, case], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.split()[-1]) < limit, done.stdout
