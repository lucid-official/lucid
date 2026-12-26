"""Parity of the Mask R-CNN mask targets with the reference's (LCD-1277).

The reference crops each ground-truth mask with its adaptive sampling ratio and
no half-pixel offset.
"""

import random
from typing import Any

import pytest

import lucid
from lucid.models._utils._detection import project_masks_on_boxes
from lucid.test._fixtures.ref_framework import require_ref_vision

_SIDE = 96


def _boxes(seed: int) -> list[list[float]]:
    """Boxes from smaller than a bin to the whole image, some off the edge."""
    rng = random.Random(seed)
    out = [[0.0, 0.0, float(_SIDE), float(_SIDE)], [3.0, 5.0, 9.0, 8.0]]
    for _ in range(8):
        x, y = rng.uniform(-4.0, _SIDE - 8.0), rng.uniform(-4.0, _SIDE - 8.0)
        out.append([x, y, x + rng.uniform(1.0, _SIDE), y + rng.uniform(1.0, _SIDE)])
    return out


@pytest.mark.parity
@pytest.mark.parametrize("size", [7, 14, 28])
@pytest.mark.parametrize("seed", [0, 1])
def test_mask_targets_match_the_reference(ref: Any, seed: int, size: int) -> None:
    roi_heads = require_ref_vision().models.detection.roi_heads
    rng = random.Random(100 + seed)
    stripes = [[1.0 if c % 4 == 0 else 0.0 for c in range(_SIDE)] for _ in range(_SIDE)]
    noise = [[float(rng.random() < 0.4) for _ in range(_SIDE)] for _ in range(_SIDE)]
    boxes = _boxes(seed)
    matched = [i % 2 for i in range(len(boxes))]

    got = project_masks_on_boxes(
        lucid.tensor([stripes, noise]),
        lucid.tensor(boxes),
        lucid.tensor(matched),
        size,
        lucid.float32,
    )
    want = roi_heads.project_masks_on_boxes(
        ref.tensor([stripes, noise]), ref.tensor(boxes), ref.tensor(matched), size
    )
    difference = max(
        abs(a - b) for a, b in zip(got.reshape(-1).tolist(), want.reshape(-1).tolist(), strict=True)
    )
    assert difference < 1e-5
