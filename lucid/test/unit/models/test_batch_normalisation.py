"""A detector's loss normalises by the batch's objects, not image by image (LCD-1224).

An object weighs the same however many others share its image, so a batch of unequal crowding
is not the mean of its images taken one at a time.
"""

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models.vision.yolo._v3 import YOLOV3Config, _yolov3_loss

def _boxes(rows: list[list[float]]) -> dict[str, Tensor]:
    return {"boxes": lucid.tensor(rows), "labels": lucid.tensor([0] * len(rows))}


def test_yolov3_loss_of_a_repeated_image_is_the_images_loss() -> None:
    cfg = YOLOV3Config(num_classes=3)
    lucid.manual_seed(2)
    raws = [lucid.randn(1, 3 * 8, side, side) * 0.3 for side in (2, 4, 8)]
    target = _boxes([[4.0, 4.0, 30.0, 40.0]])
    one = float(_yolov3_loss(raws, [target], cfg).item())
    twice = float(_yolov3_loss([lucid.cat([r, r]) for r in raws], [target, target], cfg).item())
    assert twice == pytest.approx(one, rel=1e-5)
