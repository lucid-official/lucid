"""A detector's loss normalises by the batch's objects, not image by image (LCD-1224).

An object weighs the same however many others share its image, so a batch of unequal crowding
is not the mean of its images taken one at a time.
"""

from types import SimpleNamespace

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models.vision.efficientdet._model import EfficientDetForObjectDetection
from lucid.models.vision.yolo._v2 import YOLOV2Config, YOLOV2ForObjectDetection
from lucid.models.vision.yolo._v3 import YOLOV3Config, _yolov3_loss

_CELLS = [[0.0, 0.0, 16.0, 16.0], [32.0, 0.0, 48.0, 16.0], [0.0, 32.0, 16.0, 48.0]]


def _efficientdet_loss(logits: Tensor, deltas: Tensor, targets: list[dict[str, Tensor]]) -> float:
    stub = SimpleNamespace(
        _cfg=SimpleNamespace(
            num_classes=2,
            iou_fg_thresh=0.5,
            iou_bg_thresh=0.4,
            focal_alpha=0.25,
            focal_gamma=1.5,
            box_loss_weight=50.0,
        )
    )
    anchors = lucid.tensor(_CELLS)
    loss = EfficientDetForObjectDetection._compute_loss(stub, logits, deltas, anchors, targets)
    return float(loss.item())


def test_efficientdet_divides_by_the_positives_of_the_batch() -> None:
    lucid.manual_seed(0)
    logits, deltas = lucid.randn(2, 3, 2), lucid.randn(2, 3, 4)
    targets = [
        {"boxes": lucid.tensor(_CELLS[:1]), "labels": lucid.tensor([1])},
        {"boxes": lucid.tensor(_CELLS), "labels": lucid.tensor([1, 2, 1])},
    ]
    one = _efficientdet_loss(logits[:1], deltas[:1], targets[:1])
    three = _efficientdet_loss(logits[1:], deltas[1:], targets[1:])
    both = _efficientdet_loss(logits, deltas, targets)
    # Each single-image loss is its numerator over (positives + 1).
    assert both == pytest.approx((one * 2 + three * 4) / 5, rel=1e-5)


def test_efficientdet_batch_without_objects_is_scalar() -> None:
    empty = {"boxes": lucid.zeros((0, 4)), "labels": lucid.zeros((0,), dtype=lucid.int64)}
    value = _efficientdet_loss(lucid.zeros(2, 3, 2), lucid.zeros(2, 3, 4), [empty, empty])
    assert value > 0.0


def _boxes(rows: list[list[float]]) -> dict[str, Tensor]:
    return {"boxes": lucid.tensor(rows), "labels": lucid.tensor([0] * len(rows))}


def test_yolov2_localisation_divides_by_the_objects_of_the_batch() -> None:
    cfg = YOLOV2Config(num_classes=3)
    stub = type(
        "Stub",
        (),
        {
            name: getattr(YOLOV2ForObjectDetection, name)
            for name in ("_compute_loss", "_image_loss", "_decode_boxes")
        }
        | {"config": cfg},
    )()
    lucid.manual_seed(1)
    raw = lucid.randn(2, cfg.num_anchors * 8, 4, 4) * 0.3
    targets = [
        _boxes([[0.1, 0.1, 0.3, 0.3]]),
        _boxes([[0.5, 0.5, 0.9, 0.9], [0.1, 0.6, 0.2, 0.9], [0.6, 0.1, 0.8, 0.2]]),
    ]

    def grad(rows: slice) -> Tensor:
        x = raw[rows].detach()
        x.requires_grad_(True)
        stub._compute_loss(x, targets[rows], (128, 128)).backward()
        assert x.grad is not None
        return x.grad

    alone, batched = grad(slice(0, 1)), grad(slice(0, 2))
    # Channels 0-3 of every anchor are the box terms: one object among the
    # batch's four, against one of one.
    for anchor in range(cfg.num_anchors):
        box = slice(anchor * 8, anchor * 8 + 4)
        assert float((batched[0, box] - alone[0, box] / 4).abs().max().item()) < 1e-6
    assert float(alone[0].abs().max().item()) > 0.0


def test_yolov3_loss_of_a_repeated_image_is_the_images_loss() -> None:
    cfg = YOLOV3Config(num_classes=3)
    lucid.manual_seed(2)
    raws = [lucid.randn(1, 3 * 8, side, side) * 0.3 for side in (2, 4, 8)]
    target = _boxes([[4.0, 4.0, 30.0, 40.0]])
    one = float(_yolov3_loss(raws, [target], cfg).item())
    twice = float(_yolov3_loss([lucid.cat([r, r]) for r in raws], [target, target], cfg).item())
    assert twice == pytest.approx(one, rel=1e-5)
