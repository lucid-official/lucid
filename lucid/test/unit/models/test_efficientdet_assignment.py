"""EfficientDet's training targets follow the reference's anchor matching.

Thresholds 0.5 / 0.5 and a forced match for every object that replaces the
anchor's threshold match (``argmax_matcher.py`` of the released code).
"""

import pytest

import lucid
from lucid.models import create_model
from lucid.models._utils._detection import box_iou, encode_boxes
from lucid.models.vision.efficientdet import EfficientDetConfig, EfficientDetForObjectDetection
from lucid.models.vision.efficientdet import _model as effdet


def _match(
    anchors: list[list[float]], objects: list[list[float]], bg: float | None = None
) -> list[int]:
    cfg = EfficientDetConfig()
    iou = box_iou(lucid.tensor(anchors), lucid.tensor(objects))
    return effdet._match_anchors(iou, cfg.iou_fg_thresh, cfg.iou_bg_thresh if bg is None else bg)


def test_the_default_thresholds_are_the_reference_ones() -> None:
    cfg = EfficientDetConfig()
    assert (cfg.iou_fg_thresh, cfg.iou_bg_thresh) == (0.5, 0.5)


def test_a_forced_match_replaces_the_anchors_earlier_object() -> None:
    anchors = [[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 100.0, 80.0]]
    objects = [[0.0, 0.0, 100.0, 80.0], [0.0, 40.0, 100.0, 100.0]]
    # Anchor 0 overlaps object 0 by 0.8, and is object 1's best anchor.
    assert _match(anchors, objects) == [1, 0]


def test_the_lowest_row_keeps_an_anchor_several_objects_force() -> None:
    anchors = [[0.0, 0.0, 10.0, 10.0], [500.0, 500.0, 510.0, 510.0]]
    objects = [[0.0, 0.0, 10.0, 4.0], [0.0, 0.0, 10.0, 3.0]]
    assert _match(anchors, objects) == [0, effdet._BACKGROUND]
    assert _match(anchors, objects[::-1]) == [0, effdet._BACKGROUND]


def test_an_object_overlapping_nothing_takes_the_first_anchor() -> None:
    anchors = [[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]
    objects = [[20.0, 20.0, 30.0, 30.0], [100.0, 100.0, 110.0, 110.0]]
    assert _match(anchors, objects) == [1, 0]


@pytest.mark.parametrize("bg, name", [(None, "_BACKGROUND"), (0.4, "_IGNORED")])
def test_the_band_below_half_is_ignored_only_when_asked(bg: float | None, name: str) -> None:
    # IoU 1.0 and 0.45 with the one object.
    anchors = [[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 100.0, 45.0]]
    assert _match(anchors, [[0.0, 0.0, 100.0, 100.0]], bg) == [0, getattr(effdet, name)]


@pytest.fixture(scope="module")
def model() -> EfficientDetForObjectDetection:
    net = create_model("efficientdet_d0", num_classes=2)
    assert isinstance(net, EfficientDetForObjectDetection)
    return net


def test_an_overridden_anchor_trains_only_the_object_that_forced_it(
    model: EfficientDetForObjectDetection,
) -> None:
    anchors = lucid.tensor([[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 100.0, 80.0]])
    boxes = lucid.tensor([[0.0, 0.0, 100.0, 80.0], [0.0, 40.0, 100.0, 100.0]])
    target = {"boxes": boxes, "labels": lucid.tensor([1, 2])}
    # A head that already predicts anchor 0 -> object 1, anchor 1 -> object 0.
    logits = lucid.tensor([[[-20.0, 20.0], [20.0, -20.0]]])
    deltas = encode_boxes(boxes[lucid.tensor([1, 0])], anchors).unsqueeze(0)
    loss = model._compute_loss(logits, deltas, anchors, [target])
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_an_anchor_below_half_overlap_is_trained_as_background(
    model: EfficientDetForObjectDetection,
) -> None:
    anchors = lucid.tensor([[0.0, 0.0, 100.0, 100.0], [0.0, 0.0, 100.0, 45.0]])
    target = {"boxes": lucid.tensor([[0.0, 0.0, 100.0, 100.0]]), "labels": lucid.tensor([1])}
    deltas = lucid.zeros(1, 2, 4)

    def loss(second: float) -> float:
        logits = lucid.tensor([[[0.0, 0.0], [second, second]]])
        return float(model._compute_loss(logits, deltas, anchors, [target]).item())

    assert loss(3.0) > loss(-3.0)
