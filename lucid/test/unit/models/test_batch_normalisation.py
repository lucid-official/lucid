"""A detector's loss normalises by the batch's objects, not image by image (LCD-1224).

An object weighs the same however many others share its image, so a batch of unequal crowding
is not the mean of its images taken one at a time.  Repeating one image must therefore leave
every detection and segmentation loss of the zoo unchanged.
"""

from types import SimpleNamespace

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models import create_model
from lucid.models._utils import _detection
from lucid.models.vision.mask2former import _model as m2f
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


_RESNET = {"backbone_layers": (1, 1, 1, 1), "fpn_out_channels": 32, "rpn_post_nms_top_n": 8}
_QUERY = {"n_head": 2, "num_decoder_layers": 1, "dim_feedforward": 32, "num_queries": 4}

# factory, image side, target kind, config overrides.  EfficientDet is not here:
# its normaliser is the batch's positives plus one, checked on its own below.
_REPEATED = [
    ("rcnn", 64, "proposals", {}),
    ("fast_rcnn", 64, "proposals", {}),
    ("faster_rcnn_resnet50_fpn", 64, "boxes1", {**_RESNET, "roi_representation_size": 32}),
    (
        "mask_rcnn_resnet50_fpn",
        64,
        "instances",
        {
            **_RESNET,
            "roi_representation": 32,
            "mask_hidden_channels": 16,
            "mask_num_convs": 1,
            "mask_predictor_hidden": 16,
        },
    ),
    ("yolo_tiny", 128, "unit", {}),
    ("yolo_v2", 64, "unit", {}),
    ("yolo_v3", 64, "boxes", {}),
    ("yolo_v3_tiny", 64, "boxes", {}),
    ("yolo_v4", 64, "boxes", {}),
    (
        "detr_resnet50",
        64,
        "unit",
        {"backbone_layers": (1, 1, 1, 1), "num_encoder_layers": 1, **_QUERY},
    ),
    (
        "maskformer_resnet50",
        64,
        "segments",
        {"backbone_layers": (1, 1, 1, 1), "fpn_out_channels": 32, **_QUERY},
    ),
    (
        "mask2former_swin_tiny",
        64,
        "segments",
        {
            "swin_depths": (1, 1, 1, 1),
            "swin_embed_dim": 24,
            "swin_num_heads": (1, 1, 1, 1),
            "mask_feature_size": 32,
            "encoder_feedforward_dim": 32,
            "d_model": 32,
            "num_encoder_layers": 1,
            "train_num_points": 64,
            **_QUERY,
        },
    ),
    ("fcn_resnet50", 64, "labels", {}),
    ("unet", 64, "labels", {"base_channels": 8, "depth": 2, "in_channels": 3}),
    ("attention_unet", 64, "labels", {"base_channels": 8, "depth": 2, "in_channels": 3}),
]


def _fix_random_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw the same for every image: RoI/anchor minibatches and mask points."""
    monkeypatch.setattr(_detection, "_sample_without_replacement", lambda pool, k: pool[:k])
    points = lucid.rand(64, 2)
    monkeypatch.setattr(m2f, "sample_point_coords", lambda n, **_: points)
    monkeypatch.setattr(
        m2f,
        "uncertain_point_coords",
        lambda logits, *_: lucid.stack([points] * int(logits.shape[0])),
    )


@pytest.mark.parametrize(
    ("factory", "side", "kind", "overrides"), _REPEATED, ids=[c[0] for c in _REPEATED]
)
def test_the_loss_of_a_repeated_image_is_the_images_loss(
    factory: str,
    side: int,
    kind: str,
    overrides: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fix_random_sampling(monkeypatch)
    lucid.manual_seed(0)
    model = create_model(factory, num_classes=3, **overrides).eval()
    image = lucid.randn(1, 3, side, side)
    box = [side * 0.25, side * 0.25, side * 0.75, side * 0.75]
    if kind == "unit":
        box = [0.25, 0.25, 0.75, 0.75]
    square = lucid.zeros(side, side)
    square[side // 4 : side // 2, side // 4 : side // 2] = 1.0
    label = lucid.tensor([1]).long()
    target: object = {"boxes": lucid.tensor([box]), "labels": label}
    if kind == "instances":
        target = {"boxes": lucid.tensor([box]), "labels": label, "masks": square[None]}
    if kind == "segments":
        target = {"labels": label, "masks": square[None]}

    def loss(copies: int) -> float:
        batch = lucid.cat([image] * copies)
        kwargs: dict[str, object] = {"targets": [target] * copies}
        if kind == "proposals":
            kwargs["proposals"] = [lucid.tensor([box, [0.0, 0.0, 16.0, 16.0]])] * copies
        if kind == "labels":
            kwargs["targets"] = lucid.stack([square.long()] * copies)
        value = model(batch, **kwargs).loss
        assert value is not None
        return float(value.item())

    assert loss(2) == pytest.approx(loss(1), rel=1e-4)


def test_efficientdet_repeated_image_keeps_only_the_plus_one() -> None:
    lucid.manual_seed(3)
    logits, deltas = lucid.randn(1, 3, 2), lucid.randn(1, 3, 4)
    target = {"boxes": lucid.tensor(_CELLS[:1]), "labels": lucid.tensor([1])}
    one = _efficientdet_loss(logits, deltas, [target])
    twice = _efficientdet_loss(
        lucid.cat([logits, logits]), lucid.cat([deltas, deltas]), [target, target]
    )
    # One positive per image: twice the numerator over 2 + 1 instead of 1 + 1.
    assert twice == pytest.approx(one * 4 / 3, rel=1e-5)


def test_efficientdet_box_term_is_per_coordinate_and_skips_zero_targets() -> None:
    target = {"boxes": lucid.tensor(_CELLS[:1]), "labels": lucid.tensor([1])}
    logits = lucid.zeros(1, 3, 2)
    exact = _efficientdet_loss(logits, lucid.zeros(1, 3, 4), [target])
    # The box is its anchor, so every regression target is zero and unsupervised.
    off = _efficientdet_loss(logits, lucid.ones(1, 3, 4), [target])
    assert off == pytest.approx(exact)
    # A shifted box supervises the two centre offsets alone.
    target = {"boxes": lucid.tensor([[1.6, 1.6, 17.6, 17.6]]), "labels": lucid.tensor([1])}
    moved = _efficientdet_loss(logits, lucid.zeros(1, 3, 4), [target])
    huber = 0.5 * 0.1**2  # |error| = 0.1 of the anchor side = delta
    assert moved - exact == pytest.approx(50.0 * 2 * huber / (2 * 4), rel=1e-4)
