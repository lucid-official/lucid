"""Detection in float16 and bfloat16 agrees with float32 on large objects (LCD-1258).

An area passes float16's 65504 at about 256 x 256 px, and bfloat16 holds a
300 px coordinate to two pixels.  Matching, losses and postprocessing that
compute box arithmetic in the predictions' dtype are wrong from there on.
The inputs here are 640 px with one large and one small object; the YOLO
networks have no width override, so their losses are driven from a
synthetic head output instead of a backbone.
"""

import gc
import math
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.models import create_model
from lucid.models._output import ObjectDetectionOutput
from lucid.models._utils import _detection
from lucid.models._utils._detection import (
    AnchorGenerator,
    Matcher,
    _ReferenceAnchorGenerator,
    _fpn_level_for_boxes,
    _label_proposals,
    assign_anchors_to_targets,
    box_area,
    box_iou,
    decode_boxes,
    encode_boxes,
    generalized_box_iou,
    maskrcnn_loss,
    nms,
    project_masks_on_boxes,
    roi_align,
)
from lucid.models._utils._mask_paste import paste_masks_in_image
from lucid.models._utils._segmentation import pairwise_dice, pairwise_sigmoid_ce
from lucid.models.vision.rcnn import _model as rcnn_model
from lucid.models.vision.yolo import _v1, _v2, _v3
from lucid.models.vision.yolo._v3 import _ignore_mask, _yolov3_loss
from lucid.models.vision.yolo._v4 import _yolov4_loss

_DEVICES = ["cpu"] + (["metal"] if lucid.metal.is_available() else [])
_HALVES = [lucid.float16, lucid.bfloat16]
_SIDE = 640
_LARGE = [64.0, 64.0, 576.0, 576.0]
_SMALL = [20.0, 20.0, 52.0, 52.0]
# R-CNN keeps its full trunk, so it runs at 384 px (the large box is still
# 307 px).  Fast R-CNN's full trunk takes gigabytes to train at either size, so
# its matching and loss are driven from a synthetic head output, like YOLO's.
_SIDES = {"rcnn": 384}


def _release() -> None:
    """Free the previous model and the Metal buffers it left in the cache."""
    gc.collect()
    if lucid.metal.is_available():
        lucid.metal.empty_cache()


def _ids(dtype: lucid.dtype) -> str:
    return str(dtype).split(".")[-1]


@pytest.fixture(params=_DEVICES)
def device(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(params=_HALVES, ids=_ids)
def half(request: pytest.FixtureRequest) -> lucid.dtype:
    dtype: lucid.dtype = request.param
    return dtype


def _pairs(size: float, device: str) -> Tensor:
    """A box and the same box moved two pixels, ``size`` wide."""
    return lucid.tensor([[0.0, 0.0, size, size], [4.0, 4.0, size + 4.0, size + 4.0]], device=device)


# -- the box helpers -----------------------------------------------------------


@pytest.mark.parametrize("size", [100.0, 300.0, 1000.0])
def test_box_operators_match_float32(size: float, half: lucid.dtype, device: str) -> None:
    boxes = _pairs(size, device)
    narrow = boxes.to(half)
    assert box_area(narrow).dtype == lucid.float32
    # The reference's operators also round the coordinates to the half dtype
    # first, so the float32 value to agree with is that of the rounded boxes.
    wide = narrow.to(lucid.float32)
    for op in (box_iou, generalized_box_iou):
        result = op(narrow, narrow)
        assert result.dtype == lucid.float32
        assert result.tolist() == op(wide, wide).tolist()
    scores = lucid.tensor([0.9, 0.8], device=device)
    assert nms(narrow, scores, 0.5).tolist() == nms(wide, scores, 0.5).tolist() == [0]


@pytest.mark.parametrize("dtype", [lucid.int8, lucid.int16], ids=_ids)
def test_narrow_integer_boxes_are_widened(dtype: lucid.dtype) -> None:
    side = 100 if dtype == lucid.int8 else 300
    boxes = lucid.tensor([[0, 0, side, side]]).to(dtype)
    assert box_area(boxes).dtype == lucid.int32
    assert box_area(boxes).tolist() == [side * side]


@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float64], ids=_ids)
def test_wide_boxes_keep_their_dtype(dtype: lucid.dtype) -> None:
    boxes = _pairs(300.0, "cpu").to(dtype)
    assert box_area(boxes).dtype == dtype
    assert box_iou(boxes, boxes).dtype == dtype
    assert decode_boxes(encode_boxes(boxes, boxes), boxes).dtype == dtype


def test_fpn_levels_and_proposal_labels(half: lucid.dtype, device: str) -> None:
    sizes = (200.0, 300.0, 400.0, 500.0)
    boxes = lucid.tensor([[0.0, 0.0, s, s] for s in sizes], device=device).to(half)
    assert _fpn_level_for_boxes(boxes, 2, 5, 224, 4).tolist() == [1, 2, 2, 3]

    gt = lucid.tensor([[100.0, 100.0, 500.0, 500.0]], device=device)
    _, labels = _label_proposals(
        gt.to(half), gt, lucid.tensor([2], device=device), Matcher(0.5, 0.5)
    )
    assert labels.tolist() == [2]


def test_box_coding_is_computed_wide(half: lucid.dtype, device: str) -> None:
    anchors = _pairs(600.0, device)
    target = anchors + 8.0
    narrow = encode_boxes(target.to(half), anchors.to(half))
    assert narrow.dtype == half
    assert lucid.allclose(
        narrow.to(lucid.float32),
        encode_boxes(target.to(half).float(), anchors.to(half).float()),
        atol=1e-2,
    )
    # A half prediction against a float32 target stays float32, as before.
    assert encode_boxes(target, anchors.to(half)).dtype == lucid.float32
    decoded = decode_boxes(lucid.zeros(2, 4, device=device).to(half), anchors)
    assert decoded.dtype == lucid.float32
    assert lucid.allclose(decoded, anchors)


@pytest.mark.parametrize("kind", ["grid", "reference"])
def test_anchors_under_half_features_match_as_float32(kind: str, half: lucid.dtype) -> None:
    sizes = ((64,), (512,))
    ratios = ((0.5, 1.0, 2.0),) * 2
    gt = lucid.tensor([_LARGE, _SMALL, [300.0, 37.0, 611.0, 633.0]])

    def anchors(dtype: lucid.dtype) -> Tensor:
        feats = [lucid.zeros((1, 1, _SIDE // s, _SIDE // s), dtype=dtype) for s in (8, 64)]
        if kind == "grid":
            levels = AnchorGenerator(sizes, ratios)(feats, (_SIDE, _SIDE), [(8, 8), (64, 64)])
        else:
            levels = _ReferenceAnchorGenerator(sizes, ratios)(feats, [8, 64])
        return lucid.cat(levels, dim=0)

    narrow, wide = anchors(half), anchors(lucid.float32)
    assert narrow.dtype == lucid.float32
    assert bool((narrow == wide).all().item())
    matcher = Matcher(0.7, 0.3, allow_low_quality_matches=True)
    a, _ = assign_anchors_to_targets(narrow, gt, matcher, (_SIDE, _SIDE))
    b, _ = assign_anchors_to_targets(wide, gt, matcher, (_SIDE, _SIDE))
    assert a.tolist() == b.tolist()


def test_roi_align_and_mask_paste_scale_half_boxes_wide(half: lucid.dtype, device: str) -> None:
    lucid.manual_seed(0)
    feature = lucid.randn(1, 2, 64, 64, device=device)
    box = lucid.tensor([[1026.0, 1028.0, 1540.0, 1542.0]], device=device).to(half)
    wide = box.to(lucid.float32)
    assert lucid.allclose(
        roi_align(feature, [box], 7, spatial_scale=1.0 / 32.0),
        roi_align(feature, [wide], 7, spatial_scale=1.0 / 32.0),
    )
    masks = lucid.ones(1, 1, 28, 28, device=device)
    a = paste_masks_in_image(masks, box, (1600, 1600))
    b = paste_masks_in_image(masks, wide, (1600, 1600))
    assert bool((a == b).all().item())


@pytest.mark.parametrize("autocast", [False, True], ids=["half", "autocast"])
def test_mask_costs_do_not_overflow(autocast: bool, device: str) -> None:
    logits = lucid.full((2, 12544), -10.0, device=device)
    masks = lucid.ones(2, 12544, device=device)
    with lucid.amp.autocast(device, enabled=autocast, dtype=lucid.float16):
        narrow = logits if autocast else logits.half()
        ce = pairwise_sigmoid_ce(narrow.half(), masks)
        dice = pairwise_dice(narrow.half(), masks)
    assert lucid.allclose(ce.float(), pairwise_sigmoid_ce(logits, masks), rtol=1e-2)
    assert lucid.allclose(dice.float(), pairwise_dice(logits, masks), atol=1e-2)


def test_yolo_ignore_mask_sees_large_overlaps(half: lucid.dtype, device: str) -> None:
    pred = lucid.tensor([_LARGE, _SMALL, [0.0, 0.0, 8.0, 8.0]], device=device).to(half)
    gt = lucid.tensor([_LARGE], device=device)
    assert _ignore_mask(pred, gt, 0.5).tolist() == [1.0, 0.0, 0.0]


# -- the families --------------------------------------------------------------

_RCNN = {
    "backbone_layers": (1, 1, 1, 1),
    "fpn_out_channels": 16,
    "rpn_pre_nms_top_n": 100,
    "rpn_pre_nms_top_n_train": 100,
    "rpn_post_nms_top_n": 32,
    "rpn_post_nms_top_n_train": 32,
}
_DETECTORS: dict[str, dict[str, object]] = {
    "rcnn": {},
    "faster_rcnn_resnet50_fpn": {**_RCNN, "roi_representation_size": 32},
    "mask_rcnn_resnet50_fpn": {
        **_RCNN,
        "roi_representation": 32,
        "mask_hidden_channels": 8,
        "mask_num_convs": 1,
        "mask_predictor_hidden": 8,
    },
    "efficientdet_d0": {
        "image_size": _SIDE,
        "fpn_channels": 16,
        "fpn_repeats": 1,
        "head_repeats": 1,
    },
    "detr_resnet50": {
        "backbone_layers": (1, 1, 1, 1),
        "n_head": 2,
        "num_encoder_layers": 1,
        "num_decoder_layers": 1,
        "dim_feedforward": 32,
        "num_queries": 4,
    },
    "maskformer_resnet50": {
        "backbone_layers": (1, 1, 1, 1),
        "n_head": 2,
        "num_decoder_layers": 1,
        "dim_feedforward": 32,
        "num_queries": 4,
        "fpn_out_channels": 32,
    },
}
# The dtype the loss of a half run comes back in, per mode: half weights
# without autocast, and float16 / bfloat16 autocast.
_F32 = (lucid.float32, lucid.float32, lucid.float32, lucid.float32)
_HALF = (lucid.float16, lucid.bfloat16, lucid.float32, lucid.float32)
_LOSS_DTYPES: dict[str, tuple[lucid.dtype, ...]] = {
    "rcnn": _F32,
    "faster_rcnn_resnet50_fpn": _F32,
    "mask_rcnn_resnet50_fpn": _F32,
    "efficientdet_d0": _HALF,
    "detr_resnet50": _F32,
    "maskformer_resnet50": _HALF,
}


def _targets(name: str, device: str) -> dict[str, Tensor]:
    first = 0 if name.startswith(("detr", "maskformer")) else 1
    target = {"labels": lucid.tensor([first, first + 1], device=device).long()}
    side = _SIDES.get(name, _SIDE)
    masks = lucid.zeros(2, side, side, device=device)
    masks[0, 64:576, 64:576] = 1.0
    masks[1, 20:52, 20:52] = 1.0
    if name.startswith(("mask_rcnn", "maskformer")):
        target["masks"] = masks
    if not name.startswith("maskformer"):
        scale = 1.0 / _SIDE if name.startswith("detr") else side / _SIDE
        target["boxes"] = lucid.tensor([_LARGE, _SMALL], device=device) * scale
    return target


def _proposals(name: str, device: str) -> dict[str, list[Tensor]]:
    if name != "rcnn":
        return {}
    boxes = [_LARGE, [70.0, 60.0, 580.0, 570.0], _SMALL, [300.0, 300.0, 620.0, 620.0]]
    scale = _SIDES[name] / _SIDE
    return {"proposals": [lucid.tensor(boxes, device=device) * scale]}


@pytest.fixture(scope="module")
def references() -> dict[str, float]:
    """Each family's float32 loss, computed once."""
    return {}


def _loss(name: str, mode: str, dtype: lucid.dtype, device: str) -> Tensor:
    """One training step; ``all-half`` casts the targets as well as the model."""
    _release()
    lucid.manual_seed(0)
    model = create_model(name, num_classes=3, **_DETECTORS[name]).to(device).train()
    lucid.manual_seed(1)
    side = _SIDES.get(name, _SIDE)
    x = lucid.randn(1, 3, side, side, device=device)
    target = _targets(name, device)
    if mode in ("half", "all-half"):
        model.to(dtype)
        x = x.to(dtype)
    if mode == "all-half":
        target = {k: v.to(dtype) if v.is_floating_point() else v for k, v in target.items()}
    lucid.manual_seed(2)
    with lucid.amp.autocast(device, enabled=mode == "autocast", dtype=dtype):
        out = model(x, targets=[target], **_proposals(name, device))
    loss: Tensor = out.loss
    scaler = lucid.amp.GradScaler(enabled=mode == "autocast", init_scale=1.0)
    scaler.scale(loss).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(bool(lucid.isfinite(g).all().item()) for g in grads)
    return loss


@pytest.mark.parametrize("name", list(_DETECTORS))
@pytest.mark.parametrize("mode", ["half", "autocast"])
def test_half_training_losses_match_float32(
    name: str, mode: str, half: lucid.dtype, references: dict[str, float]
) -> None:
    device = _DEVICES[-1]
    if name not in references:
        references[name] = _loss(name, "full", lucid.float32, device).item()
    loss = _loss(name, mode, half, device)
    index = 2 * (mode == "autocast") + _HALVES.index(half)
    assert loss.dtype == _LOSS_DTYPES[name][index]
    assert loss.item() == pytest.approx(references[name], rel=2e-2)


@pytest.mark.parametrize(
    "name", ["rcnn", "faster_rcnn_resnet50_fpn", "mask_rcnn_resnet50_fpn", "detr_resnet50"]
)
def test_half_targets_leave_the_loss_in_half(name: str, half: lucid.dtype) -> None:
    device = _DEVICES[-1]
    loss = _loss(name, "all-half", half, device)
    assert loss.dtype == half
    assert math.isfinite(loss.item())


@pytest.mark.parametrize("mode", ["half", "autocast"])
def test_fast_rcnn_head_loss_matches_float32(mode: str, half: lucid.dtype) -> None:
    device = _DEVICES[-1]
    _release()
    model = create_model("fast_rcnn", num_classes=3)
    lucid.manual_seed(1)
    logits = lucid.randn(4, 4, device=device) * 0.25
    deltas = lucid.randn(4, 12, device=device) * 0.25
    boxes = [_LARGE, [70.0, 60.0, 580.0, 570.0], _SMALL, [300.0, 300.0, 620.0, 620.0]]
    proposals = lucid.tensor(boxes, device=device)
    target = _targets("fast_rcnn", device)
    lucid.manual_seed(2)
    reference = model._compute_loss([proposals], logits, deltas, [target]).item()

    lucid.manual_seed(2)
    with lucid.amp.autocast(device, enabled=mode == "autocast", dtype=half):
        loss = model._compute_loss([proposals.to(half)], logits.to(half), deltas.to(half), [target])
    assert loss.item() == pytest.approx(reference, rel=2e-2)


def _duplicates(name: str, dtype: lucid.dtype, device: str) -> ObjectDetectionOutput:
    """Two large, nearly identical detections of one class."""
    boxes = lucid.tensor(
        [[100.0, 100.0, 500.0, 500.0], [102.0, 102.0, 502.0, 502.0]], device=device
    ).to(dtype)
    # R-CNN and Fast R-CNN count foreground classes, Faster R-CNN counts the
    # background column too.
    columns = 4 if name in ("rcnn", "fast_rcnn") else 3
    rows = [[0.0, peak] + [0.0] * (columns - 2) for peak in (5.0, 4.0)]
    logits = lucid.tensor(rows, device=device).to(dtype)
    if name.startswith(("efficientdet", "yolo")):
        logits = logits * 4.0 - 10.0
        return ObjectDetectionOutput(logits=logits[None], pred_boxes=boxes[None], objectness=None)
    per_class = lucid.stack([boxes] * 3, dim=1)
    return ObjectDetectionOutput(logits=logits, pred_boxes=per_class, proposals=(boxes,))


@pytest.mark.parametrize(
    "name", ["rcnn", "fast_rcnn", "faster_rcnn_resnet50_fpn", "efficientdet_d0", "yolo_v3_tiny"]
)
def test_large_duplicates_are_suppressed(name: str, half: lucid.dtype, device: str) -> None:
    _release()
    model = create_model(name, num_classes=3, **_DETECTORS.get(name, {})).to(device)
    output = _duplicates(name, half, device)
    if name.startswith(("rcnn", "fast_rcnn")):
        result = model.postprocess(output, [output.proposals[0].float()])
    elif name.startswith("yolo"):
        result = model.postprocess(output, [(_SIDE, _SIDE)])
    else:
        result = model.postprocess(output)
    assert int(result[0]["boxes"].shape[0]) == 1


@pytest.fixture(scope="module")
def yolo() -> Iterator[Callable[[str], nn.Module]]:
    built: dict[str, nn.Module] = {}

    def build(name: str) -> nn.Module:
        if name not in built:
            built.clear()
            lucid.manual_seed(0)
            built[name] = create_model(name, num_classes=3)
        return built[name]

    yield build
    built.clear()


def _head_loss(
    name: str, model: nn.Module, raw: list[Tensor], targets: list[dict[str, Tensor]]
) -> Tensor:
    config = model.config
    if name == "yolo_tiny":
        loss = model._compute_loss(raw[0], targets, (_SIDE, _SIDE))
    elif name == "yolo_v2":
        loss = model._compute_loss(raw[0], targets, (_SIDE, _SIDE))
    elif name == "yolo_v4":
        loss = _yolov4_loss(raw, targets, config)
    else:
        loss = _yolov3_loss(raw, targets, config)
    return loss


def _head_shapes(name: str) -> list[tuple[int, ...]]:
    channels = 3 * (5 + 3)
    if name == "yolo_tiny":
        return [(1, 7, 7, 2 * 5 + 3)]
    if name == "yolo_v2":
        return [(1, 5 * 8, _SIDE // 32, _SIDE // 32)]
    strides = (32, 16) if name == "yolo_v3_tiny" else (32, 16, 8)
    return [(1, channels, _SIDE // s, _SIDE // s) for s in strides]


@pytest.mark.parametrize("name", ["yolo_tiny", "yolo_v2", "yolo_v3", "yolo_v3_tiny", "yolo_v4"])
@pytest.mark.parametrize("mode", ["half", "autocast"])
def test_yolo_losses_match_float32(
    name: str, mode: str, half: lucid.dtype, yolo: Callable[[str], nn.Module]
) -> None:
    device = _DEVICES[-1]
    model = yolo(name)
    lucid.manual_seed(1)
    base = [lucid.randn(*shape, device=device) * 0.25 for shape in _head_shapes(name)]
    # YOLOv1 and v2 take boxes in [0, 1], the later two in pixels.
    scale = 1.0 / _SIDE if name in ("yolo_tiny", "yolo_v2") else 1.0
    targets = [
        {
            "boxes": lucid.tensor([_LARGE, _SMALL], device=device) * scale,
            "labels": lucid.tensor([0, 1], device=device).long(),
        }
    ]
    reference = _head_loss(name, model, base, targets).item()

    raw = [r.to(half).requires_grad_(True) for r in base]
    with lucid.amp.autocast(device, enabled=mode == "autocast", dtype=half):
        loss = _head_loss(name, model, raw, targets)
    assert math.isfinite(loss.item())
    assert loss.item() == pytest.approx(reference, rel=2e-2)
    loss.sum().backward()
    for tensor in raw:
        assert tensor.grad is not None and tensor.grad.dtype == half
        assert bool(lucid.isfinite(tensor.grad).all().item())


# -- the targets themselves ----------------------------------------------------


def _record(
    monkeypatch: pytest.MonkeyPatch, owner: ModuleType | type, name: str, into: list[Tensor]
) -> None:
    """Keep every tensor ``owner.name`` answers, without changing the answer."""
    original: Callable[..., Any] = getattr(owner, name)

    def spy(*args: Any, **kwargs: Any) -> Any:
        out = original(*args, **kwargs)
        for part in out if isinstance(out, tuple) else (out,):
            into.append(part.detach().to("cpu"))
        return out

    monkeypatch.setattr(owner, name, spy)


def _planted(name: str, device: str) -> list[Tensor]:
    """Head outputs whose boxes overlap the large object strongly."""
    lucid.manual_seed(3)
    raw = [lucid.randn(*shape, device=device) * 0.25 for shape in _head_shapes(name)]
    if name == "yolo_tiny":
        # v1 predicts sqrt(w), sqrt(h): aim both boxes of every cell at 512 px.
        for slot in (2, 3, 7, 8):
            raw[0][..., slot] = 0.894 + 0.02 * lucid.rand(1, 7, 7, device=device)
    return raw


@pytest.mark.parametrize("name", ["yolo_tiny", "yolo_v2", "yolo_v3", "yolo_v3_tiny", "yolo_v4"])
def test_yolo_targets_are_those_of_float32(
    name: str, half: lucid.dtype, yolo: Callable[[str], nn.Module], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Responsible predictors, positives and ignore masks all come from these IoUs."""
    device = _DEVICES[-1]
    model = yolo(name)
    module = {"yolo_tiny": _v1, "yolo_v2": _v2}.get(name, _v3)
    scale = 1.0 / _SIDE if name in ("yolo_tiny", "yolo_v2") else 1.0
    targets = [
        {
            "boxes": lucid.tensor([_LARGE, _SMALL], device=device) * scale,
            "labels": lucid.tensor([0, 1], device=device).long(),
        }
    ]
    ious: list[Tensor] = []
    _record(monkeypatch, module, "box_iou", ious)

    # The same rounded head output, in float32 and then as it is.
    raw = [r.to(half) for r in _planted(name, device)]
    _head_loss(name, model, [r.float() for r in raw], targets)
    wide = list(ious)
    ious.clear()
    _head_loss(name, model, raw, targets)

    assert wide and len(ious) == len(wide)
    assert max(float(w.max().item()) for w in wide) > 0.5
    for got, want in zip(ious, wide):
        assert float((got - want).abs().max().item()) < 1e-6
        assert bool(((got > 0.5) == (want > 0.5)).all().item())


@pytest.mark.parametrize(
    "name", ["rcnn", "faster_rcnn_resnet50_fpn", "mask_rcnn_resnet50_fpn", "efficientdet_d0"]
)
def test_labels_and_sampled_counts_are_those_of_float32(
    name: str, half: lucid.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anchor or proposal overlaps, the labels they give and the counts drawn."""
    device = _DEVICES[-1]
    ious: list[Tensor] = []
    labels: list[Tensor] = []
    sampled: list[Tensor] = []
    if name == "rcnn":
        _record(monkeypatch, rcnn_model, "box_iou", ious)
    else:
        _record(monkeypatch, _detection, "box_iou", ious)
    if name.endswith("fpn"):
        # The anchor stage: its boxes do not depend on the network's answers.
        _record(monkeypatch, _detection, "assign_anchors_to_targets", labels)
        sample = _detection.BalancedPositiveNegativeSampler.__call__

        def count(self: Any, flags: Tensor) -> tuple[Tensor, Tensor]:
            pos, neg = sample(self, flags)
            if int(flags.shape[0]) > 1000:  # anchors; the RoI stage samples few
                sampled.append(lucid.tensor([int(pos.shape[0]), int(neg.shape[0])]))
            return pos, neg

        monkeypatch.setattr(_detection.BalancedPositiveNegativeSampler, "__call__", count)

    def targets_of(mode: str, dtype: lucid.dtype) -> list[Tensor]:
        for seen in (ious, labels, sampled):
            seen.clear()
        _loss(name, mode, dtype, device)
        if name == "rcnn":
            return list(ious)
        # The two objects against every anchor; NMS pairs network outputs.
        anchors = next(t for t in ious if 2 in t.shape and int(t.numel()) > 1000)
        if name.endswith("fpn"):
            assert labels and sampled
            return [anchors, labels[0], sampled[0]]
        return [anchors]

    wide = targets_of("full", lucid.float32)
    got = targets_of("half", half)
    assert wide and len(got) == len(wide)
    for a, b in zip(got, wide):
        assert a.shape == b.shape
        if a.is_floating_point():
            assert float((a - b).abs().max().item()) < 1e-6
            assert bool(((a > 0.5) == (b > 0.5)).all().item())
        else:
            assert bool((a == b).all().item())


@pytest.mark.parametrize("empty_at", [0, 1], ids=["empty-first", "empty-second"])
@pytest.mark.parametrize(
    "name", ["faster_rcnn_resnet50_fpn", "mask_rcnn_resnet50_fpn", "fast_rcnn"]
)
def test_an_image_without_objects_does_not_widen_a_half_loss(
    name: str, empty_at: int, half: lucid.dtype
) -> None:
    """``zeros(0, 4)`` is float32 by default, in whatever place of the batch it stands."""
    device = _DEVICES[-1]
    _release()
    lucid.manual_seed(0)
    config = _DETECTORS.get(name, {})
    model = create_model(name, num_classes=3, **config).to(device).to(half).train()
    side = 256
    boxes = lucid.tensor([[8.0, 8.0, 40.0, 40.0]], device=device)
    objects = {"boxes": boxes.to(half), "labels": lucid.tensor([1], device=device).long()}
    nothing = {
        "boxes": lucid.zeros(0, 4, device=device),
        "labels": lucid.zeros(0, device=device).long(),
    }
    if name.startswith("mask"):
        objects["masks"] = lucid.ones(1, side, side, device=device, dtype=half)
        nothing["masks"] = lucid.zeros(0, side, side, device=device)
    targets = [nothing, objects] if empty_at == 0 else [objects, nothing]
    x = lucid.randn(2, 3, side, side, device=device).to(half)
    given = {"proposals": [boxes, boxes]} if name == "fast_rcnn" else {}
    loss: Tensor = model(x, targets=targets, **given).loss
    assert loss.dtype == half
    assert math.isfinite(loss.item())


@pytest.mark.parametrize("masks", [lucid.float32, lucid.int64, lucid.bool_], ids=str)
def test_a_half_mask_head_gets_half_targets(masks: lucid.dtype, half: lucid.dtype) -> None:
    """The masks' own dtype does not decide the loss's."""
    truth = lucid.ones(1, 32, 32).to(masks)
    box = lucid.tensor([[2.0, 2.0, 20.0, 20.0]])
    target = project_masks_on_boxes(truth, box, lucid.tensor([0]), 14, half)
    assert target.dtype == half
    logits = lucid.zeros(1, 3, 14, 14, dtype=half)
    assert maskrcnn_loss(logits, lucid.tensor([1]).long(), target).dtype == half


@pytest.mark.parametrize("given", [lucid.int32, lucid.int64], ids=str)
@pytest.mark.parametrize("name", ["faster_rcnn_resnet50_fpn", "fast_rcnn"])
def test_integer_proposals_decode_like_float_ones(
    name: str, given: lucid.dtype, half: lucid.dtype
) -> None:
    device = _DEVICES[-1]
    _release()
    lucid.manual_seed(0)
    model = create_model(name, num_classes=3, **_DETECTORS.get(name, {})).to(device).to(half).eval()
    side = 256
    x = lucid.randn(1, 3, side, side, device=device).to(half)
    box = lucid.tensor([[8.0, 8.0, 41.0, 41.0]], device=device)
    with lucid.no_grad():
        want = model(x, proposals=[box]).pred_boxes
        got = model(x, proposals=[box.to(given)]).pred_boxes
    assert got.dtype == want.dtype == lucid.float32
    assert lucid.equal(got, want)
