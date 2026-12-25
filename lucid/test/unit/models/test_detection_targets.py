"""Every detector refuses a target it would train on wrongly (LCD-1201), and
trains through an image with no objects (LCD-1202).

The families number their classes differently: the R-CNNs and EfficientDet
from 1, DETR, YOLO and the mask formers from 0.
"""

import dataclasses
import math
from collections.abc import Iterator

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model

_RESNET = {"backbone_layers": (1, 1, 1, 1), "fpn_out_channels": 32, "rpn_post_nms_top_n": 8}


@dataclasses.dataclass(frozen=True)
class _Case:
    """One detector: how to build it, and what its targets look like."""

    factory: str
    first: int
    last: int
    side: int = 64
    overrides: dict[str, object] = dataclasses.field(default_factory=dict)
    kind: str = "boxes"  # "boxes", "segments" or "class-map"
    normalised: bool = False
    proposals: bool = False
    masks: bool = False


_CASES = [
    _Case("rcnn", 1, 3, proposals=True),
    _Case("fast_rcnn", 1, 3, proposals=True),
    _Case(
        "faster_rcnn_resnet50_fpn",
        1,
        2,
        overrides={**_RESNET, "roi_representation_size": 32},
    ),
    _Case(
        "mask_rcnn_resnet50_fpn",
        1,
        2,
        masks=True,
        overrides={
            **_RESNET,
            "roi_representation": 32,
            "mask_hidden_channels": 16,
            "mask_num_convs": 1,
            "mask_predictor_hidden": 16,
        },
    ),
    _Case(
        "efficientdet_d0",
        1,
        3,
        side=256,
        overrides={"image_size": 256, "fpn_channels": 16, "fpn_repeats": 1, "head_repeats": 1},
    ),
    _Case("yolo_tiny", 0, 2, side=128, normalised=True),
    _Case("yolo_v2", 0, 2, normalised=True),
    _Case("yolo_v3", 0, 2),
    _Case("yolo_v3_tiny", 0, 2),
    _Case("yolo_v4", 0, 2),
    _Case(
        "detr_resnet50",
        0,
        2,
        normalised=True,
        overrides={
            "backbone_layers": (1, 1, 1, 1),
            "n_head": 2,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "dim_feedforward": 32,
            "num_queries": 4,
        },
    ),
    _Case(
        "mask2former_swin_tiny",
        0,
        2,
        kind="segments",
        overrides={
            "swin_depths": (1, 1, 1, 1),
            "swin_embed_dim": 24,
            "swin_num_heads": (1, 1, 1, 1),
            "mask_feature_size": 32,
            "encoder_feedforward_dim": 32,
            "num_queries": 4,
            "d_model": 32,
            "n_head": 2,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "dim_feedforward": 32,
            "train_num_points": 64,
        },
    ),
    _Case(
        "maskformer_resnet50",
        0,
        2,
        kind="class-map",
        overrides={
            "backbone_layers": (1, 1, 1, 1),
            "n_head": 2,
            "num_decoder_layers": 1,
            "dim_feedforward": 32,
            "num_queries": 4,
            "fpn_out_channels": 32,
        },
    ),
]

#: ``yolo/_v3.py`` was held by another branch when the check went in.
_V3 = pytest.mark.xfail(strict=True, reason="LCD-1201: the call in yolo/_v3.py is still owed")


def _params(cases: list[_Case]) -> list[object]:
    return [
        pytest.param(c, id=c.factory, marks=[_V3] if c.factory.startswith("yolo_v3") else [])
        for c in cases
    ]


@pytest.fixture(scope="module")
def models() -> Iterator[dict[str, nn.Module]]:
    built: dict[str, nn.Module] = {}
    yield built
    built.clear()


def _model(case: _Case, models: dict[str, nn.Module]) -> nn.Module:
    if case.factory not in models:
        models.clear()  # one detector at a time: some are hundreds of MB
        lucid.manual_seed(0)
        models[case.factory] = create_model(case.factory, num_classes=3, **case.overrides).train()
    return models[case.factory]


def _box(case: _Case) -> list[float]:
    scale = 1.0 if case.normalised else float(case.side)
    return [0.25 * scale, 0.25 * scale, 0.75 * scale, 0.75 * scale]


def _target(case: _Case, ids: list[int], boxes: list[list[float]] | None = None) -> object:
    labels = lucid.tensor(ids).long() if ids else lucid.zeros(0).long()
    half = case.side // 2
    masks = (
        lucid.ones(len(ids), case.side, case.side) if ids else lucid.zeros(0, case.side, case.side)
    )
    if case.kind == "segments":
        return {"labels": labels, "masks": masks}
    if case.kind == "class-map":
        out = lucid.full((case.side, case.side), -1).long()
        for row, value in enumerate(ids):
            out[row * half : (row + 1) * half] = value
        return out
    if boxes is None:
        boxes = [_box(case)] * len(ids)
    target = {"boxes": lucid.tensor(boxes) if boxes else lucid.zeros(0, 4), "labels": labels}
    if case.masks:
        target["masks"] = masks
    return target


def _call(case: _Case, model: nn.Module, targets: list[object]) -> object:
    x = lucid.randn(len(targets), 3, case.side, case.side)
    if case.kind == "class-map":
        return model(x, targets={"masks": lucid.stack(targets, dim=0)})
    if case.proposals:
        scale = float(case.side)
        box = [0.25 * scale, 0.25 * scale, 0.75 * scale, 0.75 * scale]
        proposals = [lucid.tensor([box, [0.0, 0.0, 16.0, 16.0]]) for _ in targets]
        return model(x, proposals=proposals, targets=targets)
    return model(x, targets=targets)


@pytest.mark.parametrize("case", [pytest.param(c, id=c.factory) for c in _CASES])
@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside-an-object"])
def test_an_image_without_objects_trains(
    case: _Case, beside: bool, models: dict[str, nn.Module]
) -> None:
    model = _model(case, models)
    targets = [_target(case, [])]
    if beside:
        targets.append(_target(case, [case.first]))
    lucid.manual_seed(1)
    model.zero_grad()
    out = _call(case, model, targets)
    assert math.isfinite(out.loss.item())
    out.loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(bool(lucid.isfinite(g).all().item()) for g in grads)


@pytest.mark.parametrize("case", [pytest.param(c, id=c.factory) for c in _CASES])
def test_the_ends_of_the_class_range_are_accepted(
    case: _Case, models: dict[str, nn.Module]
) -> None:
    model = _model(case, models)
    out = _call(case, model, [_target(case, [case.first, case.last])])
    assert math.isfinite(out.loss.item())


@pytest.mark.parametrize("case", _params(_CASES))
@pytest.mark.parametrize("outside", ["below", "above"])
def test_a_class_id_outside_the_range_is_refused(
    case: _Case, outside: str, models: dict[str, nn.Module]
) -> None:
    if case.kind == "class-map" and outside == "below":
        pytest.skip("a negative pixel id is an ignore value")
    bad = case.first - 1 if outside == "below" else case.last + 1
    model = _model(case, models)
    good = _target(case, [case.first])
    with pytest.raises(ValueError, match=rf"class id {bad}; valid ids are"):
        _call(case, model, [good, _target(case, [bad])])


_BOXED = [c for c in _CASES if c.kind == "boxes"]


@pytest.mark.parametrize("case", _params(_BOXED))
def test_a_bad_box_target_is_refused_before_any_state_changes(
    case: _Case, models: dict[str, nn.Module]
) -> None:
    model = _model(case, models)
    scale = 1.0 if case.normalised else float(case.side)
    mid = 0.5 * scale
    good = _target(case, [case.first])
    one = lucid.tensor([case.first]).long()
    bad: list[tuple[object, str]] = [
        (_target(case, [case.first], [[mid, mid, mid, mid]]), "x2 > x1"),
        (_target(case, [case.first], [[mid, mid, 0.0, 0.0]]), "x2 > x1"),
        (_target(case, [case.first], [[0.0, 0.0, math.inf, mid]]), "finite"),
        (_target(case, [case.first], [[math.nan, 0.0, mid, mid]]), "finite"),
        ({"boxes": lucid.tensor([_box(case)]), "labels": lucid.tensor([1, 1])}, "1 boxes but 2"),
        ({"boxes": lucid.tensor(_box(case)), "labels": one}, r"shape \(M, 4\)"),
        ({"boxes": lucid.tensor([_box(case)]), "labels": one.float()}, "1-D integer"),
        ({"labels": one}, r"\['boxes'\] must be a Tensor"),
    ]
    buffers = {k: v.clone() for k, v in model.named_buffers()}
    for target, message in bad:
        with pytest.raises(ValueError, match=message):
            _call(case, model, [good, target])
    for name, value in model.named_buffers():
        assert bool((value == buffers[name]).all().item()), name
