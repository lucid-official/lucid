"""An image, or a whole batch, with no RoI leaves a detector's outputs as they were (LCD-1294).

The heads run over zero rows, so logits, boxes, masks and the loss have the dtype of a
non-empty batch's and stay in the graph of the head that predicted them.
"""

import gc
from collections.abc import Iterator

import pytest

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.models import create_model
from lucid.models._output import ObjectDetectionOutput

_SMALL = {"num_classes": 3, "backbone_layers": (1, 1, 1, 1), "fpn_out_channels": 32}
#: ``rpn_min_size`` drops every region the RPN proposes, so only given or true boxes remain.
_CONFIGS: dict[str, dict[str, object]] = {
    "faster_rcnn_resnet50_fpn": {**_SMALL, "roi_representation_size": 32, "rpn_min_size": 1e6},
    "mask_rcnn_resnet50_fpn": {
        **_SMALL,
        "roi_representation": 32,
        "mask_hidden_channels": 16,
        "mask_num_convs": 1,
        "mask_predictor_hidden": 16,
        "rpn_min_size": 1e6,
    },
}


_DEVICES = ["cpu"] + (["metal"] if lucid.metal.is_available() else [])


def _boxes(count: int, device: str) -> Tensor:
    rows = [[8.0, 8.0, 50.0, 50.0], [2.0, 2.0, 30.0, 30.0]]
    return lucid.tensor(rows[:count], dtype=lucid.float16, device=device).reshape(count, 4)


def _target(count: int, device: str) -> dict[str, Tensor]:
    labels = lucid.tensor([1] * count, device=device).long()
    return {"boxes": _boxes(count, device), "labels": labels}


def _images(side: int, device: str) -> Tensor:
    lucid.manual_seed(0)
    return lucid.randn(2, 3, side, side, device=device).to(lucid.float16)


def _build(name: str, device: str, **config: object) -> Iterator[nn.Module]:
    gc.collect()
    lucid.manual_seed(0)
    yield create_model(name, **config).to(device).to(lucid.float16)


@pytest.fixture(scope="module", params=_DEVICES)
def device(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(scope="module", params=sorted(_CONFIGS))
def two_stage(request: pytest.FixtureRequest, device: str) -> Iterator[nn.Module]:
    yield from _build(request.param, device, **_CONFIGS[request.param])


@pytest.fixture(scope="module")
def rcnn(device: str) -> Iterator[nn.Module]:
    yield from _build("rcnn", device, num_classes=2)


def _dtypes(output: ObjectDetectionOutput) -> list[lucid.dtype]:
    found = [output.logits.dtype, output.pred_boxes.dtype]
    masks = getattr(output, "pred_masks", None)
    return found if masks is None else [*found, masks.dtype]


@pytest.mark.parametrize("counts", [(2, 0), (0, 0)], ids=["one-empty", "all-empty"])
def test_two_stage_inference(
    two_stage: nn.Module, device: str, counts: tuple[int, int]
) -> None:
    two_stage.eval()
    x = _images(64, device)
    with lucid.no_grad():
        full = two_stage(x, proposals=[_boxes(2, device), _boxes(2, device)])
        out = two_stage(x, proposals=[_boxes(n, device) for n in counts])
        dropped = two_stage(x)  # the RPN leaves nothing
    assert _dtypes(out) == _dtypes(dropped) == _dtypes(full)
    assert out.logits.shape[0] == sum(counts) and dropped.logits.shape[0] == 0


@pytest.mark.parametrize("counts", [(1, 0), (0, 0)], ids=["one-empty", "all-empty"])
def test_two_stage_training(
    two_stage: nn.Module, device: str, counts: tuple[int, int]
) -> None:
    two_stage.train()
    x = _images(64, device)
    full = two_stage(x, targets=[_target(1, device), _target(1, device)])
    two_stage.zero_grad()
    out = two_stage(x, targets=[_target(n, device) for n in counts])
    assert _dtypes(out) == _dtypes(full)
    assert out.loss.dtype == full.loss.dtype == lucid.float16
    assert out.logits.requires_grad and out.pred_boxes.shape[0] == out.logits.shape[0]
    out.loss.backward()
    heads = [  # these targets hold no masks, so the mask head is left alone
        p
        for name, p in two_stage.named_parameters()
        if name.startswith("roi_heads") and ".mask_" not in name
    ]
    assert heads and all(p.grad is not None for p in heads)


@pytest.mark.parametrize("counts", [(2, 0), (0, 0)], ids=["one-empty", "all-empty"])
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_rcnn(
    rcnn: nn.Module, device: str, counts: tuple[int, int], training: bool
) -> None:
    rcnn.train(training)
    x = _images(64, device)
    targets = [_target(1, device), _target(1, device)] if training else None
    with lucid.set_grad_enabled(training):
        full = rcnn(x, proposals=[_boxes(2, device), _boxes(2, device)], targets=targets)
        rcnn.zero_grad()
        out = rcnn(x, proposals=[_boxes(n, device) for n in counts], targets=targets)
    assert _dtypes(out) == _dtypes(full)
    assert out.logits.shape[0] == sum(counts)
    assert tuple(out.pred_boxes.shape[1:]) == tuple(full.pred_boxes.shape[1:])
    if training:
        assert out.loss.dtype == full.loss.dtype == lucid.float16
        out.loss.backward()
        assert all(p.grad is not None for p in rcnn.fc_head.parameters())


def test_box_only_targets_leave_the_mask_head_without_gradients(device: str) -> None:
    for model in _build("mask_rcnn_resnet50_fpn", device, **_CONFIGS["mask_rcnn_resnet50_fpn"]):
        model.train()
        out = model(_images(64, device), targets=[_target(1, device), _target(0, device)])
        assert out.loss.dtype == lucid.float16
        out.loss.backward()
        named = dict(model.named_parameters())
        mask = [p for name, p in named.items() if ".mask_" in name]
        box = [p for name, p in named.items() if ".box_" in name]
        assert mask and all(p.grad is None for p in mask)
        assert box and all(p.grad is not None for p in box)


def test_an_all_empty_batch_reaches_the_fast_rcnn_backbone(device: str) -> None:
    for model in _build("fast_rcnn", device, num_classes=2):
        model.train()
        none = [_boxes(0, device), _boxes(0, device)]
        out = model(_images(64, device), proposals=none, targets=[_target(1, device)] * 2)
        assert out.loss.dtype == lucid.float16 and out.loss.item() == 0.0
        out.loss.backward()
        grads = [p.grad for p in model.backbone.parameters()]
        assert grads and all(g is not None and float(g.abs().sum().item()) == 0 for g in grads)
