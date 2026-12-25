"""A detection is judged by the box the image holds (LCD-1222).

The two-stage detectors clip to each image's own extent before they drop empty
boxes and before NMS, and masks are pasted the way the reference pastes them.
"""

from typing import Any

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models import create_model
from lucid.models._output import ObjectDetectionOutput
from lucid.models._utils._detection import clip_boxes_to_image, nms_nonempty
from lucid.models._utils._mask_paste import paste_masks_in_image
from lucid.test._fixtures.ref_framework import ref_vision_module

_DEVICES = ["cpu", "metal"]

_SMALL: dict[str, Any] = {
    "num_classes": 3,
    "backbone_layers": (1, 1, 1, 1),
    "fpn_out_channels": 16,
    "rpn_post_nms_top_n": 16,
    "score_thresh": 0.0,
}
_FACTORIES: dict[str, dict[str, Any]] = {
    "faster_rcnn_resnet50_fpn": {"roi_representation_size": 32},
    "mask_rcnn_resnet50_fpn": {
        "roi_representation": 32,
        "mask_hidden_channels": 8,
        "mask_num_convs": 1,
        "mask_predictor_hidden": 8,
    },
}


def _need(device: str) -> None:
    if device == "metal" and not lucid.metal.is_available():
        pytest.skip("Metal is not available")


@pytest.mark.parametrize("name", sorted(_FACTORIES))
def test_nothing_comes_back_from_the_padding(name: str) -> None:
    """The batch canvas is 128 pixels, the image only its top left 64."""
    lucid.manual_seed(0)
    model: Any = create_model(name, **_SMALL, **_FACTORIES[name]).eval()
    with lucid.no_grad():
        output = model(lucid.randn((1, 3, 128, 128)))
        loose = model.postprocess(output)[0]["boxes"]
        det = model.postprocess(output, image_sizes=[(64, 64)])[0]
    # Some detections of the full canvas lie wholly outside the image.
    assert bool(((loose[:, 0] >= 64) | (loose[:, 1] >= 64)).any().item())
    boxes = det["boxes"]
    assert int(boxes.shape[0]) > 0
    assert bool((boxes <= 64).all().item())
    sides = boxes[:, 2:4] - boxes[:, 0:2]
    assert bool((sides >= 1e-2).all().item())
    if "masks" in det:
        assert tuple(det["masks"].shape) == (int(boxes.shape[0]), 1, 64, 64)


def test_boxes_with_a_class_axis_are_clipped() -> None:
    boxes = lucid.tensor([[[-1.0, -2.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]]])
    assert clip_boxes_to_image(boxes, (10, 20)).tolist() == [
        [[0.0, 0.0, 20.0, 10.0], [1.0, 2.0, 3.0, 4.0]]
    ]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "box", [(5.0, 5.0, 5.0, 5.0), (100.0, 100.0, 100.0, 100.0), (4.0, 2.0, 4.0, 20.0)]
)
def test_a_box_without_area_pastes_nothing(
    box: tuple[float, float, float, float], device: str
) -> None:
    _need(device)
    masks = lucid.ones((1, 1, 28, 28), device=device)
    pasted = paste_masks_in_image(masks, lucid.tensor([box], device=device), (100, 100))
    assert tuple(pasted.shape) == (1, 1, 100, 100)
    assert pasted.sum().item() == 0.0


def _disc(side: int) -> Tensor:
    centre = (side - 1) / 2.0
    rows = [
        [
            1.0 if (i - centre) ** 2 + (j - centre) ** 2 <= (side / 2.0) ** 2 else 0.0
            for j in range(side)
        ]
        for i in range(side)
    ]
    return lucid.tensor([[rows]])


# Inside, small, fractional, and hanging over each edge of a 64 x 80 image.
_BOXES = [
    (10.0, 12.0, 38.0, 40.0),
    (3.2, 4.7, 9.9, 8.1),
    (20.5, 20.5, 75.3, 60.9),
    (-6.0, -3.0, 20.0, 18.0),
    (60.0, 50.0, 80.0, 64.0),
    (0.0, 0.0, 80.0, 64.0),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("box", _BOXES)
def test_pasting_matches_the_reference(
    ref: Any, box: tuple[float, float, float, float], device: str
) -> None:
    vision = ref_vision_module()
    if vision is None:
        pytest.skip("the reference vision package is not installed")
    _need(device)
    lucid.manual_seed(0)
    for mask in (_disc(28), lucid.rand((1, 1, 14, 14))):
        got = paste_masks_in_image(
            mask.to(device=device), lucid.tensor([box], device=device), (64, 80)
        )
        theirs = vision.models.detection.roi_heads.paste_masks_in_image(
            ref.tensor(mask.tolist()), ref.tensor([box]), (64, 80)
        )
        want = (theirs > 0.5).float().tolist()
        differing = (got != lucid.tensor(want, device=device)).sum().item()
        # A value on the threshold itself may round either way.
        assert differing <= 1, differing


def test_nms_drops_boxes_without_area() -> None:
    boxes = lucid.tensor([[3.0, 3.0, 3.0, 3.0], [0.0, 0.0, 10.0, 10.0], [20.0, 0.0, 30.0, 10.0]])
    assert nms_nonempty(boxes, lucid.tensor([0.9, 0.5, 0.8]), 0.5).tolist() == [2, 1]
    assert nms_nonempty(boxes[:1], lucid.tensor([0.9]), 0.5).tolist() == []


@pytest.mark.parametrize("name", ["rcnn", "fast_rcnn"])
def test_a_box_outside_the_image_is_not_a_detection(name: str) -> None:
    """A proposal wholly past the edge decodes to a box clipped to nothing."""
    lucid.manual_seed(0)
    model: Any = create_model(name, num_classes=3, score_thresh=0.0).eval()
    proposals = [lucid.tensor([[0.0, 0.0, 40.0, 40.0], [200.0, 200.0, 230.0, 230.0]])]
    with lucid.no_grad():
        output = model(lucid.randn((1, 3, 64, 64)), proposals=proposals)
    boxes = model.postprocess(output)[0]["boxes"]
    assert int(boxes.shape[0]) > 0
    assert bool((boxes[:, 2:4] - boxes[:, 0:2] >= 1e-2).all().item())


def test_fast_rcnn_postprocess_needs_proposals_from_somewhere() -> None:
    model: Any = create_model("fast_rcnn", num_classes=3).eval()
    with lucid.no_grad():
        output = model(lucid.randn((1, 3, 64, 64)), proposals=[lucid.zeros((0, 4))])
    assert len(model.postprocess(output)) == 1
    bare = ObjectDetectionOutput(logits=output.logits, pred_boxes=output.pred_boxes)
    with pytest.raises(ValueError, match="needs proposals"):
        model.postprocess(bare)
