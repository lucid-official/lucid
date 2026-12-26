"""A half model returns its boxes in float32 (LCD-1264, LCD-1261).

Pixel coordinates are not activations: bfloat16 holds a 640 px coordinate to
4 px and float16 an odd one past 2048 not at all.  Proposals, ``pred_boxes``
and postprocess ``boxes`` are float32 from a half model, and they are decoded
wide rather than cast after rounding.
"""

import gc

import pytest

import lucid
from lucid.models import create_model
from lucid.models._output import MaskClassificationOutput
from lucid.models._utils import _detection
from lucid.models._utils._mask_postprocess import _tight_boxes
from lucid.models.vision.yolo import _v3, _v4
from lucid.test.unit.models.test_detection_batch_independence import _CASES, _detect, _proposals

_DEVICES = ["cpu"] + (["metal"] if lucid.metal.is_available() else [])
_HALVES = [lucid.float16, lucid.bfloat16]
_ANCHORS = [(116.0, 90.0), (156.0, 198.0), (373.0, 326.0)]


def _ids(dtype: lucid.dtype) -> str:
    return str(dtype).split(".")[-1]


@pytest.fixture(params=_DEVICES)
def device(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(params=_HALVES, ids=_ids)
def half(request: pytest.FixtureRequest) -> lucid.dtype:
    dtype: lucid.dtype = request.param
    return dtype


# Every detector class: the cases are the ones the batch test holds complete.
@pytest.mark.parametrize("name", sorted(_CASES))
def test_a_half_detector_returns_float32_boxes(name: str, half: lucid.dtype, device: str) -> None:
    gc.collect()
    overrides, side = _CASES[name]
    lucid.manual_seed(0)
    model = create_model(name, **overrides).eval().to(device=device).to(half)
    images = lucid.randn(1, 3, side, side, device=device).to(half)
    proposals = [p.to(device=device).to(half) for p in _proposals(side)[:1]]
    with lucid.no_grad():
        if name in ("rcnn", "fast_rcnn"):
            output = model(images, proposals=proposals)
        else:
            output = model(images)
    assert output.pred_boxes.dtype == lucid.float32
    for boxes in output.proposals or ():
        assert boxes.dtype == lucid.float32
    result = _detect(model, name, images, proposals, True)[0]
    assert result["boxes"].dtype == lucid.float32
    assert result["scores"].shape[0] == result["boxes"].shape[0]


@pytest.mark.parametrize("name", ["faster_rcnn_resnet50_fpn", "mask_rcnn_resnet50_fpn"])
def test_proposals_are_the_boxes_the_rpn_decoded(name: str, half: lucid.dtype, device: str) -> None:
    """300 boxes of 8-40 px at 600-1290 px: bfloat16 moved 74 below IoU 0.7."""
    model = create_model(name, **_CASES[name][0]).eval().to(device=device)
    lucid.manual_seed(0)
    origin = 600.0 + lucid.rand(300, 2, device=device) * 690.0
    size = 8.0 + lucid.rand(300, 2, device=device) * 32.0
    anchors = lucid.cat([origin, origin + size], dim=1).round()
    logits = [lucid.arange(300, device=device).float().reshape(1, 1, 300, 1).to(half)]
    deltas = [lucid.zeros(1, 4, 300, 1, device=device).to(half)]
    proposals = model._rpn_proposals(logits, deltas, [anchors], (1400, 1400))[0]
    assert proposals.dtype == lucid.float32
    # Each survivor of NMS is one of the anchors, unmoved.
    off = (proposals[:, None, :] - anchors[None, :, :]).abs().max(dim=2).values
    assert float(off.min(dim=1).values.max().item()) == 0.0


@pytest.mark.parametrize("decode", [_v3._decode_predictions, _v4._decode_predictions])
def test_yolo_decodes_half_heads_wide(decode: object, half: lucid.dtype, device: str) -> None:
    lucid.manual_seed(0)
    raw = (lucid.randn(1, 24, 20, 20, device=device) * 0.5).to(half)
    assert callable(decode)
    _, narrow, _ = decode(raw, _ANCHORS, 32)
    _, wide, _ = decode(raw.float(), _ANCHORS, 32)
    assert narrow.dtype == lucid.float32
    assert bool((narrow == wide).all().item())


def test_decode_boxes_reads_half_deltas_wide(half: lucid.dtype, device: str) -> None:
    lucid.manual_seed(0)
    deltas = (lucid.randn(500, 4, device=device) * 0.3).to(half)
    anchors = lucid.tensor([[900.0, 900.0, 932.0, 932.0]] * 500, device=device)
    narrow = _detection.decode_boxes(deltas, anchors)
    assert bool((narrow == _detection.decode_boxes(deltas.float(), anchors)).all().item())


def test_tight_boxes_of_a_half_mask_are_exact(half: lucid.dtype, device: str) -> None:
    mask = lucid.zeros(1, 1100, 2100, device=device)
    mask[0, 301:1007, 515:2051] = 1.0
    boxes = _tight_boxes(mask.to(half))
    assert boxes.dtype == lucid.float32
    assert boxes.tolist() == [[515.0, 301.0, 2051.0, 1007.0]]


@pytest.mark.parametrize("name", ["maskformer_resnet50", "mask2former_swin_tiny"])
def test_instance_boxes_of_a_half_segmenter_are_float32(
    name: str, half: lucid.dtype, device: str
) -> None:
    small: dict[str, object] = {"num_classes": 3, "num_queries": 2}
    if name.startswith("maskformer"):
        small |= {"backbone_layers": (1, 1, 1, 1), "d_model": 32, "n_head": 4}
        small |= {"num_decoder_layers": 1, "dim_feedforward": 32, "fpn_out_channels": 32}
    else:
        small |= {"swin_depths": (1, 1, 1, 1), "swin_embed_dim": 24}
        small |= {"swin_num_heads": (1, 1, 1, 1), "mask_feature_size": 32}
        small |= {"encoder_feedforward_dim": 32}
    model = create_model(name, **small).eval()
    logits = lucid.full((1, 2, 256, 2100), -20.0, device=device)
    logits[0, :, 30:200, 515:2051] = 20.0
    classes = lucid.tensor([[[9.0, 0.0, 0.0, 0.0], [0.0, 9.0, 0.0, 0.0]]], device=device)
    output = MaskClassificationOutput(
        logits=lucid.zeros(1, 3, 256, 2100, device=device).to(half),
        class_queries_logits=classes.to(half),
        masks_queries_logits=logits.to(half),
    )
    result = model.postprocess(output, [(256, 2100)], mode="instance", max_detections=2)
    boxes = result[0]["boxes"]
    assert boxes.dtype == lucid.float32
    assert result[0]["scores"].dtype == half
    assert boxes.tolist() == [[515.0, 30.0, 2051.0, 200.0]] * 2


@pytest.mark.parametrize("min_size", [1.0, 1000.0], ids=["kept", "none-left"])
def test_the_shared_rpn_returns_float32_proposals(
    min_size: float, half: lucid.dtype, device: str
) -> None:
    lucid.manual_seed(0)
    rpn = _detection.RPN(8, 3, min_size=min_size).eval().to(device=device).to(half)
    features = [lucid.randn(1, 8, 4, 4, device=device).to(half)]
    anchors = [lucid.tensor([[600.0, 600.0, 640.0, 640.0]] * 48, device=device)]
    with lucid.no_grad():
        proposals, _ = rpn(features, anchors, (800, 800))
    assert proposals[0].dtype == lucid.float32


def test_an_image_without_proposals_answers_in_float32(half: lucid.dtype) -> None:
    model = create_model("fast_rcnn", num_classes=3).eval().to(half)
    with lucid.no_grad():
        output = model(lucid.randn(1, 3, 64, 64).to(half), proposals=[lucid.zeros(0, 4)])
    assert output.pred_boxes.shape == (0, 3, 4)
    assert output.pred_boxes.dtype == lucid.float32


def test_detr_auxiliary_losses_follow_the_targets(half: lucid.dtype, device: str) -> None:
    lucid.manual_seed(0)
    overrides = {**_CASES["detr_resnet50"][0], "num_decoder_layers": 2, "aux_loss": True}
    model = create_model("detr_resnet50", **overrides)
    model = model.to(device=device).to(half).train()
    target = {
        "boxes": lucid.tensor([[0.1, 0.1, 0.6, 0.7]], device=device).to(half),
        "labels": lucid.tensor([1], device=device).long(),
    }
    images = lucid.randn(1, 3, 64, 64, device=device).to(half)
    loss = model(images, targets=[target]).loss
    assert loss.dtype == half
