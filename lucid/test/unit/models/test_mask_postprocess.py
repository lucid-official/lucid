"""``postprocess`` of MaskFormer and Mask2Former: shapes, devices, empty results (LCD-1227).

The numbers are held against the reference image processors in the parity tier.
"""

from typing import Any

import pytest

import lucid
from lucid.models import create_model
from lucid.models._output import MaskClassificationOutput
from lucid.models.vision.mask2former import Mask2FormerOutput
from lucid.models.vision.maskformer import MaskFormerOutput

_SIZES = [(20, 24), (16, 40)]


def _build(family: str) -> Any:
    lucid.manual_seed(0)
    if family == "maskformer":
        return create_model(
            "maskformer_resnet50",
            backbone_layers=(1, 1, 1, 1),
            d_model=32,
            n_head=4,
            dim_feedforward=32,
            num_decoder_layers=1,
            num_queries=4,
            fpn_out_channels=32,
            num_classes=3,
        )
    return create_model(
        "mask2former_swin_tiny",
        num_classes=3,
        num_queries=4,
        swin_depths=(1, 1, 1, 1),
        swin_embed_dim=24,
        swin_num_heads=(1, 1, 1, 1),
        d_model=32,
        mask_feature_size=32,
        n_head=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
    )


def _output(
    confident: int, device: str = "cpu", dtype: lucid.dtype = lucid.float32
) -> MaskClassificationOutput:
    """Two images of two queries over two classes; each query owns one half.

    ``confident`` is the class every query predicts; 2 is "no object".
    """
    classes = lucid.zeros(2, 2, 3, device=device, dtype=dtype)
    classes[:, :, confident] = 10.0
    masks = lucid.full((2, 2, 8, 8), -10.0, device=device, dtype=dtype)
    masks[:, 0, :, :4] = 10.0
    masks[:, 1, :, 4:] = 10.0
    return MaskClassificationOutput(
        logits=lucid.zeros(2, 2, 16, 16, device=device, dtype=dtype),
        class_queries_logits=classes,
        masks_queries_logits=masks,
    )


@pytest.mark.parametrize("family", ["maskformer", "mask2former"])
def test_forward_then_every_mode(family: str) -> None:
    model = _build(family).eval()
    out = model(lucid.randn(2, 3, 64, 64))
    assert isinstance(out, MaskFormerOutput if family == "maskformer" else Mask2FormerOutput)

    semantic = model.postprocess(out, _SIZES)
    instance = model.postprocess(out, _SIZES, mode="instance")
    panoptic = model.postprocess(out, _SIZES, mode="panoptic", score_thresh=0.0)
    for (h, w), sem, ins, pan in zip(_SIZES, semantic, instance, panoptic, strict=True):
        assert sorted(sem) == ["scores", "segmentation"]
        assert sem["segmentation"].shape == (h, w) and sem["scores"].shape == (3, h, w)
        assert sorted(ins) == ["boxes", "labels", "masks", "scores"]
        k = ins["scores"].shape[0]
        assert ins["boxes"].shape == (k, 4) and ins["masks"].shape == (k, 1, h, w)
        assert sorted(pan) == ["labels", "scores", "segmentation"]
        assert pan["segmentation"].shape == (h, w)
        assert int(pan["segmentation"].max().item()) <= pan["labels"].shape[0]


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize("dtype", [lucid.float32, lucid.float16], ids=["float32", "float16"])
def test_results_keep_device_and_dtype(device: str, dtype: lucid.dtype) -> None:
    model = _build("maskformer")
    out = _output(0, device, dtype)
    ins = model.postprocess(out, _SIZES, mode="instance")[0]
    pan = model.postprocess(out, _SIZES, mode="panoptic")[0]
    sem = model.postprocess(out, _SIZES)[0]
    for result in (ins, pan, sem):
        for name, value in result.items():
            assert value.device.type == device, name
            integral = name in ("labels", "segmentation")
            # Boxes are pixel coordinates: float32 from a half model (LCD-1264).
            floating = lucid.float32 if name == "boxes" else dtype
            assert value.dtype == (lucid.int64 if integral else floating), name


def test_instance_boxes_bound_their_masks() -> None:
    ins = _build("maskformer").postprocess(_output(0), [(8, 8)] * 2, mode="instance")[0]
    # Two queries times two classes; the confident class of each query comes first.
    assert ins["labels"].tolist()[:2] == [0, 0]
    assert sorted(ins["boxes"].tolist()[:2]) == [[0.0, 0.0, 4.0, 8.0], [4.0, 0.0, 8.0, 8.0]]


def test_panoptic_segments_are_numbered_from_one_and_fuse() -> None:
    model = _build("maskformer")
    apart = model.postprocess(_output(0), [(8, 8)] * 2, mode="panoptic")[0]
    assert apart["labels"].tolist() == [0, 0]
    assert apart["segmentation"][0].tolist() == [1] * 4 + [2] * 4

    fused = model.postprocess(_output(0), [(8, 8)] * 2, mode="panoptic", label_ids_to_fuse=[0])[0]
    assert fused["labels"].tolist() == [0]
    assert fused["segmentation"][0].tolist() == [1] * 8


@pytest.mark.parametrize("mode", ["instance", "panoptic"])
def test_nothing_found_has_empty_typed_results(mode: str) -> None:
    model = _build("maskformer")
    result = model.postprocess(_output(2), _SIZES, mode=mode, score_thresh=0.5)[1]
    h, w = _SIZES[1]
    assert result["scores"].shape == (0,) and result["scores"].dtype == lucid.float32
    assert result["labels"].shape == (0,) and result["labels"].dtype == lucid.int64
    if mode == "instance":
        assert result["boxes"].shape == (0, 4)
        assert result["masks"].shape == (0, 1, h, w)
    else:
        assert result["segmentation"].shape == (h, w)
        assert not result["segmentation"].any().item()


def test_refusals() -> None:
    model = _build("maskformer")
    with pytest.raises(ValueError, match="mode"):
        model.postprocess(_output(0), _SIZES, mode="boxes")
    with pytest.raises(ValueError, match="image_sizes"):
        model.postprocess(_output(0), _SIZES[:1])
    with pytest.raises(ValueError, match="class_queries_logits"):
        model.postprocess(MaskClassificationOutput(logits=lucid.zeros(1, 2, 4, 4)), [(4, 4)])


@pytest.mark.parametrize("cap, expected", [(None, 2), (1, 1), (100, 2)])
def test_instance_takes_one_pair_per_query(cap: int | None, expected: int) -> None:
    """The reference processors keep as many pairs as there are queries (LCD-1316)."""
    out = _output(0)  # two queries, two classes: four pairs
    model = _build("maskformer")
    out.class_queries_logits[:, :, 1] = 9.0  # both classes of both queries are confident
    results = model.postprocess(out, _SIZES, mode="instance", max_detections=cap)
    assert [int(r["scores"].shape[0]) for r in results] == [expected, expected]


@pytest.mark.parametrize("family", ["maskformer", "mask2former"])
def test_instance_with_a_cap_of_zero_returns_nothing(family: str) -> None:
    results = _build(family).postprocess(_output(0), _SIZES, mode="instance", max_detections=0)
    for (h, w), result in zip(_SIZES, results, strict=True):
        assert result["masks"].shape == (0, 1, h, w) and result["boxes"].shape == (0, 4)
        assert result["scores"].shape == (0,) and result["labels"].shape == (0,)
