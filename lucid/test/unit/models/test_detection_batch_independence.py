"""A detector answers for one image the same whatever else is in the batch.

Each case runs two different images together and then each alone, and asks
``postprocess`` for the same detections both ways.  A step that reads another
image's rows -- Mask R-CNN re-aligned every image's masks on the first
image's feature levels (LCD-1220) -- shows up as a difference here.

No registered detector mixes images in evaluation mode, so none is excused.
A model whose forward really does would belong in ``_MIXES_THE_BATCH`` with
the reason.
"""

from typing import Any

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models import create_model, list_models
from lucid.models._registry import _REGISTRY

# Factory name -> (config overrides, input side).  One factory per model class.
_CASES: dict[str, tuple[dict[str, Any], int]] = {
    "rcnn": ({"num_classes": 3, "score_thresh": 0.0}, 64),
    "fast_rcnn": ({"num_classes": 3, "score_thresh": 0.0}, 64),
    "faster_rcnn_resnet50_fpn": (
        {
            "num_classes": 3,
            "backbone_layers": (1, 1, 1, 1),
            "fpn_out_channels": 16,
            "roi_representation_size": 32,
            "rpn_post_nms_top_n": 8,
            "score_thresh": 0.0,
        },
        64,
    ),
    "mask_rcnn_resnet50_fpn": (
        {
            "num_classes": 3,
            "backbone_layers": (1, 1, 1, 1),
            "fpn_out_channels": 16,
            "roi_representation": 32,
            "mask_hidden_channels": 8,
            "mask_num_convs": 1,
            "mask_predictor_hidden": 8,
            "rpn_post_nms_top_n": 8,
            "score_thresh": 0.0,
        },
        64,
    ),
    "efficientdet_d0": (
        {
            "num_classes": 2,
            "image_size": 128,
            "fpn_channels": 16,
            "fpn_repeats": 1,
            "head_repeats": 1,
            "score_thresh": 0.0,
        },
        128,
    ),
    "detr_resnet50": (
        {
            "num_classes": 3,
            "backbone_layers": (1, 1, 1, 1),
            "d_model": 32,
            "n_head": 4,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "dim_feedforward": 32,
            "num_queries": 6,
            "bbox_hidden_dim": 32,
            "score_thresh": 0.0,
        },
        64,
    ),
    "yolo_tiny": ({"num_classes": 3, "score_thresh": 0.0}, 448),
    "yolo_v2": ({"num_classes": 3, "score_thresh": 0.0}, 64),
    "yolo_v3": ({"num_classes": 2, "score_thresh": 0.0}, 64),
    "yolo_v3_tiny": ({"num_classes": 2, "score_thresh": 0.0}, 64),
    "yolo_v4": ({"num_classes": 2, "score_thresh": 0.0}, 64),
}

_MIXES_THE_BATCH: dict[str, str] = {}


def test_every_detector_class_has_a_case() -> None:
    registered = {_REGISTRY[name].model_class for name in list_models(task="object-detection")}
    covered = {_REGISTRY[name].model_class for name in [*_CASES, *_MIXES_THE_BATCH]}
    assert registered == covered


def _proposals(side: int) -> list[Tensor]:
    """Different proposal boxes for the two images."""
    s = float(side)
    return [
        lucid.tensor([[0.0, 0.0, s / 2, s / 2], [s / 4, s / 4, s, s]]),
        lucid.tensor([[s / 8, 0.0, s, s / 2]]),
    ]


def _detect(
    model: Any, name: str, images: Tensor, proposals: list[Tensor], canvas: bool
) -> list[dict[str, Tensor]]:
    side = int(images.shape[2])
    sizes = [(side, side)] * int(images.shape[0])
    with lucid.no_grad():
        if name in ("rcnn", "fast_rcnn"):
            return model.postprocess(model(images, proposals=proposals), proposals=proposals)
        output = model(images)
        if name.startswith("efficientdet"):
            return model.postprocess(output)
        if not canvas and name.startswith("mask_rcnn"):
            return model.postprocess(output)
        return model.postprocess(output, image_sizes=sizes)


# The mask model also without ``image_sizes``: there the masks are the raw
# probabilities, which show a wrong feature level before any threshold does.
_FRAMES = [(name, True) for name in sorted(_CASES)] + [("mask_rcnn_resnet50_fpn", False)]


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize(("name", "canvas"), _FRAMES)
def test_a_batch_answers_like_its_images_alone(name: str, device: str, canvas: bool) -> None:
    if device == "metal" and not lucid.metal.is_available():
        pytest.skip("Metal is not available")
    overrides, side = _CASES[name]
    lucid.manual_seed(0)
    model = create_model(name, **overrides).eval().to(device=device)
    lucid.manual_seed(1)
    images = lucid.randn((2, 3, side, side)).to(device=device)
    proposals = [p.to(device=device) for p in _proposals(side)]

    together = _detect(model, name, images, proposals, canvas)
    assert len(together) == 2
    assert all(int(r["boxes"].shape[0]) > 0 for r in together)
    for i in range(2):
        alone = _detect(model, name, images[i : i + 1], proposals[i : i + 1], canvas)[0]
        got = together[i]
        assert sorted(got) == sorted(alone)
        for key in got:
            assert got[key].shape == alone[key].shape, key
            if key == "labels":
                assert got[key].tolist() == alone[key].tolist(), key
            else:
                assert lucid.allclose(got[key], alone[key], rtol=1e-3, atol=1e-2), key
