"""Parity of MaskFormer / Mask2Former ``postprocess`` with the reference image processors (LCD-1227).

Both sides read the same query logits.  Mask2Former's processor resizes the masks to its fixed
384-pixel input before anything else, so that is the input size given here.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.models._output import MaskClassificationOutput
from lucid.models._utils._mask_postprocess import MaskClassificationPostprocessMixin

_CLASSES, _QUERIES, _SIZE = 4, 12, (50, 70)
_FAMILIES = {"maskformer": False, "mask2former": True}


class _Segmenter(MaskClassificationPostprocessMixin):
    def __init__(self, at_input: bool) -> None:
        self._masks_at_input_size = at_input


def _outputs(seed: int) -> tuple[Any, Any]:
    rng = np.random.default_rng(seed)
    classes = (rng.standard_normal((2, _QUERIES, _CLASSES + 1)) * 4).astype(np.float32)
    coarse = (rng.standard_normal((2 * _QUERIES, 1, 6, 6)) * 5).astype(np.float32)
    masks = F.interpolate(lucid.tensor(coarse), size=(48, 48), mode="bilinear").numpy()
    return classes, masks.reshape(2, _QUERIES, 48, 48)


def _lucid_results(family: str, classes: Any, masks: Any, **kwargs: Any) -> Any:
    side = 384 if _FAMILIES[family] else 48
    output = MaskClassificationOutput(
        logits=lucid.zeros(2, _CLASSES, side, side),
        class_queries_logits=lucid.tensor(classes),
        masks_queries_logits=lucid.tensor(masks),
    )
    return _Segmenter(_FAMILIES[family]).postprocess(output, [_SIZE, _SIZE], **kwargs)


def _reference(family: str, ref: Any, classes: Any, masks: Any) -> tuple[Any, Any]:
    transformers = pytest.importorskip("transformers")
    name = "MaskFormerImageProcessor" if family == "maskformer" else "Mask2FormerImageProcessor"
    outputs = type("Outputs", (), {})()
    outputs.class_queries_logits = ref.from_numpy(classes)
    outputs.masks_queries_logits = ref.from_numpy(masks)
    return getattr(transformers, name)(), outputs


@pytest.mark.parity
@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_semantic(ref: Any, family: str, seed: int) -> None:
    classes, masks = _outputs(seed)
    processor, outputs = _reference(family, ref, classes, masks)
    expected = processor.post_process_semantic_segmentation(
        outputs, target_sizes=[_SIZE, _SIZE], return_segmentation_scores=True
    )
    for ours, theirs in zip(_lucid_results(family, classes, masks), expected, strict=True):
        np.testing.assert_allclose(
            ours["scores"].numpy(), theirs.segmentation_scores.numpy(), rtol=1e-4, atol=1e-5
        )
        assert (ours["segmentation"].numpy() == theirs.segmentation.numpy()).mean() > 0.999


@pytest.mark.parity
@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize(("seed", "threshold"), [(0, 0.0), (1, 0.5), (2, 0.8)])
def test_instance(ref: Any, family: str, seed: int, threshold: float) -> None:
    classes, masks = _outputs(seed)
    processor, outputs = _reference(family, ref, classes, masks)
    expected = processor.post_process_instance_segmentation(
        outputs, threshold=threshold, target_sizes=[_SIZE, _SIZE], return_binary_maps=True
    )
    got = _lucid_results(
        family, classes, masks, mode="instance", score_thresh=threshold, max_detections=_QUERIES
    )
    for ours, theirs in zip(got, expected, strict=True):
        info = theirs["segments_info"]
        assert info, "the case has to keep something"
        order = sorted(range(len(info)), key=lambda i: -info[i]["score"])
        assert ours["labels"].tolist() == [info[i]["label_id"] for i in order]
        np.testing.assert_allclose(
            ours["scores"].numpy(), [info[i]["score"] for i in order], rtol=1e-4, atol=2e-6
        )
        np.testing.assert_array_equal(
            ours["masks"].numpy()[:, 0], theirs["segmentation"].numpy()[order]
        )


def _label_map(segmentation: Any, labels: dict[int, int]) -> Any:
    out = np.full(segmentation.shape, -1)
    for segment, label in labels.items():
        out[segmentation == segment] = label
    return out


@pytest.mark.parity
@pytest.mark.parametrize("family", list(_FAMILIES))
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("threshold", "overlap"), [(0.5, 0.8), (0.8, 0.3)])
def test_panoptic(ref: Any, family: str, seed: int, threshold: float, overlap: float) -> None:
    classes, masks = _outputs(seed)
    processor, outputs = _reference(family, ref, classes, masks)
    expected = processor.post_process_panoptic_segmentation(
        outputs,
        threshold=threshold,
        overlap_mask_area_threshold=overlap,
        label_ids_to_fuse=set(),
        target_sizes=[_SIZE, _SIZE],
    )
    got = _lucid_results(
        family, classes, masks, mode="panoptic", score_thresh=threshold, overlap_thresh=overlap
    )
    for ours, theirs in zip(got, expected, strict=True):
        info = theirs["segments_info"]
        assert ours["labels"].tolist() == [s["label_id"] for s in info]
        np.testing.assert_allclose(
            ours["scores"].numpy(), [s["score"] for s in info], rtol=1e-4, atol=2e-6
        )
        mine = ours["segmentation"].numpy()
        their_map = theirs["segmentation"].numpy()
        if info:
            np.testing.assert_array_equal(mine, their_map)
        else:
            assert not mine.any()


@pytest.mark.parity
@pytest.mark.parametrize("family", list(_FAMILIES))
def test_panoptic_fuses_stuff_classes(ref: Any, family: str) -> None:
    classes, masks = _outputs(0)
    classes[:, :, 1] += 20.0  # every query is confidently class 1
    processor, outputs = _reference(family, ref, classes, masks)
    expected = processor.post_process_panoptic_segmentation(
        outputs, overlap_mask_area_threshold=0.0, label_ids_to_fuse={1}, target_sizes=[_SIZE, _SIZE]
    )
    got = _lucid_results(
        family,
        classes,
        masks,
        mode="panoptic",
        score_thresh=0.5,
        overlap_thresh=0.0,
        label_ids_to_fuse={1},
    )
    for ours, theirs in zip(got, expected, strict=True):
        assert ours["labels"].tolist() == [1]
        ids = {int(s["id"]): s["label_id"] for s in theirs["segments_info"]}
        np.testing.assert_array_equal(
            _label_map(ours["segmentation"].numpy(), {1: 1}),
            _label_map(theirs["segmentation"].numpy(), ids),
        )
