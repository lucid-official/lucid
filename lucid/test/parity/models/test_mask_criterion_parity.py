"""Parity of the MaskFormer and Mask2Former criteria with the reference library (LCD-1224).

Both released criteria divide the mask terms by the segments of the whole batch and take one
weighted cross-entropy over every query of it, so a batch of images with unequal segment counts
is where a per-image average departs.  Mask2Former reads its masks at random points; both sides
are given the same grid instead.
"""

from typing import Any

import numpy as np
import pytest

import lucid
from lucid.models import Mask2FormerConfig, MaskFormerConfig
from lucid.models.vision.mask2former import _model as m2f
from lucid.models.vision.maskformer import MaskFormerForSemanticSegmentation

_CLASSES, _QUERIES, _SIDE = 4, 8, 16
_COUNTS = [(1, 5), (0, 3), (0, 0), (10, 2)]
"""Segments per image; ``10`` exceeds the queries, ``0`` leaves every query unmatched."""


def _inputs(counts: tuple[int, ...]) -> tuple[Any, Any, list[Any], list[Any]]:
    rng = np.random.default_rng(0)
    batch = len(counts)
    classes = rng.standard_normal((batch, _QUERIES, _CLASSES + 1)).astype(np.float32)
    masks = rng.standard_normal((batch, _QUERIES, _SIDE, _SIDE)).astype(np.float32)
    labels = [rng.integers(0, _CLASSES, size=n).astype(np.int64) for n in counts]
    segments = [(rng.random((n, _SIDE, _SIDE)) < 0.3).astype(np.float32) for n in counts]
    return classes, masks, labels, segments


def _targets(labels: list[Any], segments: list[Any]) -> list[dict[str, lucid.Tensor]]:
    return [
        {"labels": lucid.tensor(l, dtype=lucid.int64), "masks": lucid.tensor(s)}
        for l, s in zip(labels, segments, strict=True)
    ]


def _grid(count: int) -> Any:
    side = int(round(count**0.5))
    axis = (np.arange(side) + 0.5) / side
    x, y = np.meshgrid(axis, axis)
    return np.stack([x.ravel(), y.ravel()], axis=-1).astype(np.float32)


@pytest.mark.parity
@pytest.mark.parametrize("counts", _COUNTS, ids=str)
def test_maskformer_criterion(ref: Any, counts: tuple[int, ...]) -> None:
    pytest.importorskip("scipy")
    transformers = pytest.importorskip("transformers")
    reference = transformers.models.maskformer.modeling_maskformer
    classes, masks, labels, segments = _inputs(counts)

    criterion = reference.MaskFormerLoss(
        num_labels=_CLASSES,
        matcher=reference.MaskFormerHungarianMatcher(cost_class=1.0, cost_mask=20.0, cost_dice=1.0),
        weight_dict={},
        eos_coef=0.1,
    )
    losses = criterion(
        ref.from_numpy(masks),
        ref.from_numpy(classes),
        [ref.from_numpy(s) for s in segments],
        [ref.from_numpy(l) for l in labels],
    )
    expected = float(
        losses["loss_cross_entropy"] + 20.0 * losses["loss_mask"] + losses["loss_dice"]
    )

    model = MaskFormerForSemanticSegmentation(
        MaskFormerConfig(
            num_classes=_CLASSES,
            backbone_layers=(1, 1, 1, 1),
            d_model=32,
            n_head=4,
            dim_feedforward=32,
            num_decoder_layers=1,
            num_queries=_QUERIES,
            fpn_out_channels=32,
        )
    )
    actual = model._compute_loss(
        lucid.tensor(classes), lucid.tensor(masks), _targets(labels, segments), (_SIDE, _SIDE)
    )
    assert actual.item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parity
@pytest.mark.parametrize("counts", _COUNTS, ids=str)
def test_mask2former_criterion(
    ref: Any, counts: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("scipy")
    transformers = pytest.importorskip("transformers")
    reference = transformers.models.mask2former.modeling_mask2former
    classes, masks, labels, segments = _inputs(counts)
    points = 64
    grid = _grid(points)

    cfg = Mask2FormerConfig(num_classes=_CLASSES, num_queries=_QUERIES, train_num_points=points)

    def fixed(num_points: int, *, device: str | None = None) -> lucid.Tensor:
        return lucid.tensor(grid)

    def fixed_per_mask(mask_logits: lucid.Tensor, *_: object) -> lucid.Tensor:
        return lucid.tensor(np.stack([grid] * int(mask_logits.shape[0])))

    monkeypatch.setattr(m2f, "sample_point_coords", fixed)
    monkeypatch.setattr(m2f, "uncertain_point_coords", fixed_per_mask)
    monkeypatch.setattr(ref, "rand", lambda *a, **k: ref.from_numpy(grid)[None])

    criterion = reference.Mask2FormerLoss(
        transformers.Mask2FormerConfig(num_labels=_CLASSES, train_num_points=points), weight_dict={}
    )
    criterion.sample_points_using_uncertainty = lambda logits, *a, **k: ref.from_numpy(grid)[
        None
    ].repeat(logits.shape[0], 1, 1)
    losses = criterion(
        ref.from_numpy(masks),
        ref.from_numpy(classes),
        [ref.from_numpy(s) for s in segments],
        [ref.from_numpy(l) for l in labels],
    )

    cls_loss, ce_loss, dice_loss = m2f._m2f_stage_loss(
        lucid.tensor(classes), lucid.tensor(masks), _targets(labels, segments), cfg
    )
    assert cls_loss.item() == pytest.approx(float(losses["loss_cross_entropy"]), rel=1e-5)
    assert ce_loss.item() == pytest.approx(float(losses["loss_mask"]), rel=1e-5)
    assert dice_loss.item() == pytest.approx(float(losses["loss_dice"]), rel=1e-5)
