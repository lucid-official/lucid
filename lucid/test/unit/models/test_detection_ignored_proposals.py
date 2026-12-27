"""Box-head labels between the thresholds, and the dtype of a zero loss (LCD-1294).

A proposal whose overlap lies in ``[bg, fg)`` is ignored (Fast R-CNN §2.3 labels it
neither way), so it is sampled by neither class and reaches no loss.  A term with no
RoI to average over is zero in the dtype of the same term with one, and stays in the
graph of the head that predicted it.
"""

from types import SimpleNamespace

import pytest

import lucid
from lucid._tensor.tensor import Tensor
from lucid.models._utils._detection import (
    BalancedPositiveNegativeSampler,
    Matcher,
    _label_proposals,
    fastrcnn_loss,
    maskrcnn_loss,
    rpn_loss,
    select_training_samples,
)
from lucid.models.vision.fast_rcnn._model import FastRCNNForObjectDetection
from lucid.models.vision.mask_rcnn._model import MaskRCNNForObjectDetection
from lucid.models.vision.rcnn._model import RCNNForObjectDetection

_GT = [0.0, 0.0, 100.0, 100.0]
_NEAR = [0.0, 0.0, 100.0, 90.0]  # IoU 0.9
_BETWEEN = [0.0, 0.0, 100.0, 40.0]  # IoU 0.4
_FAR = [200.0, 200.0, 300.0, 300.0]  # IoU 0.0


def _target(dtype: lucid.dtype, boxes: list[list[float]]) -> dict[str, Tensor]:
    return {
        "boxes": lucid.tensor(boxes, dtype=dtype).reshape(len(boxes), 4),
        "labels": lucid.tensor([1] * len(boxes)).long(),
    }


def _head(rows: int, columns: int, dtype: lucid.dtype = lucid.float16) -> Tensor:
    lucid.manual_seed(0)
    return lucid.randn(rows, columns).to(dtype).requires_grad_(True)


def test_a_proposal_between_the_thresholds_is_ignored() -> None:
    target = _target(lucid.float32, [_GT])
    props = lucid.tensor([_NEAR, _BETWEEN, _FAR])
    _, labels = _label_proposals(props, target["boxes"], target["labels"], Matcher(0.5, 0.3))
    assert labels.tolist() == [1, -1, 0]


def test_an_ignored_proposal_is_not_sampled_and_reaches_no_loss() -> None:
    target = _target(lucid.float32, [_GT])
    matcher, sampler = Matcher(0.5, 0.3), BalancedPositiveNegativeSampler(16, 0.5)
    boxes, labels, regression, _ = select_training_samples(
        [lucid.tensor([_NEAR, _BETWEEN, _FAR])],
        [target],
        matcher,
        sampler,
        (10.0, 10.0, 5.0, 5.0),
        lucid.float32,
    )
    assert _BETWEEN not in boxes[0].tolist()
    assert labels[0].tolist() == [1, 0, 1]  # near, far, the appended ground truth
    assert int(regression[0].shape[0]) == 3


def _rcnn_losses(boxes: list[list[float]], gt: list[list[float]], half: bool) -> tuple[Tensor, ...]:
    dtype = lucid.float16 if half else lucid.float32
    stub = SimpleNamespace(
        config=SimpleNamespace(fg_iou_thresh=0.5, bbox_reg_iou_thresh=0.6),
        _num_classes=2,
        _classifier_loss=lambda logits, labels: lucid.nn.functional.cross_entropy(logits, labels),
    )
    logits, deltas = _head(len(boxes), 3, dtype), _head(len(boxes), 8, dtype)
    cls_loss, reg_loss = RCNNForObjectDetection._stage_losses(
        stub,  # type: ignore[arg-type]
        logits,
        deltas,
        lucid.tensor(boxes, dtype=dtype),
        _target(dtype, gt),
    )
    return cls_loss, reg_loss, deltas


@pytest.mark.parametrize("gt", [[_GT], []], ids=["no-near-proposal", "no-object"])
def test_rcnn_zero_box_loss_has_the_dtype_of_a_nonzero_one(gt: list[list[float]]) -> None:
    _, near, _ = _rcnn_losses([_NEAR, _FAR], [_GT], half=True)
    _, none, deltas = _rcnn_losses([_FAR, _FAR], gt, half=True)
    assert none.dtype == near.dtype == lucid.float16
    assert none.item() == 0.0 and none.requires_grad
    none.backward()
    assert deltas.grad is not None and float(deltas.grad.abs().sum().item()) == 0.0


@pytest.mark.parametrize("gt_dtype", [lucid.float16, lucid.float32], ids=["half", "float"])
def test_box_head_zero_box_loss(gt_dtype: lucid.dtype) -> None:
    def box_loss(labels: list[int]) -> tuple[Tensor, Tensor]:
        deltas = _head(2, 8)
        targets = lucid.zeros(2, 4, dtype=gt_dtype)
        _, loss = fastrcnn_loss(_head(2, 2), deltas, [lucid.tensor(labels)], [targets])
        return loss, deltas

    near, _ = box_loss([1, 0])
    none, deltas = box_loss([0, 0])
    assert none.dtype == near.dtype and none.item() == 0.0 and none.requires_grad
    none.backward()
    assert deltas.grad is not None


@pytest.mark.parametrize("gt_dtype", [lucid.float16, lucid.float32], ids=["half", "float"])
def test_rpn_zero_box_loss(gt_dtype: lucid.dtype) -> None:
    anchors = [lucid.tensor([_NEAR, _FAR])]

    def box_loss(gt: list[list[float]]) -> tuple[Tensor, Tensor]:
        logits, deltas = _head(1, 2).reshape(1, 2, 1, 1), _head(1, 8).reshape(1, 8, 1, 1)
        _, loss = rpn_loss(
            [logits],
            [deltas],
            anchors,
            [_target(gt_dtype, gt)],
            Matcher(0.7, 0.3),
            BalancedPositiveNegativeSampler(4, 0.5),
            (400, 400),
        )
        return loss, deltas

    near, _ = box_loss([_GT])
    none, deltas = box_loss([])
    assert none.dtype == lucid.float16 and none.item() == 0.0 and none.requires_grad
    assert near.dtype == lucid.promote_types(lucid.float16, gt_dtype)


@pytest.mark.parametrize("gt_dtype", [lucid.float16, lucid.float32], ids=["half", "float"])
@pytest.mark.parametrize("low", [0.5, 0.1], ids=["background", "ignored"])
def test_fast_rcnn_zero_box_loss(gt_dtype: lucid.dtype, low: float) -> None:
    def box_loss(proposals: list[list[float]]) -> tuple[Tensor, Tensor]:
        logits, deltas = _head(2, 3), _head(2, 8)

        def assign(props: Tensor, gt: Tensor, gt_labels: Tensor) -> tuple[Tensor, Tensor]:
            matched, labels = _label_proposals(props, gt, gt_labels, Matcher(0.5, low))
            return labels, gt[matched]

        stub = SimpleNamespace(
            _num_classes=2,
            _bbox_weights=(10.0, 10.0, 5.0, 5.0),
            _assign_proposals=assign,
            _sample_proposals=lambda labels: lucid.arange(int(labels.shape[0])),
        )
        loss = FastRCNNForObjectDetection._compute_loss(
            stub,  # type: ignore[arg-type]
            [lucid.tensor(proposals, dtype=lucid.float16)],
            logits,
            deltas,
            [_target(gt_dtype, [_GT])],
        )
        return loss, deltas

    near, _ = box_loss([_NEAR, _FAR])
    none, deltas = box_loss([_FAR, _FAR])
    assert none.dtype == near.dtype
    none.backward()
    assert deltas.grad is not None


@pytest.mark.parametrize("masks", [True, False], ids=["no-positive", "no-masks"])
def test_mask_zero_loss(masks: bool) -> None:
    logits = _head(2 * 2 * 4 * 4, 1).reshape(2, 2, 4, 4)
    near = maskrcnn_loss(logits, lucid.tensor([1, 0]), lucid.zeros(2, 4, 4, dtype=lucid.float16))
    target = _target(lucid.float32, [_GT])
    if masks:
        target["masks"] = lucid.zeros(1, 400, 400)
    none = MaskRCNNForObjectDetection._mask_loss(
        SimpleNamespace(),  # type: ignore[arg-type]
        logits,
        [lucid.tensor([_FAR, _FAR])],
        [lucid.tensor([0, 0])],
        [lucid.tensor([0, 0])],
        [target],
    )
    assert none.dtype == near.dtype and none.item() == 0.0
    # No RoI to match stays in the graph; no mask to match at all supervises nothing.
    assert none.requires_grad is masks
