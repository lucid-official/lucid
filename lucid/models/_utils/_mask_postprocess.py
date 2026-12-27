"""Inference of the mask-classification segmenters (MaskFormer and Mask2Former).

Both predict ``N`` queries, each with a class distribution and a mask, and turn
them into the three results the same way: semantic (marginalise the queries),
instance (the best query-class pairs) and panoptic (one segment per pixel).
The rules are those of the released image processors.
"""

from collections.abc import Collection
from typing import ClassVar, Literal

import lucid
import lucid.nn.functional as F
from lucid._dtype import _float32_or_wider
from lucid._tensor.tensor import Tensor
from lucid.models._output import MaskClassificationOutput
from lucid.models._utils._box_dtype import _box_coords
from lucid.models._utils._common import host_floats, host_ints
from lucid.models._utils._detection_results import (
    check_per_image,
    detection_result,
    panoptic_result,
)

__all__ = ["MaskClassificationPostprocessMixin", "SegmentationMode"]

SegmentationMode = Literal["semantic", "instance", "panoptic"]

# The published panoptic configurations keep a query above 0.8 confidence and a
# segment that holds more than 0.8 of its mask; instance inference has no score
# cut, only the number of pairs it takes.
_PANOPTIC_SCORE_THRESH = 0.8
_INSTANCE_SCORE_THRESH = 0.0


def _resize(maps: Tensor, size: tuple[int, int], mode: str = "bilinear") -> Tensor:
    """``(K, h, w)`` maps at ``size``; an empty stack keeps its shape contract."""
    if int(maps.shape[0]) == 0:
        return maps.new_zeros(0, size[0], size[1])
    align = False if mode == "bilinear" else None
    return F.interpolate(maps.unsqueeze(0), size=size, mode=mode, align_corners=align)[0]


def _semantic(
    class_logits: Tensor, mask_logits: Tensor, image_sizes: list[tuple[int, int]]
) -> list[dict[str, Tensor]]:
    """Per-pixel class scores ``sum_n p_n(c) m_n``, resized, then arg-maxed."""
    n, h, w = (int(d) for d in mask_logits.shape[1:])
    probs = F.softmax(class_logits, dim=-1)[:, :, :-1].permute(0, 2, 1)  # (B, K, N)
    masks = F.sigmoid(mask_logits).reshape(int(mask_logits.shape[0]), n, h * w)
    seg = lucid.matmul(probs, masks).reshape(int(probs.shape[0]), int(probs.shape[1]), h, w)
    results: list[dict[str, Tensor]] = []
    for i, size in enumerate(image_sizes):
        scores = _resize(seg[i], size)
        results.append({"segmentation": scores.argmax(dim=0).long(), "scores": scores})
    return results


def _tight_boxes(masks: Tensor) -> Tensor:
    """``(K, 4)`` xyxy pixel boxes around ``(K, H, W)`` binary masks, none empty."""
    k, h, w = (int(d) for d in masks.shape)
    masks = _box_coords(masks)  # pixel indices: half is off by up to 3 px
    xs = lucid.arange(w, device=masks.device.type).to(masks.dtype)
    ys = lucid.arange(h, device=masks.device.type).to(masks.dtype)
    cols = masks.max(dim=1).values  # (K, W)
    rows = masks.max(dim=2).values  # (K, H)
    x1 = lucid.where(cols > 0, xs, lucid.full_like(cols, float(w))).min(dim=1).values
    y1 = lucid.where(rows > 0, ys, lucid.full_like(rows, float(h))).min(dim=1).values
    x2 = (cols * (xs + 1.0)).max(dim=1).values
    y2 = (rows * (ys + 1.0)).max(dim=1).values
    return lucid.stack([x1, y1, x2, y2], dim=1).reshape(k, 4)


def _instances(
    class_logits: Tensor,
    mask_logits: Tensor,
    size: tuple[int, int],
    score_thresh: float,
    mask_thresh: float,
    max_detections: int | None,
) -> dict[str, Tensor]:
    """One image's best ``(query, class)`` pairs with their binary masks.

    As many pairs as there are queries, fewer under ``max_detections``.

    A pair scores its class probability times the mean foreground probability
    inside the mask.
    """
    num_classes = int(class_logits.shape[-1]) - 1
    pairs = F.softmax(class_logits, dim=-1)[:, :-1].reshape(-1)
    count = int(class_logits.shape[0])  # the released processors keep one per query
    if max_detections is not None:
        count = min(count, max_detections)
    top_scores, top = lucid.topk(pairs, count)
    query = top // num_classes
    labels = top % num_classes

    prob = F.sigmoid(mask_logits[query])  # (K, h, w)
    binary = (prob > mask_thresh).to(prob.dtype)
    k, pixels = int(binary.shape[0]), int(binary.shape[1]) * int(binary.shape[2])
    flat = binary.reshape(k, pixels)  # not -1: k is 0 under max_detections=0
    quality = (prob.reshape(k, pixels) * flat).sum(dim=1) / (flat.sum(dim=1) + 1e-6)
    scores = top_scores * quality
    masks = (_resize(binary, size, "nearest") > 0.5).to(prob.dtype)

    areas = host_floats(masks.reshape(k, size[0] * size[1]).sum(dim=1))
    values = host_floats(scores)
    kept = [i for i in range(k) if areas[i] > 0 and values[i] >= score_thresh]
    kept.sort(key=lambda i: -values[i])
    index = lucid.tensor(kept, dtype=lucid.int64, device=scores.device.type)
    masks = masks[index]
    return detection_result(_tight_boxes(masks), scores[index], labels[index], masks.unsqueeze(1))


def _panoptic(
    class_logits: Tensor,
    mask_logits: Tensor,
    size: tuple[int, int],
    score_thresh: float,
    mask_thresh: float,
    overlap_thresh: float,
    label_ids_to_fuse: Collection[int],
) -> dict[str, Tensor]:
    """One image's segment map, each pixel to the best score-weighted mask."""
    num_classes = int(class_logits.shape[-1]) - 1
    best = F.softmax(class_logits, dim=-1).max(dim=-1)
    query_scores = host_floats(best.values)
    query_labels = host_ints(best.indices)
    kept = [
        n
        for n, (score, label) in enumerate(zip(query_scores, query_labels, strict=True))
        if label != num_classes and score > score_thresh
    ]
    dev = class_logits.device.type
    segmentation = lucid.zeros(size, dtype=lucid.int64, device=dev)
    labels: list[int] = []
    scores: list[float] = []
    if kept:
        index = lucid.tensor(kept, dtype=lucid.int64, device=dev)
        probs = _resize(F.sigmoid(mask_logits[index]), size)
        probs = probs * best.values[index].reshape(-1, 1, 1)
        owner = probs.argmax(dim=0)
        fused: dict[int, int] = {}
        for k, query in enumerate(kept):
            assigned = owner == k
            area = int(assigned.long().sum().item())
            original = int((probs[k] >= mask_thresh).long().sum().item())
            if area == 0 or original == 0 or not area / original > overlap_thresh:
                continue
            label = query_labels[query]
            segment = fused.get(label)
            if segment is None:
                labels.append(label)
                scores.append(query_scores[query])
                segment = len(labels)
                if label in label_ids_to_fuse:
                    fused[label] = segment
            segmentation = lucid.where(
                assigned, lucid.full_like(segmentation, segment), segmentation
            )
    return panoptic_result(
        segmentation,
        lucid.tensor(labels, dtype=lucid.int64, device=dev),
        lucid.tensor(scores, dtype=class_logits.dtype, device=dev),
    )


class MaskClassificationPostprocessMixin:
    """``postprocess`` shared by the mask-classification segmenters.

    A family mixes this into its model and says at which resolution the
    released processor works on the mask logits.
    """

    #: Whether the released processor upsamples the mask logits to the network
    #: input before anything else (Mask2Former) or works on them as predicted
    #: (MaskFormer).
    _masks_at_input_size: ClassVar[bool] = False

    @lucid.no_grad()
    def postprocess(
        self,
        output: MaskClassificationOutput,
        image_sizes: list[tuple[int, int]],
        *,
        mode: SegmentationMode = "semantic",
        score_thresh: float | None = None,
        mask_thresh: float = 0.5,
        overlap_thresh: float = 0.8,
        max_detections: int | None = None,
        label_ids_to_fuse: Collection[int] = (),
    ) -> list[dict[str, Tensor]]:
        r"""Turn a forward output into semantic, instance or panoptic results.

        Parameters
        ----------
        output : MaskClassificationOutput
            The result of ``forward``, holding the per-query class and mask
            logits.
        image_sizes : list[tuple[int, int]]
            ``(H, W)`` of each image's result, one per image of the batch.
        mode : {"semantic", "instance", "panoptic"}, default="semantic"
            Which result to build.
        score_thresh : float or None, default=None
            Instance: smallest score kept (``None`` is 0.0, the published
            configuration has no cut).  Panoptic: a query's class probability
            has to exceed it (``None`` is 0.8).  Unused for semantic.
        mask_thresh : float, default=0.5
            Probability above which a pixel belongs to a mask.
        overlap_thresh : float, default=0.8
            Panoptic: a segment is dropped unless the pixels it wins are more
            than this share of its own mask.
        max_detections : int or None, default=None
            Instance: a cap on the ``(query, class)`` pairs taken per image.  ``None``
            takes as many as there are queries, as the released processors do.
        label_ids_to_fuse : Collection[int], default=()
            Panoptic: class ids that form one segment per image however many
            queries predict them (the "stuff" classes).

        Returns
        -------
        list[dict[str, Tensor]]
            One dict per image, on the model's device.

            - semantic: ``"segmentation"`` ``(H, W)`` int64 class ids and
              ``"scores"`` ``(num_classes, H, W)``.
            - instance: ``"boxes"`` ``(K, 4)`` xyxy around each mask,
              ``"scores"``, int64 ``"labels"`` and binary ``"masks"``
              ``(K, 1, H, W)``, best first, as Mask R-CNN returns.
            - panoptic: ``"segmentation"`` ``(H, W)`` int64 segment ids
              (0 is no segment), and ``"labels"`` and ``"scores"`` of length
              ``K``; segment ``i + 1`` has ``labels[i]`` and ``scores[i]``.

        Raises
        ------
        ValueError
            On an unknown ``mode``, a wrong number of ``image_sizes``, or an
            output without query logits.

        Examples
        --------
        >>> import lucid
        >>> from lucid.models.vision.maskformer import maskformer_resnet50
        >>> model = maskformer_resnet50(
        ...     backbone_layers=(1, 1, 1, 1), d_model=32, n_head=4,
        ...     dim_feedforward=32, num_decoder_layers=1, num_queries=4,
        ...     fpn_out_channels=32, num_classes=3).eval()
        >>> out = model(lucid.randn(1, 3, 64, 64))
        >>> [sorted(r) for r in model.postprocess(out, [(48, 80)])]
        [['scores', 'segmentation']]
        >>> result = model.postprocess(out, [(48, 80)], mode="instance")[0]
        >>> result["masks"].shape[1:]
        (1, 48, 80)
        """
        if mode not in ("semantic", "instance", "panoptic"):
            raise ValueError(f"mode must be 'semantic', 'instance' or 'panoptic', got {mode!r}")
        class_logits, mask_logits = self._query_logits(output, image_sizes)
        if mode == "semantic":
            results = _semantic(class_logits, mask_logits, image_sizes)
        elif mode == "instance":
            thresh = _INSTANCE_SCORE_THRESH if score_thresh is None else score_thresh
            results = [
                _instances(c, m, size, thresh, mask_thresh, max_detections)
                for c, m, size in zip(class_logits, mask_logits, image_sizes, strict=True)
            ]
        else:
            thresh = _PANOPTIC_SCORE_THRESH if score_thresh is None else score_thresh
            results = [
                _panoptic(c, m, size, thresh, mask_thresh, overlap_thresh, label_ids_to_fuse)
                for c, m, size in zip(class_logits, mask_logits, image_sizes, strict=True)
            ]
        dtype = output.logits.dtype
        return [
            {k: v.to(dtype) if v.is_floating_point() and k != "boxes" else v for k, v in r.items()}
            for r in results
        ]

    def _query_logits(
        self, output: MaskClassificationOutput, image_sizes: list[tuple[int, int]]
    ) -> tuple[Tensor, Tensor]:
        """The query logits in float32 or wider, masks at the resolution the family uses."""
        class_logits = output.class_queries_logits
        mask_logits = output.masks_queries_logits
        if class_logits is None or mask_logits is None:
            raise ValueError(
                f"{type(self).__name__}.postprocess needs class_queries_logits and "
                "masks_queries_logits, which its forward returns"
            )
        check_per_image(type(self).__name__, int(class_logits.shape[0]), image_sizes=image_sizes)
        work = _float32_or_wider(class_logits.dtype)
        class_logits, mask_logits = class_logits.to(work), mask_logits.to(work)
        if self._masks_at_input_size:
            height, width = (int(d) for d in output.logits.shape[2:])
            mask_logits = F.interpolate(
                mask_logits, size=(height, width), mode="bilinear", align_corners=False
            )
        return class_logits, mask_logits
