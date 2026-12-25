"""Validation of detection and segmentation training targets.

A class id outside a detector's range, a box/label count mismatch or a box
of no area does not fail on its own: the loss is built from it, or from
nothing, and the run trains on the wrong thing.  Every detector calls one of
these before it changes any state; each also holds the per-image inputs to
one entry per image
(:func:`~lucid.models._utils._detection_results.check_per_image`).

Each check gathers a whole batch's values into one host read, made outside
any active compile trace: a compiled program checks the values of the call
it was traced from, as the index guards do, and keeps compiling.
"""

import math
from collections.abc import Mapping, Sequence, Sized

import lucid
from lucid import _promotion
from lucid._tensor.tensor import Tensor
from lucid.models._utils._common import host_floats, host_rows
from lucid.models._utils._detection_results import check_per_image
from lucid.nn.functional._index_checks import _host_read

__all__ = ["check_box_targets", "check_mask_targets", "check_class_map"]


def _name(owner: object) -> str:
    return owner if isinstance(owner, str) else type(owner).__name__


def _refused(owner: object, problem: str) -> ValueError:
    """The one exception a bad target raises, of whatever kind the fault is."""
    return ValueError(f"{_name(owner)}: {problem}")


def _mapping(owner: object, index: int, target: object) -> Mapping[object, object]:
    if not isinstance(target, Mapping):
        raise _refused(
            owner, f"targets[{index}] must be a mapping, got {type(target).__name__}"
        )
    return target


def _field(owner: object, index: int, target: Mapping[object, object], name: str) -> Tensor:
    value = target.get(name)
    if not isinstance(value, Tensor):
        raise _refused(
            owner, f"targets[{index}][{name!r}] must be a Tensor, got {type(value).__name__}"
        )
    return value


def _check_labels(owner: object, index: int, labels: Tensor) -> int:
    """``labels`` is a 1-D integer tensor; returns its length."""
    if labels.ndim != 1 or not _promotion.is_integer(labels._impl.dtype):
        raise _refused(
            owner,
            f"targets[{index}]['labels'] must be a 1-D integer tensor, "
            f"got shape {tuple(labels.shape)} of {labels.dtype}",
        )
    return int(labels.shape[0])


def _check_masks(owner: object, index: int, masks: Tensor, count: int) -> None:
    if masks.ndim != 3 or int(masks.shape[0]) != count:
        raise _refused(
            owner,
            f"targets[{index}]['masks'] must have shape ({count}, H, W), got {tuple(masks.shape)}",
        )


def _check_id(owner: object, index: int, value: int, ids: range) -> None:
    if value not in ids:
        raise _refused(
            owner,
            f"targets[{index}]['labels'] holds class id {value}; "
            f"valid ids are {ids.start} to {ids.stop - 1}",
        )


def _box_block(owner: object, index: int, target: object) -> Tensor | None:
    """One image's ``(M, 5)`` rows of box and class id, or ``None`` for no values."""
    mapping = _mapping(owner, index, target)
    boxes = _field(owner, index, mapping, "boxes")
    labels = _field(owner, index, mapping, "labels")
    if boxes.ndim != 2 or int(boxes.shape[1]) != 4:
        raise _refused(
            owner, f"targets[{index}]['boxes'] must have shape (M, 4), got {tuple(boxes.shape)}"
        )
    count = _check_labels(owner, index, labels)
    if int(boxes.shape[0]) != count:
        raise _refused(
            owner,
            f"targets[{index}] has {int(boxes.shape[0])} boxes but {count} labels; "
            "each box needs exactly one label",
        )
    masks = mapping.get("masks")
    if isinstance(masks, Tensor):
        _check_masks(owner, index, masks, count)
    # A meta-device (shape-only) pass has no values to check.
    if count == 0 or boxes._impl.is_phantom:
        return None
    ids = labels.to(device=boxes.device.type).to(dtype=lucid.float32).reshape(count, 1)
    return lucid.cat([boxes.detach().to(dtype=lucid.float32), ids], dim=1)


def _stack(blocks: list[Tensor]) -> Tensor:
    device = blocks[0].device.type
    return lucid.cat([b.to(device=device) for b in blocks], dim=0)


def check_box_targets(
    owner: object,
    batch: int,
    targets: Sequence[object] | None,
    ids: range,
    proposals: Sized | None = None,
) -> None:
    """Refuse box targets a detector would train on wrongly.

    Parameters
    ----------
    owner : object
        The model, or its name, for the message.
    batch : int
        Number of images in the input batch.
    targets : sequence or None
        One mapping per image with ``"boxes"`` ``(M, 4)`` ``xyxy`` and
        ``"labels"`` ``(M,)`` integer; ``"masks"``, when present, holds
        ``M`` masks.  ``None`` (inference) checks only ``proposals``.
    ids : range
        The family's foreground class ids.
    proposals : sized, optional
        Per-image proposals, held to one entry per image like ``targets``.

    Raises
    ------
    ValueError
        For a list that is not one entry per image, a target of the wrong
        kind or shape, a count mismatch, a box that is not finite with
        positive width and height, or a class id outside ``ids``.  The
        message names the image.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._targets import check_box_targets
    >>> target = {"boxes": lucid.tensor([[0.0, 0.0, 4.0, 4.0]]), "labels": lucid.tensor([2])}
    >>> check_box_targets("detector", 1, [target], range(3))
    >>> check_box_targets("detector", 1, [target], range(2))
    Traceback (most recent call last):
        ...
    ValueError: detector: targets[0]['labels'] holds class id 2; valid ids are 0 to 1
    """
    check_per_image(_name(owner), batch, proposals=proposals, targets=targets)
    if targets is None:
        return
    blocks: list[Tensor] = []
    owners: list[int] = []
    for i, target in enumerate(targets):
        block = _box_block(owner, i, target)
        if block is not None:
            blocks.append(block)
            owners.extend([i] * int(block.shape[0]))
    if not blocks:
        return
    stacked = _stack(blocks)
    rows = _host_read(lambda: host_rows(stacked))
    for i, (x1, y1, x2, y2, label) in zip(owners, rows, strict=True):
        if not (all(map(math.isfinite, (x1, y1, x2, y2))) and x2 > x1 and y2 > y1):
            raise _refused(
                owner,
                f"targets[{i}]['boxes'] holds [{x1:g}, {y1:g}, {x2:g}, {y2:g}]; "
                "a box is finite xyxy with x2 > x1 and y2 > y1",
            )
        _check_id(owner, i, int(label), ids)


def check_mask_targets(
    owner: object, batch: int, targets: Sequence[object] | None, ids: range
) -> None:
    """Refuse per-segment targets (``"labels"`` ``(M,)``, ``"masks"`` ``(M, H, W)``).

    Parameters
    ----------
    owner : object
        The model, or its name, for the message.
    batch : int
        Number of images in the input batch.
    targets : sequence or None
        One mapping per image; ``None`` is inference.
    ids : range
        The model's class ids.

    Raises
    ------
    ValueError
        For a list that is not one entry per image, a target of the wrong
        kind or shape, a count mismatch or a class id outside ``ids``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._targets import check_mask_targets
    >>> target = {"labels": lucid.tensor([0]), "masks": lucid.ones(1, 4, 4)}
    >>> check_mask_targets("segmenter", 1, [target], range(2))
    """
    check_per_image(_name(owner), batch, targets=targets)
    if targets is None:
        return
    blocks: list[Tensor] = []
    owners: list[int] = []
    for i, target in enumerate(targets):
        mapping = _mapping(owner, i, target)
        labels = _field(owner, i, mapping, "labels")
        count = _check_labels(owner, i, labels)
        _check_masks(owner, i, _field(owner, i, mapping, "masks"), count)
        if count and not labels._impl.is_phantom:
            blocks.append(labels.to(dtype=lucid.float32))
            owners.extend([i] * count)
    if not blocks:
        return
    stacked = _stack(blocks)
    for i, label in zip(owners, _host_read(lambda: host_floats(stacked)), strict=True):
        _check_id(owner, i, int(label), ids)


def check_class_map(owner: object, masks: object, *, batch: int, num_classes: int) -> None:
    """Refuse a ``(B, H, W)`` class map that names a class the model lacks.

    Ids run from 0 to ``num_classes - 1``.  A pixel is ignored when its id
    is negative, or is 255 and 255 is not itself a class.

    Parameters
    ----------
    owner : object
        The model, or its name, for the message.
    masks : object
        The integer class map.
    batch : int
        Number of images in the input batch.
    num_classes : int
        Number of foreground classes.

    Raises
    ------
    ValueError
        For a map of the wrong kind, shape or dtype, or an id outside the
        range that is not an ignore value.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._targets import check_class_map
    >>> check_class_map("segmenter", lucid.tensor([[[0, 1], [255, -1]]]), batch=1, num_classes=2)
    """
    if not isinstance(masks, Tensor):
        raise _refused(
            owner, f"targets['masks'] must be a Tensor, got {type(masks).__name__}"
        )
    shaped = masks.ndim == 3 and int(masks.shape[0]) == batch
    if not (shaped and _promotion.is_integer(masks._impl.dtype)):
        raise _refused(
            owner,
            f"targets['masks'] must be an integer tensor of shape ({batch}, H, W), "
            f"got shape {tuple(masks.shape)} of {masks.dtype}",
        )
    if masks._impl.is_phantom:
        return
    wrong = masks >= num_classes
    if num_classes <= 255:
        wrong = wrong & (masks != 255)
    if not _host_read(lambda: bool(wrong.any().item())):
        return
    # The refusal reads again to name the image and the id.
    values = _host_read(lambda: host_floats((masks * wrong).reshape(batch, -1).max(dim=1).values))
    image = next(i for i, value in enumerate(values) if value > 0)
    raise _refused(
        owner,
        f"targets['masks'][{image}] holds class id {int(values[image])}; "
        f"valid ids are 0 to {num_classes - 1} (negative or 255 is ignored)",
    )
