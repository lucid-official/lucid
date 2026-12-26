"""The dtype box coordinates are computed and returned in.

One rule for every product, square or ratio of coordinates, and for the boxes
a detector hands on: proposals, ``pred_boxes`` and postprocess ``boxes`` are
coordinates, not activations, so a half model holds them in float32.  Its own
module because the box operators, RoI Align and mask pasting all need it, and
the last two cannot import the operators without a cycle.
"""

import lucid
from lucid._tensor.tensor import Tensor

_HALF_DTYPES = (lucid.float16, lucid.bfloat16)


def _box_coords(boxes: Tensor) -> Tensor:
    """``boxes`` in a dtype their coordinates can be held and multiplied in.

    An area passes float16's 65504 at 256 x 256 pixels and int16's 32767 at
    182 x 182, and bfloat16 holds a 300 px coordinate to two pixels.  As the
    reference's box operators do, half goes to float32 and int8 / int16 to
    int32; any other dtype comes back as it is, the same object.  A decode
    widens what it reads through this before doing arithmetic on it.
    """
    if boxes.dtype in _HALF_DTYPES:
        return boxes.to(lucid.float32)
    if boxes.dtype in (lucid.int8, lucid.int16):
        return boxes.to(lucid.int32)
    return boxes


def _given_boxes(proposals: list[Tensor]) -> list[Tensor]:
    """The caller's ``proposals`` as float coordinates: an integer box decodes like a float one."""
    wide = [_box_coords(p) for p in proposals]
    return [p if p.is_floating_point() else p.to(lucid.float32) for p in wide]


def _as_dtype(result: Tensor, out: lucid.dtype) -> Tensor:
    """``result``, computed wide, narrowed when ``out`` is a half dtype."""
    return result.to(out) if out in _HALF_DTYPES else result


def _as_coded(result: Tensor, first: Tensor, second: Tensor) -> Tensor:
    """A coding or loss term computed wide, in its operands' promoted dtype."""
    return _as_dtype(result, lucid.promote_types(first.dtype, second.dtype))


def _as_target(result: Tensor, predicted: lucid.dtype, *truth: Tensor) -> Tensor:
    """A regression target in the dtype the loss is taken in.

    The head's dtype promoted with the ground-truth boxes'.  A tensor of no
    boxes says nothing: ``zeros(0, 4)`` is float32 by default, and must not
    widen the loss of a half batch.
    """
    for boxes in truth:
        if int(boxes.shape[0]) > 0:
            predicted = lucid.promote_types(predicted, boxes.dtype)
    return _as_dtype(result, predicted)
