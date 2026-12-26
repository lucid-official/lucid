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


def _as_coded(result: Tensor, first: Tensor, second: Tensor) -> Tensor:
    """A coding or loss term computed wide, in its operands' promoted dtype."""
    out = lucid.promote_types(first.dtype, second.dtype)
    return result.to(out) if out in _HALF_DTYPES else result
