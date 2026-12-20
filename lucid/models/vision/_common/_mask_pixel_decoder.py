"""The GroupNorm rule MaskFormer and Mask2Former's pixel decoders share.

Both reference pixel decoders normalise every feature map with a 32-group
``GroupNorm`` over the decoder's one working width: ``fpn_out_channels`` for
MaskFormer's FPN, ``d_model`` for Mask2Former's multi-scale deformable
decoder.  The count is fixed by the released checkpoints (the norms carry
per-channel affine parameters, not per-group ones), so what can vary is the
width — and a width 32 does not divide used to be accepted by the config and
refused only by ``GroupNorm`` when the model was built.
"""

from typing import Final

from lucid.models._utils._common import check_divisible

__all__ = ["PIXEL_DECODER_NORM_GROUPS", "check_pixel_decoder_norm_width"]

PIXEL_DECODER_NORM_GROUPS: Final = 32


def check_pixel_decoder_norm_width(owner: str, name: str, width: int) -> None:
    """Refuse a pixel-decoder width the 32-group GroupNorm cannot split.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    name : str
        The config field holding the width.
    width : int
        The width every pixel-decoder GroupNorm normalises.

    Raises
    ------
    ValueError
        If ``width`` is not a positive multiple of :data:`PIXEL_DECODER_NORM_GROUPS`.

    Examples
    --------
    >>> from lucid.models.vision._common._mask_pixel_decoder import check_pixel_decoder_norm_width
    >>> check_pixel_decoder_norm_width("Cfg", "fpn_out_channels", 256)
    >>> check_pixel_decoder_norm_width("Cfg", "fpn_out_channels", 48)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: fpn_out_channels (48) must be divisible by the pixel decoder's GroupNorm group count (32)
    """
    check_divisible(
        owner, name, width, "the pixel decoder's GroupNorm group count", PIXEL_DECODER_NORM_GROUPS
    )
