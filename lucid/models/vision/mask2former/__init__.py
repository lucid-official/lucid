"""Mask2Former (Cheng et al., CVPR 2022).

Paper: "Masked-attention Mask Transformer for Universal Image Segmentation"
"""

from lucid.models.vision.mask2former._config import Mask2FormerConfig
from lucid.models.vision.mask2former._model import (
    Mask2FormerForSemanticSegmentation,
    Mask2FormerOutput,
)
from lucid.models.vision.mask2former._pretrained import (
    mask2former_swin_tiny,
    mask2former_swin_small,
    mask2former_swin_base,
    mask2former_swin_large,
)
from lucid.models.vision.mask2former._weights import (
    Mask2FormerSwinTinyWeights,
    Mask2FormerSwinSmallWeights,
    Mask2FormerSwinBaseWeights,
    Mask2FormerSwinLargeWeights,
)

__all__ = [
    "Mask2FormerConfig",
    "Mask2FormerForSemanticSegmentation",
    "Mask2FormerOutput",
    "mask2former_swin_tiny",
    "mask2former_swin_small",
    "mask2former_swin_base",
    "mask2former_swin_large",
    "Mask2FormerSwinTinyWeights",
    "Mask2FormerSwinSmallWeights",
    "Mask2FormerSwinBaseWeights",
    "Mask2FormerSwinLargeWeights",
]
