"""JiT — Just image Transformers: denoising models that denoise.

Li and He, arXiv:2511.13720, 2025.  A plain Transformer on pixel patches
predicts the clean image, is trained with a velocity-space loss and samples
with Heun's method, without a tokenizer, a VAE or any pretraining.
"""

from lucid.models.generative.jit._config import JiTConfig
from lucid.models.generative.jit._model import JiTForImageGeneration, JiTModel, JiTOutput
from lucid.models.generative.jit._weights import (
    JiTBase16Weights,
    JiTBase32Weights,
    JiTHuge16Weights,
    JiTHuge32Weights,
    JiTLarge16Weights,
    JiTLarge32Weights,
)
from lucid.models.generative.jit._pretrained import (
    jit_base_16,
    jit_base_32,
    jit_base_64,
    jit_large_16,
    jit_large_32,
    jit_huge_16,
    jit_huge_32,
    jit_giant_16,
    jit_giant_32,
    jit_base_16_gen,
    jit_base_32_gen,
    jit_base_64_gen,
    jit_large_16_gen,
    jit_large_32_gen,
    jit_huge_16_gen,
    jit_huge_32_gen,
    jit_giant_16_gen,
    jit_giant_32_gen,
)

__all__ = [
    "JiTBase16Weights",
    "JiTBase32Weights",
    "JiTLarge16Weights",
    "JiTLarge32Weights",
    "JiTHuge16Weights",
    "JiTHuge32Weights",
    "JiTConfig",
    "JiTModel",
    "JiTForImageGeneration",
    "JiTOutput",
    "jit_base_16",
    "jit_base_32",
    "jit_base_64",
    "jit_large_16",
    "jit_large_32",
    "jit_huge_16",
    "jit_huge_32",
    "jit_giant_16",
    "jit_giant_32",
    "jit_base_16_gen",
    "jit_base_32_gen",
    "jit_base_64_gen",
    "jit_large_16_gen",
    "jit_large_32_gen",
    "jit_huge_16_gen",
    "jit_huge_32_gen",
    "jit_giant_16_gen",
    "jit_giant_32_gen",
]
