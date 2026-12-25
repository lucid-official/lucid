"""Pretrained-weight declarations for the JiT family.

The authors release six checkpoints, ``B``, ``L`` and ``H`` at 256 and 512
pixels, under the MIT licence.  Each is the averaged copy of the weights that
the release's own sampler uses, renamed to Lucid's keys with the bytes
unchanged and re-hosted under the ``lucid-dl`` org.  ``B/64`` and the giant
models were never released.

A JiT works on pixels: ``generate`` returns images of about ``[-1, 1]`` and
needs no decoder.
"""

from lucid.utils.transforms import ImageClassification
from lucid.weights import HUB_BASE, WeightEntry, WeightsEnum, register_weights

__all__ = [
    "JiTBase16Weights",
    "JiTBase32Weights",
    "JiTLarge16Weights",
    "JiTLarge32Weights",
    "JiTHuge16Weights",
    "JiTHuge32Weights",
]


def _entry(
    slug: str,
    size: int,
    sha256: str,
    params: int,
    metrics: tuple[float, float],
    heads: int,
    start: int,
) -> WeightEntry:
    """The manifest of one checkpoint; the six differ in these numbers only.

    ``metrics`` is the FID and the inception score.  ``heads`` and ``start``
    (the block the class tokens enter at) show in no tensor shape, so the
    loader checks them against the model's config.
    """
    tag = f"IMAGENET1K_{size}"
    # Images in [-1, 1], the range the model trains on and samples in.
    half = (0.5, 0.5, 0.5)
    return WeightEntry(
        url=f"{HUB_BASE}/{slug}/resolve/main/{tag}/model.safetensors",
        sha256=sha256,
        num_classes=1000,
        transforms=ImageClassification(crop_size=size, resize_size=size, mean=half, std=half),
        meta={
            "tag": tag,
            "source": "https://github.com/LTH14/JiT",
            "license": "mit",
            "num_params": params,
            "metrics": {"imagenet-1k": {"fid": metrics[0], "inception score": metrics[1]}},
        },
        requires_config={"num_heads": heads, "in_context_start": start, "sample_size": size},
    )


@register_weights("jit_base_16")
@register_weights("jit_base_16_gen")
class JiTBase16Weights(WeightsEnum):
    r"""Pretrained weights for :func:`lucid.models.jit_base_16`.

    Attributes
    ----------
    IMAGENET1K_256 : WeightEntry
        ``B/16`` trained on ImageNet at 256 pixels.
    DEFAULT : WeightEntry
        Alias for :attr:`IMAGENET1K_256`.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025, Table 7: FID 3.66 and inception
    score 275.1 over 50000 samples, with 50 Heun steps and guidance
    3.0 on times in ``(0.1, 1)``, the factory's defaults.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTBase16Weights
    >>> JiTBase16Weights.DEFAULT.num_classes
    1000
    """

    IMAGENET1K_256 = _entry(
        "jit-base-16",
        256,
        "c202f90c7c091be6c7c066a805af3440af88daa11035ddda17cd4eb4b15b9704",
        params=131_123_712,
        metrics=(3.66, 275.1),
        heads=12,
        start=4,
    )
    DEFAULT = IMAGENET1K_256


@register_weights("jit_base_32")
@register_weights("jit_base_32_gen")
class JiTBase32Weights(WeightsEnum):
    r"""Pretrained weights for :func:`lucid.models.jit_base_32`.

    Attributes
    ----------
    IMAGENET1K_512 : WeightEntry
        ``B/32`` trained on ImageNet at 512 pixels.
    DEFAULT : WeightEntry
        Alias for :attr:`IMAGENET1K_512`.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025, Table 8: FID 4.02 and inception
    score 271.0 over 50000 samples, with 50 Heun steps and guidance
    3.0 on times in ``(0.1, 1)``, the factory's defaults.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTBase32Weights
    >>> JiTBase32Weights.DEFAULT.num_classes
    1000
    """

    IMAGENET1K_512 = _entry(
        "jit-base-32",
        512,
        "e33ad34d463f5e16f284629db7f7ffc3e548593c2c21c289c0a2b5a4acb70bdb",
        params=133_190_400,
        metrics=(4.02, 271.0),
        heads=12,
        start=4,
    )
    DEFAULT = IMAGENET1K_512


@register_weights("jit_large_16")
@register_weights("jit_large_16_gen")
class JiTLarge16Weights(WeightsEnum):
    r"""Pretrained weights for :func:`lucid.models.jit_large_16`.

    Attributes
    ----------
    IMAGENET1K_256 : WeightEntry
        ``L/16`` trained on ImageNet at 256 pixels.
    DEFAULT : WeightEntry
        Alias for :attr:`IMAGENET1K_256`.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025, Table 7: FID 2.36 and inception
    score 298.5 over 50000 samples, with 50 Heun steps and guidance
    2.4 on times in ``(0.1, 1)``, the factory's defaults.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTLarge16Weights
    >>> JiTLarge16Weights.DEFAULT.num_classes
    1000
    """

    IMAGENET1K_256 = _entry(
        "jit-large-16",
        256,
        "72c5b95d7e5f82d12e70fbb0060ec236749a7ad83b275ff9ecc9870d832e6b06",
        params=458_877_664,
        metrics=(2.36, 298.5),
        heads=16,
        start=8,
    )
    DEFAULT = IMAGENET1K_256


@register_weights("jit_large_32")
@register_weights("jit_large_32_gen")
class JiTLarge32Weights(WeightsEnum):
    r"""Pretrained weights for :func:`lucid.models.jit_large_32`.

    Attributes
    ----------
    IMAGENET1K_512 : WeightEntry
        ``L/32`` trained on ImageNet at 512 pixels.
    DEFAULT : WeightEntry
        Alias for :attr:`IMAGENET1K_512`.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025, Table 8: FID 2.53 and inception
    score 299.9 over 50000 samples, with 50 Heun steps and guidance
    2.5 on times in ``(0.1, 1)``, the factory's defaults.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTLarge32Weights
    >>> JiTLarge32Weights.DEFAULT.num_classes
    1000
    """

    IMAGENET1K_512 = _entry(
        "jit-large-32",
        512,
        "d72b094edb1f0898185d51c00ddf5836af5dc5307fe2fa7af0a47424e6d2c125",
        params=461_534_176,
        metrics=(2.53, 299.9),
        heads=16,
        start=8,
    )
    DEFAULT = IMAGENET1K_512


@register_weights("jit_huge_16")
@register_weights("jit_huge_16_gen")
class JiTHuge16Weights(WeightsEnum):
    r"""Pretrained weights for :func:`lucid.models.jit_huge_16`.

    Attributes
    ----------
    IMAGENET1K_256 : WeightEntry
        ``H/16`` trained on ImageNet at 256 pixels.
    DEFAULT : WeightEntry
        Alias for :attr:`IMAGENET1K_256`.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025, Table 7: FID 1.86 and inception
    score 303.4 over 50000 samples, with 50 Heun steps and guidance
    2.2 on times in ``(0.1, 1)``, the factory's defaults.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTHuge16Weights
    >>> JiTHuge16Weights.DEFAULT.num_classes
    1000
    """

    IMAGENET1K_256 = _entry(
        "jit-huge-16",
        256,
        "e15cbd766e969fb48c05aeef89a2651a593610afc4ae15f307c69ee1317b4d33",
        params=952_514_368,
        metrics=(1.86, 303.4),
        heads=16,
        start=10,
    )
    DEFAULT = IMAGENET1K_256


@register_weights("jit_huge_32")
@register_weights("jit_huge_32_gen")
class JiTHuge32Weights(WeightsEnum):
    r"""Pretrained weights for :func:`lucid.models.jit_huge_32`.

    Attributes
    ----------
    IMAGENET1K_512 : WeightEntry
        ``H/32`` trained on ImageNet at 512 pixels.
    DEFAULT : WeightEntry
        Alias for :attr:`IMAGENET1K_512`.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025, Table 8: FID 1.94 and inception
    score 309.1 over 50000 samples, with 50 Heun steps and guidance
    2.3 on times in ``(0.1, 1)``, the factory's defaults.

    Examples
    --------
    >>> from lucid.models.generative.jit import JiTHuge32Weights
    >>> JiTHuge32Weights.DEFAULT.num_classes
    1000
    """

    IMAGENET1K_512 = _entry(
        "jit-huge-32",
        512,
        "ae8a039055eb08434ac5530e91771dbee8563bcc85ff5283d9cfcc6369e894c5",
        params=956_055_616,
        metrics=(1.94, 309.1),
        heads=16,
        start=10,
    )
    DEFAULT = IMAGENET1K_512
