"""Registry factories for the JiT family.

The nine variants of the paper — ``B/16`` to ``G/32`` — each as a bare
network and as a ``_gen`` model that also carries the objective and the
sampler.  H10 forbids the paper's single-letter sizes, so ``L/16`` is
``jit_large_16``.

``pretrained=True`` loads the checkpoints the authors publish for ``B``, ``L``
and ``H`` at 256 and 512 pixels.  The giant models and ``B/64`` appear in the
paper only, so there it is refused.

The guidance scales are those behind the paper's reported numbers, over the
interval ``(0.1, 1)``; none is published for ``G/32`` or ``B/64``, which are
left unguided.
"""

from dataclasses import replace

import lucid.weights as weights_mod
from lucid.models._registry import register_model
from lucid.models._utils._common import apply_overrides, reject_unavailable_pretrained
from lucid.models.generative.jit._config import JiTConfig
from lucid.models.generative.jit._model import JiTForImageGeneration, JiTModel
from lucid.models.generative.jit._weights import (
    JiTBase16Weights,
    JiTBase32Weights,
    JiTHuge16Weights,
    JiTHuge32Weights,
    JiTLarge16Weights,
    JiTLarge32Weights,
)
from lucid.weights import WeightsEnum

__all__ = [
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

# One config per backbone size at 256 pixels; the others differ from it.
_CFG_BASE_16 = JiTConfig(guidance_scale=3.0, guidance_interval=(0.1, 1.0))
_CFG_BASE_32 = replace(_CFG_BASE_16, sample_size=512, patch_size=32, noise_scale=2.0)
_CFG_BASE_64 = replace(
    _CFG_BASE_32,
    sample_size=1024,
    patch_size=64,
    noise_scale=4.0,
    guidance_scale=1.0,
    guidance_interval=(0.0, 1.0),
)
_CFG_LARGE_16 = replace(
    _CFG_BASE_16, hidden_size=1024, depth=24, num_heads=16, in_context_start=8, guidance_scale=2.4
)
_CFG_LARGE_32 = replace(
    _CFG_LARGE_16, sample_size=512, patch_size=32, noise_scale=2.0, guidance_scale=2.5
)
_CFG_HUGE_16 = replace(
    _CFG_LARGE_16,
    hidden_size=1280,
    depth=32,
    bottleneck_dim=256,
    in_context_start=10,
    dropout=0.2,
    guidance_scale=2.2,
)
_CFG_HUGE_32 = replace(
    _CFG_HUGE_16, sample_size=512, patch_size=32, noise_scale=2.0, guidance_scale=2.3
)
_CFG_GIANT_16 = replace(_CFG_HUGE_16, hidden_size=1664, depth=40)
_CFG_GIANT_32 = replace(
    _CFG_GIANT_16,
    sample_size=512,
    patch_size=32,
    noise_scale=2.0,
    guidance_scale=1.0,
    guidance_interval=(0.0, 1.0),
)


def _loaded[M: JiTModel | JiTForImageGeneration](
    model: M, entry: WeightsEnum | None, name: str
) -> M:
    """``model``, its network filled from ``entry`` when there is one.

    A checkpoint holds the network alone, so both forms of a variant share it.
    """
    if entry is not None:
        network = model.jit if isinstance(model, JiTForImageGeneration) else model
        weights_mod.load_weight_entry(network, entry, name=name)
    return model


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_BASE_16,
    params=131_123_712,
    summary="auto",
)
def jit_base_16(
    pretrained: bool | str = False, *, weights: JiTBase16Weights | None = None, **overrides: object
) -> JiTModel:
    """JiT ``B/16`` — 12 blocks, width 768, 16px patches of a 256px image.

    Parameters
    ----------
    pretrained : bool or str, default=False
        ``True`` or ``"IMAGENET1K_256"`` loads the released ``B/16`` weights.
    weights : JiTBase16Weights or None, optional, keyword-only
        An explicit tag, taking precedence over ``pretrained``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``B/16``.

    Returns
    -------
    JiTModel
        The ``B/16`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  12 blocks, width 768, 12 heads,
    bottleneck 128, class tokens from block 4, noise scale 1; the paper
    reports 131M parameters.  Guidance defaults to 3.0 over ``(0.1, 1)``, the
    scale behind the paper's figure.

    Examples
    --------
    >>> from lucid.models import jit_base_16
    >>> config = jit_base_16().config
    >>> config.depth, config.hidden_size, config.patch_size
    (12, 768, 16)
    """
    entry = weights_mod.resolve_weights(JiTBase16Weights, pretrained, weights)
    return _loaded(JiTModel(apply_overrides(_CFG_BASE_16, overrides)), entry, "jit_base_16")


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_BASE_32,
    params=133_190_400,
    summary="auto",
)
def jit_base_32(
    pretrained: bool | str = False, *, weights: JiTBase32Weights | None = None, **overrides: object
) -> JiTModel:
    """JiT ``B/32`` — 12 blocks, width 768, 32px patches of a 512px image.

    Parameters
    ----------
    pretrained : bool or str, default=False
        ``True`` or ``"IMAGENET1K_512"`` loads the released ``B/32`` weights.
    weights : JiTBase32Weights or None, optional, keyword-only
        An explicit tag, taking precedence over ``pretrained``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``B/32``.

    Returns
    -------
    JiTModel
        The ``B/32`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  12 blocks, width 768, 12 heads,
    bottleneck 128, class tokens from block 4, noise scale 2; the paper
    reports 133M parameters.  Guidance defaults to 3.0 over ``(0.1, 1)``, the
    scale behind the paper's figure.

    Examples
    --------
    >>> from lucid.models import jit_base_32
    >>> config = jit_base_32().config
    >>> config.depth, config.hidden_size, config.patch_size
    (12, 768, 32)
    """
    entry = weights_mod.resolve_weights(JiTBase32Weights, pretrained, weights)
    return _loaded(JiTModel(apply_overrides(_CFG_BASE_32, overrides)), entry, "jit_base_32")


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_BASE_64,
    params=141_457_152,
    summary="auto",
)
def jit_base_64(pretrained: bool = False, **overrides: object) -> JiTModel:
    """JiT ``B/64`` — 12 blocks, width 768, 64px patches of a 1024px image.

    Parameters
    ----------
    pretrained : bool, default=False
        ``True`` raises ``NotImplementedError``: there is no ``B/64`` checkpoint.
    **overrides : object
        :class:`JiTConfig` fields to change from ``B/64``.

    Returns
    -------
    JiTModel
        The ``B/64`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  12 blocks, width 768, 12 heads,
    bottleneck 128, class tokens from block 4, noise scale 4; the paper
    reports 141M parameters.

    ``B/64`` is in the paper only, not in the released code.  No guidance
    scale is published for ``B/64``, so it is left unguided.

    Examples
    --------
    >>> from lucid.models import jit_base_64
    >>> config = jit_base_64().config
    >>> config.depth, config.hidden_size, config.patch_size
    (12, 768, 64)
    """
    if pretrained:
        reject_unavailable_pretrained("jit_base_64")
    return JiTModel(apply_overrides(_CFG_BASE_64, overrides))


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_LARGE_16,
    params=458_877_664,
    summary="auto",
)
def jit_large_16(
    pretrained: bool | str = False, *, weights: JiTLarge16Weights | None = None, **overrides: object
) -> JiTModel:
    """JiT ``L/16`` — 24 blocks, width 1024, 16px patches of a 256px image.

    Parameters
    ----------
    pretrained : bool or str, default=False
        ``True`` or ``"IMAGENET1K_256"`` loads the released ``L/16`` weights.
    weights : JiTLarge16Weights or None, optional, keyword-only
        An explicit tag, taking precedence over ``pretrained``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``L/16``.

    Returns
    -------
    JiTModel
        The ``L/16`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  24 blocks, width 1024, 16 heads,
    bottleneck 128, class tokens from block 8, noise scale 1; the paper
    reports 459M parameters.  Guidance defaults to 2.4 over ``(0.1, 1)``, the
    scale behind the paper's figure.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_large_16", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1)
    >>> model.config.patch_size
    16
    """
    entry = weights_mod.resolve_weights(JiTLarge16Weights, pretrained, weights)
    return _loaded(JiTModel(apply_overrides(_CFG_LARGE_16, overrides)), entry, "jit_large_16")


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_LARGE_32,
    params=461_534_176,
    summary="auto",
)
def jit_large_32(
    pretrained: bool | str = False, *, weights: JiTLarge32Weights | None = None, **overrides: object
) -> JiTModel:
    """JiT ``L/32`` — 24 blocks, width 1024, 32px patches of a 512px image.

    Parameters
    ----------
    pretrained : bool or str, default=False
        ``True`` or ``"IMAGENET1K_512"`` loads the released ``L/32`` weights.
    weights : JiTLarge32Weights or None, optional, keyword-only
        An explicit tag, taking precedence over ``pretrained``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``L/32``.

    Returns
    -------
    JiTModel
        The ``L/32`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  24 blocks, width 1024, 16 heads,
    bottleneck 128, class tokens from block 8, noise scale 2; the paper
    reports 462M parameters.  Guidance defaults to 2.5 over ``(0.1, 1)``, the
    scale behind the paper's figure.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_large_32", sample_size=128, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1)
    >>> model.config.patch_size
    32
    """
    entry = weights_mod.resolve_weights(JiTLarge32Weights, pretrained, weights)
    return _loaded(JiTModel(apply_overrides(_CFG_LARGE_32, overrides)), entry, "jit_large_32")


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_HUGE_16,
    params=952_514_368,
    summary="auto",
)
def jit_huge_16(
    pretrained: bool | str = False, *, weights: JiTHuge16Weights | None = None, **overrides: object
) -> JiTModel:
    """JiT ``H/16`` — 32 blocks, width 1280, 16px patches of a 256px image.

    Parameters
    ----------
    pretrained : bool or str, default=False
        ``True`` or ``"IMAGENET1K_256"`` loads the released ``H/16`` weights.
    weights : JiTHuge16Weights or None, optional, keyword-only
        An explicit tag, taking precedence over ``pretrained``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``H/16``.

    Returns
    -------
    JiTModel
        The ``H/16`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  32 blocks, width 1280, 16 heads,
    bottleneck 256, class tokens from block 10, noise scale 1; the paper
    reports 953M parameters.  Guidance defaults to 2.2 over ``(0.1, 1)``, the
    scale behind the paper's figure.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_huge_16", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1)
    >>> model.config.patch_size
    16
    """
    entry = weights_mod.resolve_weights(JiTHuge16Weights, pretrained, weights)
    return _loaded(JiTModel(apply_overrides(_CFG_HUGE_16, overrides)), entry, "jit_huge_16")


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_HUGE_32,
    params=956_055_616,
    summary="auto",
)
def jit_huge_32(
    pretrained: bool | str = False, *, weights: JiTHuge32Weights | None = None, **overrides: object
) -> JiTModel:
    """JiT ``H/32`` — 32 blocks, width 1280, 32px patches of a 512px image.

    Parameters
    ----------
    pretrained : bool or str, default=False
        ``True`` or ``"IMAGENET1K_512"`` loads the released ``H/32`` weights.
    weights : JiTHuge32Weights or None, optional, keyword-only
        An explicit tag, taking precedence over ``pretrained``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``H/32``.

    Returns
    -------
    JiTModel
        The ``H/32`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  32 blocks, width 1280, 16 heads,
    bottleneck 256, class tokens from block 10, noise scale 2; the paper
    reports 956M parameters.  Guidance defaults to 2.3 over ``(0.1, 1)``, the
    scale behind the paper's figure.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_huge_32", sample_size=128, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1)
    >>> model.config.patch_size
    32
    """
    entry = weights_mod.resolve_weights(JiTHuge32Weights, pretrained, weights)
    return _loaded(JiTModel(apply_overrides(_CFG_HUGE_32, overrides)), entry, "jit_huge_32")


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_GIANT_16,
    params=2_007_130_000,
    summary="auto",
)
def jit_giant_16(pretrained: bool = False, **overrides: object) -> JiTModel:
    """JiT ``G/16`` — 40 blocks, width 1664, 16px patches of a 256px image.

    Parameters
    ----------
    pretrained : bool, default=False
        ``True`` raises ``NotImplementedError``: there is no ``G/16`` checkpoint.
    **overrides : object
        :class:`JiTConfig` fields to change from ``G/16``.

    Returns
    -------
    JiTModel
        The ``G/16`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  40 blocks, width 1664, 16 heads,
    bottleneck 256, class tokens from block 10, noise scale 1; the paper
    reports 2B parameters.

    ``G/16`` is in the paper only, not in the released code.  Guidance
    defaults to 2.2 over ``(0.1, 1)``, the scale the paper's Figure 8 gives.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_giant_16", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1)
    >>> model.config.patch_size
    16
    """
    if pretrained:
        reject_unavailable_pretrained("jit_giant_16")
    return JiTModel(apply_overrides(_CFG_GIANT_16, overrides))


@register_model(
    task="base",
    family="jit",
    model_type="jit",
    model_class=JiTModel,
    default_config=_CFG_GIANT_32,
    params=2_011_555_984,
    summary="auto",
)
def jit_giant_32(pretrained: bool = False, **overrides: object) -> JiTModel:
    """JiT ``G/32`` — 40 blocks, width 1664, 32px patches of a 512px image.

    Parameters
    ----------
    pretrained : bool, default=False
        ``True`` raises ``NotImplementedError``: there is no ``G/32`` checkpoint.
    **overrides : object
        :class:`JiTConfig` fields to change from ``G/32``.

    Returns
    -------
    JiTModel
        The ``G/32`` clean-image predictor.

    Notes
    -----
    Reference: Li and He, arXiv:2511.13720, 2025.  40 blocks, width 1664, 16 heads,
    bottleneck 256, class tokens from block 10, noise scale 2; the paper
    reports 2B parameters.

    ``G/32`` is in the paper only, not in the released code.  No guidance
    scale is published for ``G/32``, so it is left unguided.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_giant_32", sample_size=128, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1)
    >>> model.config.patch_size
    32
    """
    if pretrained:
        reject_unavailable_pretrained("jit_giant_32")
    return JiTModel(apply_overrides(_CFG_GIANT_32, overrides))


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_BASE_16,
    params=131_123_712,
    summary="auto",
)
def jit_base_16_gen(
    pretrained: bool | str = False, *, weights: JiTBase16Weights | None = None, **overrides: object
) -> JiTForImageGeneration:
    """:func:`jit_base_16` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool or str, default=False
        As for :func:`jit_base_16`; the checkpoint holds the network alone.
    weights : JiTBase16Weights or None, optional, keyword-only
        As for :func:`jit_base_16`.
    **overrides : object
        :class:`JiTConfig` fields to change from ``B/16``.

    Returns
    -------
    JiTForImageGeneration
        The ``B/16`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_base_16`, and
    ``generate`` defaults to the ``B/16`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_base_16_gen", sample_size=32, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 32, 32)
    """
    entry = weights_mod.resolve_weights(JiTBase16Weights, pretrained, weights)
    return _loaded(
        JiTForImageGeneration(apply_overrides(_CFG_BASE_16, overrides)), entry, "jit_base_16_gen"
    )


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_BASE_32,
    params=133_190_400,
    summary="auto",
)
def jit_base_32_gen(
    pretrained: bool | str = False, *, weights: JiTBase32Weights | None = None, **overrides: object
) -> JiTForImageGeneration:
    """:func:`jit_base_32` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool or str, default=False
        As for :func:`jit_base_32`; the checkpoint holds the network alone.
    weights : JiTBase32Weights or None, optional, keyword-only
        As for :func:`jit_base_32`.
    **overrides : object
        :class:`JiTConfig` fields to change from ``B/32``.

    Returns
    -------
    JiTForImageGeneration
        The ``B/32`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_base_32`, and
    ``generate`` defaults to the ``B/32`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_base_32_gen", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 64, 64)
    """
    entry = weights_mod.resolve_weights(JiTBase32Weights, pretrained, weights)
    return _loaded(
        JiTForImageGeneration(apply_overrides(_CFG_BASE_32, overrides)), entry, "jit_base_32_gen"
    )


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_BASE_64,
    params=141_457_152,
    summary="auto",
)
def jit_base_64_gen(pretrained: bool = False, **overrides: object) -> JiTForImageGeneration:
    """:func:`jit_base_64` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool, default=False
        As for :func:`jit_base_64`: ``True`` raises ``NotImplementedError``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``B/64``.

    Returns
    -------
    JiTForImageGeneration
        The ``B/64`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_base_64`, and
    ``generate`` defaults to the ``B/64`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_base_64_gen", sample_size=128, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 128, 128)
    """
    if pretrained:
        reject_unavailable_pretrained("jit_base_64_gen")
    return JiTForImageGeneration(apply_overrides(_CFG_BASE_64, overrides))


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_LARGE_16,
    params=458_877_664,
    summary="auto",
)
def jit_large_16_gen(
    pretrained: bool | str = False, *, weights: JiTLarge16Weights | None = None, **overrides: object
) -> JiTForImageGeneration:
    """:func:`jit_large_16` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool or str, default=False
        As for :func:`jit_large_16`; the checkpoint holds the network alone.
    weights : JiTLarge16Weights or None, optional, keyword-only
        As for :func:`jit_large_16`.
    **overrides : object
        :class:`JiTConfig` fields to change from ``L/16``.

    Returns
    -------
    JiTForImageGeneration
        The ``L/16`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_large_16`, and
    ``generate`` defaults to the ``L/16`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_large_16_gen", sample_size=32, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 32, 32)
    """
    entry = weights_mod.resolve_weights(JiTLarge16Weights, pretrained, weights)
    return _loaded(
        JiTForImageGeneration(apply_overrides(_CFG_LARGE_16, overrides)), entry, "jit_large_16_gen"
    )


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_LARGE_32,
    params=461_534_176,
    summary="auto",
)
def jit_large_32_gen(
    pretrained: bool | str = False, *, weights: JiTLarge32Weights | None = None, **overrides: object
) -> JiTForImageGeneration:
    """:func:`jit_large_32` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool or str, default=False
        As for :func:`jit_large_32`; the checkpoint holds the network alone.
    weights : JiTLarge32Weights or None, optional, keyword-only
        As for :func:`jit_large_32`.
    **overrides : object
        :class:`JiTConfig` fields to change from ``L/32``.

    Returns
    -------
    JiTForImageGeneration
        The ``L/32`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_large_32`, and
    ``generate`` defaults to the ``L/32`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_large_32_gen", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 64, 64)
    """
    entry = weights_mod.resolve_weights(JiTLarge32Weights, pretrained, weights)
    return _loaded(
        JiTForImageGeneration(apply_overrides(_CFG_LARGE_32, overrides)), entry, "jit_large_32_gen"
    )


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_HUGE_16,
    params=952_514_368,
    summary="auto",
)
def jit_huge_16_gen(
    pretrained: bool | str = False, *, weights: JiTHuge16Weights | None = None, **overrides: object
) -> JiTForImageGeneration:
    """:func:`jit_huge_16` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool or str, default=False
        As for :func:`jit_huge_16`; the checkpoint holds the network alone.
    weights : JiTHuge16Weights or None, optional, keyword-only
        As for :func:`jit_huge_16`.
    **overrides : object
        :class:`JiTConfig` fields to change from ``H/16``.

    Returns
    -------
    JiTForImageGeneration
        The ``H/16`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_huge_16`, and
    ``generate`` defaults to the ``H/16`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_huge_16_gen", sample_size=32, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 32, 32)
    """
    entry = weights_mod.resolve_weights(JiTHuge16Weights, pretrained, weights)
    return _loaded(
        JiTForImageGeneration(apply_overrides(_CFG_HUGE_16, overrides)), entry, "jit_huge_16_gen"
    )


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_HUGE_32,
    params=956_055_616,
    summary="auto",
)
def jit_huge_32_gen(
    pretrained: bool | str = False, *, weights: JiTHuge32Weights | None = None, **overrides: object
) -> JiTForImageGeneration:
    """:func:`jit_huge_32` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool or str, default=False
        As for :func:`jit_huge_32`; the checkpoint holds the network alone.
    weights : JiTHuge32Weights or None, optional, keyword-only
        As for :func:`jit_huge_32`.
    **overrides : object
        :class:`JiTConfig` fields to change from ``H/32``.

    Returns
    -------
    JiTForImageGeneration
        The ``H/32`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_huge_32`, and
    ``generate`` defaults to the ``H/32`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_huge_32_gen", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 64, 64)
    """
    entry = weights_mod.resolve_weights(JiTHuge32Weights, pretrained, weights)
    return _loaded(
        JiTForImageGeneration(apply_overrides(_CFG_HUGE_32, overrides)), entry, "jit_huge_32_gen"
    )


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_GIANT_16,
    params=2_007_130_000,
    summary="auto",
)
def jit_giant_16_gen(pretrained: bool = False, **overrides: object) -> JiTForImageGeneration:
    """:func:`jit_giant_16` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool, default=False
        As for :func:`jit_giant_16`: ``True`` raises ``NotImplementedError``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``G/16``.

    Returns
    -------
    JiTForImageGeneration
        The ``G/16`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_giant_16`, and
    ``generate`` defaults to the ``G/16`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_giant_16_gen", sample_size=32, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 32, 32)
    """
    if pretrained:
        reject_unavailable_pretrained("jit_giant_16_gen")
    return JiTForImageGeneration(apply_overrides(_CFG_GIANT_16, overrides))


@register_model(
    task="image-generation",
    family="jit",
    model_type="jit",
    model_class=JiTForImageGeneration,
    default_config=_CFG_GIANT_32,
    params=2_011_555_984,
    summary="auto",
)
def jit_giant_32_gen(pretrained: bool = False, **overrides: object) -> JiTForImageGeneration:
    """:func:`jit_giant_32` with the training objective and the sampler.

    Parameters
    ----------
    pretrained : bool, default=False
        As for :func:`jit_giant_32`: ``True`` raises ``NotImplementedError``.
    **overrides : object
        :class:`JiTConfig` fields to change from ``G/32``.

    Returns
    -------
    JiTForImageGeneration
        The ``G/32`` model; ``generate`` samples images.

    Notes
    -----
    The network and the parameter count are those of :func:`jit_giant_32`, and
    ``generate`` defaults to the ``G/32`` guidance scale and interval.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> model = create_model("jit_giant_32_gen", sample_size=64, hidden_size=16, depth=2,
    ...                      num_heads=2, in_context_start=1).eval()
    >>> model.generate(steps=2).samples.shape
    (1, 3, 64, 64)
    """
    if pretrained:
        reject_unavailable_pretrained("jit_giant_32_gen")
    return JiTForImageGeneration(apply_overrides(_CFG_GIANT_32, overrides))
