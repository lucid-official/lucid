"""Shared config validation for the JEPA pair (I-JEPA, V-JEPA).

Both are one encoder and one narrower predictor over a patch grid; what differs
(tubelets, mask geometry) stays in each family's own config.
"""

from typing import Protocol

from lucid.models._utils._common import check_divisible, check_positive

__all__ = ["check_jepa_backbone"]


class _JEPABackboneConfig(Protocol):
    """Fields the encoder and the predictor of an I-JEPA or V-JEPA config share."""

    @property
    def image_size(self) -> int: ...
    @property
    def patch_size(self) -> int: ...
    @property
    def in_channels(self) -> int: ...
    @property
    def num_classes(self) -> int: ...
    @property
    def dim(self) -> int: ...
    @property
    def depth(self) -> int: ...
    @property
    def num_heads(self) -> int: ...
    @property
    def mlp_ratio(self) -> float: ...
    @property
    def predictor_dim(self) -> int: ...
    @property
    def predictor_depth(self) -> int: ...
    @property
    def predictor_heads(self) -> int | None: ...
    @property
    def resolved_predictor_heads(self) -> int: ...
    @property
    def smooth_l1_beta(self) -> float: ...


def check_jepa_backbone(config: _JEPABackboneConfig) -> None:
    """Refuse an encoder / predictor that cannot be built over its patch grid.

    Parameters
    ----------
    config : IJEPAConfig or VJEPAConfig
        A config with the encoder and predictor sizes.

    Raises
    ------
    ValueError
        If a size, the MLP ratio or the Smooth-L1 ``beta`` is not a positive
        finite number, a patch does not tile the image, or either width does
        not split across its attention heads.
    """
    owner = type(config).__name__
    check_positive(
        owner,
        image_size=config.image_size,
        patch_size=config.patch_size,
        in_channels=config.in_channels,
        num_classes=config.num_classes,
        dim=config.dim,
        depth=config.depth,
        num_heads=config.num_heads,
        mlp_ratio=config.mlp_ratio,
        predictor_dim=config.predictor_dim,
        predictor_depth=config.predictor_depth,
        predictor_heads=config.predictor_heads,
        smooth_l1_beta=config.smooth_l1_beta,
    )
    check_divisible(owner, "image_size", config.image_size, "patch_size", config.patch_size)
    check_divisible(owner, "dim", config.dim, "num_heads", config.num_heads)
    check_divisible(
        owner,
        "predictor_dim",
        config.predictor_dim,
        "predictor_heads",
        config.resolved_predictor_heads,
    )
