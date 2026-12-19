"""Shared config validation for the DETR-style set-prediction detectors (DETR, MaskFormer)."""

from typing import Protocol

from lucid.models._utils._common import (
    check_divisible,
    check_dropout,
    check_non_negative,
    check_positive,
    check_residual_layers,
)

__all__ = ["validate_detection_transformer_config"]


class _DetectionTransformerConfig(Protocol):
    """Fields shared by every ResNet-backbone encoder-decoder detector configuration."""

    @property
    def num_queries(self) -> int: ...
    @property
    def d_model(self) -> int: ...
    @property
    def n_head(self) -> int: ...
    @property
    def dim_feedforward(self) -> int: ...
    @property
    def num_encoder_layers(self) -> int: ...
    @property
    def num_decoder_layers(self) -> int: ...
    @property
    def dropout(self) -> float: ...
    @property
    def num_classes(self) -> int: ...
    @property
    def backbone_layers(self) -> tuple[int, int, int, int]: ...
    @property
    def in_channels(self) -> int: ...


def validate_detection_transformer_config(
    cfg: _DetectionTransformerConfig, **family_sizes: int
) -> None:
    """Refuse a DETR-style detector config the model cannot be built from.

    DETR and MaskFormer read a ResNet's features through the same
    ``d_model``-wide encoder-decoder, so they refuse the same fields; each
    family's own knobs (the box MLP, the FPN width) stay with it.  A zero
    ``num_encoder_layers`` is the reference's own setting for MaskFormer.

    Parameters
    ----------
    cfg : DETRConfig or MaskFormerConfig
        A config with ``num_classes``, ``in_channels``, ``backbone_layers``,
        ``num_queries``, ``d_model``, ``n_head``, ``dim_feedforward``,
        ``num_encoder_layers``, ``num_decoder_layers`` and ``dropout``.
    **family_sizes : int
        The family's own widths and counts, which must also be positive —
        ``fpn_out_channels=cfg.fpn_out_channels``.

    Raises
    ------
    ValueError
        If a width or count (including ``family_sizes``) is not positive, a layer count is negative,
        ``d_model`` is not divisible by ``n_head``, ``dropout`` is outside
        ``[0, 1)``, or ``backbone_layers`` is not a residual stack.
    """
    owner = type(cfg).__name__
    check_positive(
        owner,
        num_classes=cfg.num_classes,
        in_channels=cfg.in_channels,
        num_queries=cfg.num_queries,
        d_model=cfg.d_model,
        n_head=cfg.n_head,
        dim_feedforward=cfg.dim_feedforward,
        **family_sizes,
    )
    check_dropout(owner, dropout=cfg.dropout)
    check_divisible(owner, "d_model", cfg.d_model, "n_head", cfg.n_head)
    check_non_negative(
        owner, num_encoder_layers=cfg.num_encoder_layers, num_decoder_layers=cfg.num_decoder_layers
    )
    check_residual_layers(owner, backbone_layers=cfg.backbone_layers)
