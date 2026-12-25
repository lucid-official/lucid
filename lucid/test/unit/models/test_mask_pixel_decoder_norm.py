"""GroupNorm width of the MaskFormer and Mask2Former pixel decoders.

Both reference decoders normalise their feature maps with a 32-group
``GroupNorm`` over one working width — ``fpn_out_channels`` for MaskFormer,
``d_model`` for Mask2Former.  The config owns the rule, through the constant and
the check in ``vision/_common/_mask_pixel_decoder.py`` that the network reads
too, so a width 32 does not divide is refused when the config is made rather
than by ``GroupNorm`` when the model is built (LCD-1157).
"""

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid.models import create_model
from lucid.models.vision._common import _mask_pixel_decoder
from lucid.models.vision._common._mask_pixel_decoder import PIXEL_DECODER_NORM_GROUPS
from lucid.models.vision.mask2former import Mask2FormerConfig, Mask2FormerForSemanticSegmentation
from lucid.models.vision.mask2former import _config as _mask2former_config
from lucid.models.vision.maskformer import MaskFormerConfig, MaskFormerForSemanticSegmentation
from lucid.models.vision.maskformer import _config as _maskformer_config


@dataclasses.dataclass(frozen=True)
class _Family:
    name: str
    config_cls: type
    model_cls: type
    config_module: Any
    factory: str
    width_field: str
    base: dict[str, object]

    def config(self, **overrides: object) -> Any:
        return self.config_cls(**{**self.base, **overrides})

    def build(self, **overrides: object) -> nn.Module:
        return self.model_cls(self.config(**overrides))


_FAMILIES = {
    "maskformer": _Family(
        "maskformer",
        MaskFormerConfig,
        MaskFormerForSemanticSegmentation,
        _maskformer_config,
        "maskformer_resnet50",
        "fpn_out_channels",
        dict(
            backbone_layers=(1, 1, 1, 1),
            fpn_out_channels=64,
            d_model=32,
            n_head=4,
            num_queries=5,
            num_decoder_layers=1,
            dim_feedforward=64,
            num_classes=4,
        ),
    ),
    "mask2former": _Family(
        "mask2former",
        Mask2FormerConfig,
        Mask2FormerForSemanticSegmentation,
        _mask2former_config,
        "mask2former_swin_tiny",
        "d_model",
        dict(
            swin_embed_dim=32,
            swin_depths=(1, 1, 1, 1),
            swin_num_heads=(1, 2, 4, 8),
            swin_window_size=4,
            d_model=32,
            mask_feature_size=32,
            n_head=4,
            num_encoder_layers=1,
            encoder_feedforward_dim=64,
            num_decoder_layers=2,
            dim_feedforward=64,
            num_queries=5,
            num_classes=4,
        ),
    ),
}
_BY_FAMILY = pytest.mark.parametrize("family", list(_FAMILIES.values()), ids=list(_FAMILIES))


def _group_norms(model: nn.Module) -> list[nn.GroupNorm]:
    return [m for m in model.modules() if isinstance(m, nn.GroupNorm)]


def test_the_group_count_is_the_reference_s_32() -> None:
    assert PIXEL_DECODER_NORM_GROUPS == 32


@_BY_FAMILY
@pytest.mark.parametrize("width", [16, 36, 48, 100])
def test_a_width_the_32_groups_do_not_divide_is_refused_at_config_time(
    family: _Family, width: int
) -> None:
    """``GroupNorm(32, 48)`` used to be the first thing to object, at build."""
    owner = family.config_cls.__name__
    with pytest.raises(
        ValueError,
        match=rf"{owner}: {family.width_field} \({width}\) must be divisible by the pixel "
        r"decoder's GroupNorm group count \(32\)",
    ):
        family.config(**{family.width_field: width})


@_BY_FAMILY
def test_a_factory_override_is_refused_when_the_config_is_made(family: _Family) -> None:
    """``create_model`` builds the config first, so the refusal is ours, not GroupNorm's."""
    with pytest.raises(ValueError, match=rf"{family.width_field} \(48\) must be divisible by"):
        create_model(family.factory, num_classes=3, **{family.width_field: 48})


@_BY_FAMILY
@pytest.mark.parametrize("width", [32, 64, 96, 128])
def test_the_config_names_the_one_width_the_network_normalises(family: _Family, width: int) -> None:
    """Every pixel-decoder norm reads the config's one width, with the reference's 32 groups."""
    cfg = family.config(**{family.width_field: width})
    norms = _group_norms(family.model_cls(cfg))
    assert norms
    assert {n.num_channels for n in norms} == {width}
    assert {n.num_groups for n in norms} == {PIXEL_DECODER_NORM_GROUPS}


def test_mask2former_s_mask_feature_size_is_not_a_norm_width() -> None:
    """The mask projection is a bare convolution: its width is free, only ``d_model`` is divided."""
    family = _FAMILIES["mask2former"]
    model = family.build(mask_feature_size=48)
    assert {n.num_channels for n in _group_norms(model)} == {32}


@_BY_FAMILY
def test_the_config_refuses_exactly_the_widths_the_network_cannot_build(
    family: _Family, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the config check off, GroupNorm itself is the oracle: refused <=> unbuildable."""
    widths = (16, 32, 36, 48, 64, 96, 100, 128)
    wrong: list[int] = []
    refused = built = 0
    for width in widths:
        with monkeypatch.context() as unchecked:
            unchecked.setattr(family.config_module, "check_pixel_decoder_norm_width", _no_check)
            config = family.config(**{family.width_field: width})
        try:
            family.model_cls(config)
            buildable = True
        except ValueError:
            buildable = False
        try:
            family.config(**{family.width_field: width})
            accepted = True
        except ValueError:
            accepted = False
        refused += not accepted
        built += buildable
        if accepted != buildable:
            wrong.append(width)
    assert not wrong
    assert refused >= 4 and built >= 3  # the grid really crosses the boundary


def _no_check(owner: str, name: str, width: int) -> None:
    del owner, name, width


def test_the_shared_check_reads_the_shared_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    """One literal, not two: changing the constant moves the config's threshold with it."""
    monkeypatch.setattr(_mask_pixel_decoder, "PIXEL_DECODER_NORM_GROUPS", 16)
    _mask_pixel_decoder.check_pixel_decoder_norm_width("Cfg", "width", 48)
    with pytest.raises(ValueError, match=r"width \(40\) must be divisible by .* \(16\)"):
        _mask_pixel_decoder.check_pixel_decoder_norm_width("Cfg", "width", 40)


def _train_batch(family: _Family, size: int) -> Callable[[nn.Module], lucid.Tensor]:
    classes = int(family.base["num_classes"])  # type: ignore[call-overload]

    def maskformer_loss(model: nn.Module) -> lucid.Tensor:
        masks = (lucid.rand((2, size, size)) > 0.5).to(lucid.float32)
        labels = (lucid.rand((2,)) * classes).long()
        targets = [{"labels": labels, "masks": masks}]
        return model(lucid.randn((1, 3, size, size)), targets=targets).loss

    def mask2former_loss(model: nn.Module) -> lucid.Tensor:
        masks = (lucid.rand((2, size, size)) > 0.5).to(lucid.float32)
        targets = [{"labels": lucid.tensor([0, 1]).long(), "masks": masks}]
        return model(lucid.randn((1, 3, size, size)), targets=targets).loss

    return maskformer_loss if family.name == "maskformer" else mask2former_loss


@_BY_FAMILY
def test_a_valid_non_default_width_trains_and_infers_through_the_factory(family: _Family) -> None:
    """A width that is a multiple of 32 but not the default 256 reaches every norm."""
    lucid.manual_seed(0)
    overrides = {**family.base, family.width_field: 96, "n_head": 4}
    if family.name == "mask2former":
        overrides["swin_window_size"] = 4
    model = create_model(family.factory, **overrides)
    assert {n.num_channels for n in _group_norms(model)} == {96}

    loss = _train_batch(family, 64)(model)
    assert bool(loss.isfinite().all().item())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=1e-3)
    optimizer.zero_grad()
    loss.backward()
    assert any(p.grad is not None for p in params)
    optimizer.step()

    model.eval()
    with lucid.no_grad():
        out = model(lucid.randn((1, 3, 64, 64)))
    assert tuple(out.logits.shape) == (1, 4, 64, 64)
    assert bool(out.logits.isfinite().all().item())
