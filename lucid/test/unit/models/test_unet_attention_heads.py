"""Attention head count of the DDPM U-Net shared by DDPM, NCSN and ScoreSDE.

``num_heads`` splits the width of every attention block into equal slices.  The config
owns the rule (``check_unet_attention_heads``: ``num_heads`` divides the width of each stage
whose side is in ``attention_resolutions``, and of the deepest stage, whose middle block always
attends), so a count the network cannot honour is refused where the config is made instead of
inside ``_AttentionBlock`` at build (LCD-1162).  NCSN's RefineNet has no attention and reads no
head count.  The GroupNorm half of the same trunk lives in ``test_unet_group_counts.py``.
"""

import importlib
import itertools

import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid.models import (
    DDPMConfig,
    DDPMModel,
    NCSNConfig,
    NCSNModel,
    ScoreSDEConfig,
    ScoreSDEModel,
    create_model,
)
from lucid.models.generative._common._config import _unet_attention_widths
from lucid.models.generative.ddpm._model import _AttentionBlock

# family -> (config class, model class, registered factory, factory with a generate())
_FAMILIES = {
    "ddpm": (DDPMConfig, DDPMModel, "ddpm_cifar", "ddpm_cifar_gen"),
    "ncsn": (NCSNConfig, NCSNModel, "ncsn_cifar", "ncsn_cifar_gen"),
    "score_sde": (ScoreSDEConfig, ScoreSDEModel, "score_sde_vp", "score_sde_vp_gen"),
}
_BY_FAMILY = pytest.mark.parametrize("family", list(_FAMILIES))


def _attention_blocks(model: nn.Module) -> list[_AttentionBlock]:
    return [m for m in model.modules() if isinstance(m, _AttentionBlock)]


def _kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "sample_size": 16,
        "base_channels": 16,
        "channel_mult": (1, 2),
        "num_res_blocks": 1,
        "attention_resolutions": (),
        "resnet_groups": 2,
        "num_heads": 2,
    }
    base.update(overrides)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# The refusal, by width
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
def test_the_middle_block_attends_so_its_width_is_refused_with_no_attention_resolutions(
    family: str,
) -> None:
    """``attention_resolutions=()`` still builds the middle attention, at the deepest width.

    This is the case of the report: it was accepted, then ``_AttentionBlock`` raised at build.
    """
    config_cls = _FAMILIES[family][0]
    kwargs = _kwargs(
        sample_size=8, base_channels=16, channel_mult=(1,), resnet_groups=4, num_heads=3
    )
    with pytest.raises(
        ValueError,
        match=rf"{config_cls.__name__}: stage_channels\[0\] \(16\) must be divisible by "
        r"num_heads \(3\)",
    ):
        config_cls(**kwargs)  # type: ignore[arg-type]


@_BY_FAMILY
def test_a_stage_that_attends_is_refused_when_the_middle_width_is_fine(family: str) -> None:
    """Stage 0 (side 16) attends at width 6; the deepest width 24 splits in 4 heads, 6 does not."""
    config_cls = _FAMILIES[family][0]
    kwargs = _kwargs(base_channels=6, channel_mult=(1, 4), attention_resolutions=(16,), num_heads=4)
    with pytest.raises(
        ValueError,
        match=rf"{config_cls.__name__}: stage_channels\[0\] \(6\) must be divisible by "
        r"num_heads \(4\)",
    ):
        config_cls(**kwargs)  # type: ignore[arg-type]


@_BY_FAMILY
def test_a_stage_that_does_not_attend_is_free(family: str) -> None:
    """The same widths build once no resolution names stage 0: only the deepest stage attends."""
    config_cls, model_cls, _, _ = _FAMILIES[family]
    kwargs = _kwargs(base_channels=6, channel_mult=(1, 4), attention_resolutions=(), num_heads=4)
    config = config_cls(**kwargs)  # type: ignore[arg-type]
    assert [name for name, _ in _unet_attention_widths(config)] == ["stage_channels[1]"]
    assert {b.num_heads for b in _attention_blocks(model_cls(config))} == {4}


@_BY_FAMILY
def test_a_factory_override_is_refused_when_the_config_is_made(family: str) -> None:
    """``create_model`` builds the config first, so the refusal is ours, not ``_AttentionBlock``'s."""
    _, _, factory, _ = _FAMILIES[family]
    with pytest.raises(ValueError, match=r"stage_channels\[0\] \(16\) must be divisible by"):
        create_model(
            factory,
            sample_size=8,
            base_channels=16,
            channel_mult=(1,),
            num_res_blocks=1,
            attention_resolutions=(),
            resnet_groups=4,
            num_heads=3,
        )


def test_the_refinenet_backbone_reads_no_head_count() -> None:
    """RefineNet has no attention, so ``num_heads`` is not its to divide.

    A head count that splits no width is refused under the DDPM U-Net and builds under
    ``backbone="refinenet"``, which carries no attention block for it to reshape.
    """
    kwargs = _kwargs(base_channels=16, channel_mult=(1, 2, 2, 2), num_heads=7, num_noise_levels=4)
    with pytest.raises(
        ValueError, match=r"NCSNConfig: stage_channels\[3\] \(32\) must be divisible"
    ):
        NCSNConfig(**kwargs)  # type: ignore[arg-type]
    model = NCSNModel(NCSNConfig(**kwargs, backbone="refinenet", act_fn="elu"))  # type: ignore[arg-type]
    assert not _attention_blocks(model)
    score = model(lucid.randn((1, 3, 16, 16)), lucid.tensor([0]).long()).sample
    assert tuple(score.shape) == (1, 3, 16, 16)


# ─────────────────────────────────────────────────────────────────────────────
# The config's width set is the network's
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"attention_resolutions": (16,)},
        {"attention_resolutions": (8,)},
        {"attention_resolutions": (16, 8)},
        {"channel_mult": (1, 2, 2), "sample_size": 16, "attention_resolutions": (8,)},
        {"channel_mult": (2, 1, 3), "attention_resolutions": (16, 4), "num_heads": 4},
        {
            "base_channels": 12,
            "channel_mult": (3, 2),
            "attention_resolutions": (16,),
            "num_heads": 6,
        },
        {"channel_mult": (1,), "attention_resolutions": (16,)},
        # a resolution no stage reaches attends nowhere but the middle
        {"attention_resolutions": (32,)},
        {"num_res_blocks": 2, "attention_resolutions": (8,)},
    ],
)
def test_the_config_names_exactly_the_widths_the_network_attends(
    family: str, overrides: dict[str, object]
) -> None:
    """Every attention block of the built network reads a width the config names, and back.

    The encoder and the decoder both attend at a stage's width, and the middle block at the
    deepest, so the blocks' width set is the config's.  The block count is checked against the
    resolutions directly, so the walk cannot agree with the network by sharing its mistake.
    """
    config_cls, model_cls, _, _ = _FAMILIES[family]
    cfg = config_cls(**_kwargs(**overrides))  # type: ignore[arg-type]
    named = _unet_attention_widths(cfg)
    blocks = _attention_blocks(model_cls(cfg))
    assert {b.norm.num_channels for b in blocks} == {width for _, width in named}
    assert {b.num_heads for b in blocks} == {cfg.num_heads}
    levels = [
        i
        for i in range(len(cfg.channel_mult))
        if cfg.sample_hw[0] // 2**i in cfg.attention_resolutions
    ]
    # encoder: num_res_blocks per attending stage, decoder: one more, plus the middle block
    assert len(blocks) == len(levels) * (2 * cfg.num_res_blocks + 1) + 1


# ─────────────────────────────────────────────────────────────────────────────
# Refused <=> the attention block cannot build
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
def test_the_config_refuses_exactly_the_configs_the_network_cannot_build(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the config check off, ``_AttentionBlock`` itself is the oracle: refused <=> unbuildable."""
    config_cls, model_cls, _, _ = _FAMILIES[family]
    family_config = importlib.import_module(f"lucid.models.generative.{family}._config")
    grid = itertools.product(
        (6, 8, 12, 16),
        ((1,), (1, 2), (2, 3), (3, 2), (1, 2, 2)),
        ((), (16,), (8,), (16, 8), (4,)),
        (1, 2, 3, 4, 5, 6, 8),
    )
    wrong: list[tuple[int, tuple[int, ...], tuple[int, ...], int]] = []
    refused = built = 0
    for base, mult, resolutions, heads in grid:
        kwargs = _kwargs(
            sample_size=16,
            base_channels=base,
            channel_mult=mult,
            attention_resolutions=resolutions,
            num_heads=heads,
        )
        with monkeypatch.context() as unchecked:
            unchecked.setattr(family_config, "check_unet_attention_heads", lambda config: None)
            try:
                model_cls(config_cls(**kwargs))  # type: ignore[arg-type]
                buildable = True
            except ValueError:
                buildable = False
        try:
            config_cls(**kwargs)  # type: ignore[arg-type]
            accepted = True
        except ValueError:
            accepted = False
        refused += not accepted
        built += buildable
        if accepted != buildable:
            wrong.append((base, mult, resolutions, heads))
    assert not wrong
    assert refused > 100 and built > 100  # the grid really crosses the boundary


# ─────────────────────────────────────────────────────────────────────────────
# End to end through the public factory
# ─────────────────────────────────────────────────────────────────────────────

# Side 4 is stage 1, so its blocks attend at width 32 (4 heads of 8), as does the middle block.
_E2E = dict(
    sample_size=8,
    base_channels=16,
    channel_mult=(1, 2),
    num_res_blocks=1,
    attention_resolutions=(4,),
    num_heads=4,
    resnet_groups=4,
    dropout=0.0,
)


def _one_step(model: nn.Module, loss: lucid.Tensor) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=1e-2)
    optimizer.zero_grad()
    loss.backward()
    assert bool(loss.isfinite().all().item())
    assert all(p.grad is not None for p in params)
    optimizer.step()


@_BY_FAMILY
def test_a_valid_non_default_config_trains_and_generates(family: str) -> None:
    _, _, _, gen_factory = _FAMILIES[family]
    lucid.manual_seed(0)
    extra: dict[str, object] = {"num_train_timesteps": 20} if family == "ddpm" else {}
    if family == "ncsn":
        extra = {"num_noise_levels": 4, "langevin_steps": 1}
    if family == "score_sde":
        extra = {"num_scales": 20}
    model = create_model(gen_factory, **_E2E, **extra)  # type: ignore[arg-type]
    blocks = _attention_blocks(model)
    assert {b.num_heads for b in blocks} == {4}
    assert {b.norm.num_channels for b in blocks} == {32}
    x = lucid.randn((2, 3, 8, 8))

    if family == "ddpm":
        t = lucid.tensor([1, 5]).long()
        loss = model(x, t, target=lucid.randn((2, 3, 8, 8))).loss
    else:
        loss = model(x).loss
    assert loss is not None
    _one_step(model, loss)

    model.eval()
    with lucid.no_grad():
        if family == "ddpm":
            out = model.generate(model.make_scheduler(), n_samples=2, num_inference_steps=2)
        elif family == "ncsn":
            out = model.generate(n_samples=2, langevin_steps=1)
        else:
            out = model.generate(2, steps=2)
    assert tuple(out.samples.shape) == (2, 3, 8, 8)
    assert bool(out.samples.isfinite().all().item())
