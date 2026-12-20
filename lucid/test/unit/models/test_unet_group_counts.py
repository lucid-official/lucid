"""GroupNorm group counts of the DDPM U-Net shared by DDPM, NCSN and ScoreSDE.

``resnet_groups`` reaches every GroupNorm as given.  The config owns the rule
(``check_unet_group_widths``: the stem width and every stage width must be a
multiple of it, which covers the decoder's skip-concat sums too), and the
network holds no clamp that would reinterpret a count it cannot honour
(LCD-1157).  Flow Matching reads the same owner and is covered in its own file.
"""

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
from lucid.models.generative._common import _config as _common_config
from lucid.models.generative._common._config import _unet_group_widths
from lucid.models.generative._common._unet_blocks import TimestepResBlock
from lucid.models.generative.ddpm._model import _AttentionBlock

# family -> (config class, model class, registered factory, factory with a generate())
_FAMILIES = {
    "ddpm": (DDPMConfig, DDPMModel, "ddpm_cifar", "ddpm_cifar_gen"),
    "ncsn": (NCSNConfig, NCSNModel, "ncsn_cifar", "ncsn_cifar_gen"),
    "score_sde": (ScoreSDEConfig, ScoreSDEModel, "score_sde_vp", "score_sde_vp_gen"),
}
_BY_FAMILY = pytest.mark.parametrize("family", list(_FAMILIES))


def _group_norms(model: nn.Module) -> list[nn.GroupNorm]:
    return [m for m in model.modules() if isinstance(m, nn.GroupNorm)]


def _kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "sample_size": 16,
        "base_channels": 16,
        "channel_mult": (1, 2),
        "num_res_blocks": 1,
        "attention_resolutions": (8,),
        "resnet_groups": 8,
    }
    base.update(overrides)
    return base


# ─────────────────────────────────────────────────────────────────────────────
# The stem is part of the rule
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
def test_a_stem_the_groups_do_not_divide_is_refused_at_config_time(family: str) -> None:
    """Stage widths 16 split into 16 groups; the stem (8) used to be renormalised in 8 instead."""
    config_cls = _FAMILIES[family][0]
    kwargs = _kwargs(sample_size=16, base_channels=8, channel_mult=(2, 2), resnet_groups=16)
    with pytest.raises(
        ValueError,
        match=rf"{config_cls.__name__}: base_channels \(8\) must be divisible by "
        r"resnet_groups \(16\)",
    ):
        config_cls(**kwargs)  # type: ignore[arg-type]


@_BY_FAMILY
def test_a_factory_override_is_refused_when_the_config_is_made(family: str) -> None:
    """``create_model`` builds the config first, so the refusal is ours, not GroupNorm's."""
    _, _, factory, _ = _FAMILIES[family]
    with pytest.raises(ValueError, match=r"base_channels \(8\) must be divisible by"):
        create_model(
            factory,
            sample_size=16,
            base_channels=8,
            channel_mult=(2, 2),
            num_res_blocks=1,
            attention_resolutions=(),
            resnet_groups=16,
        )


def test_the_refinenet_backbone_reads_no_group_count() -> None:
    """RefineNet normalises with InstanceNorm++, so ``resnet_groups`` is not its to divide.

    The widths below split into no 32 groups, which the DDPM U-Net refuses; the cascades
    never read the count, so the same config builds and runs under ``backbone="refinenet"``.
    """
    kwargs = _kwargs(
        sample_size=16,
        base_channels=8,
        channel_mult=(1, 2, 2, 2),
        attention_resolutions=(),
        resnet_groups=32,
        num_noise_levels=4,
    )
    with pytest.raises(
        ValueError, match=r"NCSNConfig: stage_channels\[0\] \(8\) must be divisible"
    ):
        NCSNConfig(**kwargs)  # type: ignore[arg-type]
    model = NCSNModel(NCSNConfig(**kwargs, backbone="refinenet", act_fn="elu"))  # type: ignore[arg-type]
    assert not _group_norms(model)
    score = model(lucid.randn((1, 3, 16, 16)), lucid.tensor([0]).long()).sample
    assert tuple(score.shape) == (1, 3, 16, 16)
    assert bool(score.isfinite().all().item())


# ─────────────────────────────────────────────────────────────────────────────
# No clamp stands between the config and a GroupNorm
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
@pytest.mark.parametrize(
    "overrides",
    [
        {"base_channels": 16, "channel_mult": (1, 2), "resnet_groups": 8},
        {"base_channels": 16, "channel_mult": (2, 2), "resnet_groups": 8},
        {"base_channels": 12, "channel_mult": (1, 2, 2), "resnet_groups": 4, "sample_size": 16},
        {"base_channels": 16, "channel_mult": (2, 2), "resnet_groups": 16},
        {
            "base_channels": 16,
            "channel_mult": (1, 2),
            "resnet_groups": 16,
            "attention_resolutions": (),
        },
    ],
)
def test_every_norm_uses_exactly_the_configured_count(
    family: str, overrides: dict[str, object]
) -> None:
    """Skip-concat widths included (e.g. 16 + 32 = 48): none is clamped or walked down."""
    config_cls, model_cls, _, _ = _FAMILIES[family]
    kwargs = _kwargs(**overrides)
    norms = _group_norms(model_cls(config_cls(**kwargs)))  # type: ignore[arg-type]
    assert norms
    assert {n.num_groups for n in norms} == {kwargs["resnet_groups"]}


def test_a_block_never_clamps_the_group_count() -> None:
    """A width narrower than ``groups`` used to be quietly normalised in ``width`` groups."""
    with pytest.raises(ValueError):
        TimestepResBlock(4, 4, 8, act_fn="silu", groups=8)
    with pytest.raises(ValueError):
        _AttentionBlock(4, groups=8)
    with pytest.raises(ValueError):
        # A skip-concat width the groups do not divide: 6 + 4 = 10 vs 4 groups.
        TimestepResBlock(10, 4, 8, act_fn="silu", groups=4)


# ─────────────────────────────────────────────────────────────────────────────
# The config's width set spans the network's
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"channel_mult": (2, 2)},
        {"channel_mult": (1, 2, 2), "num_res_blocks": 2},
        {"channel_mult": (2, 1, 3), "resnet_groups": 4},
        {"channel_mult": (1,), "attention_resolutions": ()},
        {"base_channels": 24, "channel_mult": (2, 2), "resnet_groups": 12},
    ],
)
def test_the_config_names_the_widths_the_network_normalises(
    family: str, overrides: dict[str, object]
) -> None:
    """A count divides every GroupNorm input exactly when it divides the named widths.

    Every width the config names is one the network normalises (so a refusal is
    never spurious), and every width the network normalises is a named width or
    the sum of two (a decoder block reads ``ch + skip``), so nothing escapes.
    """
    config_cls, model_cls, _, _ = _FAMILIES[family]
    cfg = config_cls(**_kwargs(**overrides))  # type: ignore[arg-type]
    named = {width for _, width in _unet_group_widths(cfg)}
    built = {n.num_channels for n in _group_norms(model_cls(cfg))}
    assert named <= built
    assert built <= named | {a + b for a, b in itertools.product(named, repeat=2)}
    # The decoder really does normalise sums, so the second inclusion is not vacuous.
    assert built - named


# ─────────────────────────────────────────────────────────────────────────────
# Refused <=> GroupNorm cannot build
# ─────────────────────────────────────────────────────────────────────────────


@_BY_FAMILY
def test_the_config_refuses_exactly_the_configs_the_network_cannot_build(
    family: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the config check off, GroupNorm itself is the oracle: refused <=> unbuildable."""
    config_cls, model_cls, _, _ = _FAMILIES[family]
    grid = itertools.product(
        (8, 12, 16, 24), ((1,), (1, 2), (2, 1), (2, 2), (1, 2, 2)), (1, 2), (2, 4, 8, 12, 16, 32)
    )
    wrong: list[tuple[int, tuple[int, ...], int, int]] = []
    refused = built = 0
    for base, mult, blocks, groups in grid:
        kwargs = _kwargs(
            sample_size=2 ** (len(mult) + 1),
            base_channels=base,
            channel_mult=mult,
            num_res_blocks=blocks,
            attention_resolutions=(),
            resnet_groups=groups,
        )
        with monkeypatch.context() as unchecked:
            unchecked.setattr(_common_config, "check_unet_group_widths", lambda config: None)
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
            wrong.append((base, mult, blocks, groups))
    assert not wrong
    assert refused > 40 and built > 40  # the grid really crosses the boundary


# ─────────────────────────────────────────────────────────────────────────────
# End to end through the public factory
# ─────────────────────────────────────────────────────────────────────────────

# The stem (16) is not a stage width (32) and the groups equal the stem: the first block, the
# last decoder block's concat and every skip sum all split into exactly 16 groups.
_E2E = dict(
    sample_size=8,
    base_channels=16,
    channel_mult=(2, 2),
    num_res_blocks=1,
    attention_resolutions=(),
    num_heads=1,
    resnet_groups=16,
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
    assert {n.num_groups for n in _group_norms(model)} == {16}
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
