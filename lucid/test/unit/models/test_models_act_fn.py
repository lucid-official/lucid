"""A generative config's ``act_fn`` is honoured by the network it builds, or refused (LCD-1166).

``GenerativeModelConfig.act_fn`` is validated for every family below it, so a value the config
accepts must change the network it builds.  The DDPM U-Net hard-coded SiLU: ``DDPMConfig``,
``NCSNConfig`` and ``ScoreSDEConfig`` took ``"relu"`` and built SiLU, and Flow Matching's
timestep MLP did the same.  Two ways out, one per family:

* the network applies the activation at every site the architecture lets a config pick
  (``generative_activation`` / ``timestep_mlp`` are the owners), or
* the architecture fixes SiLU (adaLN modulation, SwiGLU, the released weights), and the config
  narrows ``act_fn`` to :data:`SiLUActivation` and refuses the rest.

The class guards walk every concrete generative config, so a family added later with an ``act_fn``
it ignores fails here without being listed.
"""

import dataclasses
import typing
from collections.abc import Callable
from typing import Any, get_args

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
import lucid.models  # noqa: F401  (imports every family, so every config subclass exists)
from lucid.models._base import ModelConfig
from lucid.models._registry import _REGISTRY
from lucid.models._utils._generative import generative_activation
from lucid.models.generative._common._config import GenerativeActivation, SiLUActivation
from lucid.models.generative.ddpm import DDPMConfig, DDPMModel
from lucid.models.generative.flow_matching import FlowMatchingConfig, FlowMatchingModel
from lucid.models.generative.ncsn import NCSNConfig, NCSNModel
from lucid.models.generative.rectified_flow import RectifiedFlowConfig, RectifiedFlowModel
from lucid.models.generative.score_sde import ScoreSDEConfig, ScoreSDEModel
from lucid.models.generative.vae import VAEConfig
from lucid.models.generative.vqvae import VQVAEConfig, VQVAEForImageGeneration
from lucid.test.unit.compile import _zoo_matrix as zoo

_ALL = get_args(GenerativeActivation)
# One representative per distinct function: swish is silu under its other name.
_DISTINCT = ("silu", "relu", "gelu", "elu")
_BAD = "__nope__"


def _generative_configs() -> list[type[ModelConfig]]:
    """Every concrete generative config that declares ``act_fn`` and has a registered factory."""
    registered = {type(e.default_config) for e in _REGISTRY.values()}
    found: dict[str, type[ModelConfig]] = {}
    stack: list[type[ModelConfig]] = [ModelConfig]
    while stack:
        for sub in stack.pop().__subclasses__():
            stack.append(sub)
            if (
                sub.__module__.startswith("lucid.models.generative")
                and sub in registered
                and "act_fn" in {f.name for f in dataclasses.fields(sub)}
            ):
                found[sub.__name__] = sub
    return [found[name] for name in sorted(found)]


_CONFIGS = _generative_configs()


def _accepts(config_class: type[ModelConfig], value: str) -> bool:
    try:
        config_class(act_fn=value)  # type: ignore[call-arg]
    except ValueError:
        return False
    return True


def _accepted(config_class: type[ModelConfig]) -> frozenset[str]:
    return frozenset(v for v in _ALL if _accepts(config_class, v))


_SILU_ONLY = [c for c in _CONFIGS if _accepted(c) == {"silu", "swish"}]
_ACCEPTS_OTHERS = [c for c in _CONFIGS if _accepted(c) - {"silu", "swish"}]


# Fields ``zoo.shrink`` has no rule for.  Genie's defaults are a 48-layer, 5120-wide dynamics
# model, Stable Diffusion's a 512-pixel latent U-Net (4 GB), RealNVP's four scales of residual
# blocks; a unit test builds none of them at full size.
_TINY: dict[str, dict[str, object]] = {
    "StableDiffusionConfig": dict(
        sample_size=32,
        downsample_factor=4,
        vae_block_out_channels=(32, 64, 64),
        vae_layers_per_block=1,
        unet_block_out_channels=(32, 64),
        unet_layers_per_block=1,
        attention_head_dim=4,
        cross_attention_dim=16,
        context_length=4,
        norm_num_groups=32,
    ),
    "RealNVPConfig": dict(num_scales=2, residual_blocks=1, base_dim=8),
    "GenieConfig": dict(
        sample_size=(8, 8),
        num_frames=4,
        num_codes=16,
        code_dim=4,
        tokenizer_encoder_layers=1,
        tokenizer_encoder_dim=16,
        tokenizer_encoder_heads=2,
        tokenizer_encoder_head_dim=8,
        tokenizer_decoder_layers=1,
        tokenizer_decoder_dim=16,
        tokenizer_decoder_heads=2,
        tokenizer_decoder_head_dim=8,
        action_patch_size=4,
        action_dim=4,
        action_encoder_layers=1,
        action_encoder_dim=16,
        action_encoder_heads=2,
        action_decoder_layers=1,
        action_decoder_dim=16,
        action_decoder_heads=2,
        dynamics_layers=1,
        dynamics_dim=16,
        dynamics_heads=2,
        dynamics_head_dim=8,
        maskgit_steps=4,
    ),
}


def _smallest_model(config_class: type[ModelConfig], **extra: object) -> nn.Module:
    pool = [
        (e.params or 10**12, n, e)
        for n, e in _REGISTRY.items()
        if type(e.default_config) is config_class
    ]
    _, name, entry = min(pool, key=lambda item: item[:2])
    spec = zoo.SPECS.get(str(entry.family), zoo.Spec())
    overrides = {**zoo.shrink(entry.default_config), **spec.overrides}
    overrides.update(_TINY.get(config_class.__name__, {}))
    lucid.manual_seed(0)
    return lucid.models.create_model(name, **{**overrides, **extra})


# ---------------------------------------------------------------------------
# Class guard: what a config accepts, the network builds
# ---------------------------------------------------------------------------


def test_the_walk_sees_the_generative_zoo() -> None:
    """The guard on the guard: discovery must not quietly shrink."""
    names = {c.__name__ for c in _CONFIGS}
    assert {
        "DDPMConfig",
        "NCSNConfig",
        "ScoreSDEConfig",
        "FlowMatchingConfig",
        "RectifiedFlowConfig",
        "DiTConfig",
        "StableDiffusionConfig",
        "VAEConfig",
        "VQVAEConfig",
        "DreamerV3Config",
    } <= names
    assert len(_CONFIGS) >= 20


def test_the_families_that_fix_silu_are_exactly_the_ones_named() -> None:
    """Narrowing is a decision about an architecture: each family on this list was read for it."""
    assert {c.__name__ for c in _SILU_ONLY} == {
        "DiTConfig",
        "DIAMONDConfig",
        "DriftingConfig",
        "JiTConfig",
        "MeanFlowConfig",
        "TVMConfig",
        "StableDiffusionConfig",
    }


@pytest.mark.parametrize("config_class", _SILU_ONLY, ids=lambda c: c.__name__)
def test_a_family_that_fixes_silu_refuses_every_other_activation(
    config_class: type[ModelConfig],
) -> None:
    assert typing.get_type_hints(config_class)["act_fn"] == SiLUActivation
    for value in set(_ALL) - set(get_args(SiLUActivation)):
        with pytest.raises(ValueError, match="act_fn"):
            config_class(act_fn=value)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="act_fn"):
        config_class(act_fn=_BAD)  # type: ignore[call-arg]
    for value in get_args(SiLUActivation):
        assert config_class(act_fn=value).act_fn == value  # type: ignore[call-arg]


@pytest.mark.parametrize("config_class", _SILU_ONLY, ids=lambda c: c.__name__)
def test_a_family_that_fixes_silu_builds_silu(config_class: type[ModelConfig]) -> None:
    """What the config accepts is what the network applies — SiLU, as a layer or a call."""
    model = _smallest_model(config_class)
    layers = sum(type(m) is nn.SiLU for m in model.modules())
    calls = _silu_calls(model, config_class)
    assert layers + calls > 0, f"{config_class.__name__} accepts silu but builds no SiLU"


def _silu_calls(model: nn.Module, config_class: type[ModelConfig]) -> int:
    """Run the family's own forward once with ``F.silu`` counted (functional SiLU, no layer)."""
    if config_class.__name__ != "DriftingConfig":
        return 0
    entry = next(e for e in _REGISTRY.values() if type(e.default_config) is config_class)
    args, kwargs = zoo.default_inputs(model, model.config, str(entry.family), 0)
    args = tuple(a.to("cpu") if isinstance(a, lucid.Tensor) else a for a in args)
    seen = {"n": 0}
    real = F.silu

    def counting(x: Any, *rest: Any, **kw: Any) -> Any:
        seen["n"] += 1
        return real(x, *rest, **kw)

    F.silu = counting  # type: ignore[assignment]
    try:
        with lucid.no_grad():
            model(*args, **kwargs)
    finally:
        F.silu = real  # type: ignore[assignment]
    return seen["n"]


@pytest.mark.parametrize("config_class", _ACCEPTS_OTHERS, ids=lambda c: c.__name__)
def test_a_family_that_accepts_relu_builds_no_silu_layer(config_class: type[ModelConfig]) -> None:
    """A SiLU layer left under ``act_fn="relu"`` is the U-Net defect: accepted, then ignored."""
    model = _smallest_model(config_class, act_fn="relu")
    left = [name for name, m in model.named_modules() if type(m) is nn.SiLU]
    assert not left, f"{config_class.__name__}(act_fn='relu') still builds SiLU at {left}"


def test_a_family_that_fixes_silu_and_one_that_does_not_cover_the_zoo() -> None:
    assert set(_SILU_ONLY) | set(_ACCEPTS_OTHERS) == set(_CONFIGS)
    assert not set(_SILU_ONLY) & set(_ACCEPTS_OTHERS)
    assert len(_ACCEPTS_OTHERS) >= 14


# ---------------------------------------------------------------------------
# The DDPM-family U-Net and its relatives: the forward changes, nowhere is SiLU hard-coded
# ---------------------------------------------------------------------------

_UNET = dict(
    sample_size=16,
    base_channels=32,
    channel_mult=(1, 2),
    num_res_blocks=1,
    attention_resolutions=(8,),
    resnet_groups=8,
)


def _core(model: nn.Module) -> nn.Module:
    names = ("_DDPMUNet", "_VelocityField")
    return next(m for m in model.modules() if type(m).__name__ in names)


def _ddpm(act: str) -> nn.Module:
    return DDPMModel(DDPMConfig(act_fn=act, **_UNET))  # type: ignore[arg-type]


def _ncsn(act: str) -> nn.Module:
    return NCSNModel(NCSNConfig(act_fn=act, num_noise_levels=4, **_UNET))  # type: ignore[arg-type]


def _score_sde(act: str) -> nn.Module:
    return ScoreSDEModel(ScoreSDEConfig(act_fn=act, **_UNET))  # type: ignore[arg-type]


def _flow_matching(act: str) -> nn.Module:
    return FlowMatchingModel(FlowMatchingConfig(act_fn=act, **_UNET))  # type: ignore[arg-type]


def _rectified_flow(act: str) -> nn.Module:
    return RectifiedFlowModel(RectifiedFlowConfig(act_fn=act, **_UNET))  # type: ignore[arg-type]


_NETWORKS: dict[str, Callable[[str], nn.Module]] = {
    "ddpm": _ddpm,
    "ncsn": _ncsn,
    "score_sde": _score_sde,
    "flow_matching": _flow_matching,
    "rectified_flow": _rectified_flow,
}


def _forward(model: nn.Module) -> list[float]:
    """The core network on fixed inputs, with every parameter redrawn from one seeded stream.

    Redrawn because the zero-initialised output layers make an untrained forward all zeros.
    """
    model.eval()
    lucid.manual_seed(7)
    with lucid.no_grad():
        for _, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
            p.copy_(lucid.randn(*p.shape) * 0.05)
        lucid.manual_seed(11)
        x = lucid.randn(2, 3, 16, 16)
        core = _core(model)
        t = (
            lucid.tensor([0.3, 0.7])
            if type(core).__name__ == "_VelocityField"
            else lucid.tensor([1, 3]).long()
        )
        return [round(v, 6) for v in core(x, t).reshape(-1).tolist()]


@pytest.mark.parametrize("family", sorted(_NETWORKS))
def test_a_different_activation_changes_the_forward(family: str) -> None:
    outputs = {act: _forward(_NETWORKS[family](act)) for act in _DISTINCT}
    for first in _DISTINCT:
        for second in _DISTINCT:
            if first < second:
                assert outputs[first] != outputs[second], f"{family}: {first} == {second}"


@pytest.mark.parametrize("family", sorted(_NETWORKS))
def test_swish_is_silu_to_the_last_bit(family: str) -> None:
    assert _forward(_NETWORKS[family]("swish")) == _forward(_NETWORKS[family]("silu"))


@pytest.mark.parametrize("family", sorted(_NETWORKS))
def test_the_activation_never_changes_what_a_checkpoint_holds(family: str) -> None:
    """Activations carry no parameters: ``act_fn`` leaves every key, shape and dtype alone."""

    def keys(model: nn.Module) -> list[tuple[str, tuple[int, ...], str]]:
        return [(k, tuple(v.shape), str(v.dtype)) for k, v in model.state_dict().items()]

    reference = keys(_NETWORKS[family]("silu"))
    assert all(keys(_NETWORKS[family](act)) == reference for act in ("relu", "gelu", "elu"))


@pytest.mark.parametrize("family", sorted(_NETWORKS))
def test_no_silu_is_called_when_another_activation_is_asked_for(family: str) -> None:
    """The functional twin of the layer scan: ``F.silu`` is never reached under ``relu``.

    The first assertion proves the trap works: under SiLU the same forward reaches it.
    """
    real = F.silu
    calls = {"n": 0}

    def counting(x: Any, *rest: Any, **kw: Any) -> Any:
        calls["n"] += 1
        return real(x, *rest, **kw)

    F.silu = counting  # type: ignore[assignment]
    try:
        _forward(_NETWORKS[family]("silu"))
        reached = calls["n"]
        calls["n"] = 0
        _forward(_NETWORKS[family]("relu"))
        left = calls["n"]
    finally:
        F.silu = real  # type: ignore[assignment]
    assert reached > 0, "the trap saw no SiLU under silu: the test proves nothing"
    assert left == 0, f"{family}: relu still reached F.silu {left} times"


def test_the_flow_matching_timestep_mlp_follows_the_activation() -> None:
    """The sibling the first fix missed: ``nn.TimestepEmbedding`` is SiLU inside."""
    assert type(_core(_flow_matching("relu")).time_mlp.act) is nn.ReLU
    assert type(_core(_flow_matching("silu")).time_mlp.act) is nn.SiLU


def test_the_ddpm_timestep_mlp_follows_the_activation() -> None:
    assert type(_core(_ddpm("gelu")).time_mlp.act) is nn.GELU
    assert type(_core(_ddpm("silu")).time_mlp.act) is nn.SiLU


@pytest.mark.parametrize("act", _ALL)
def test_the_unet_trains_and_samples_under_every_activation(act: str) -> None:
    """e2e from the public factory: forward + backward + an optimizer step, then inference."""
    import lucid.optim as optim

    model = lucid.models.create_model("ddpm_cifar_gen", **{**_UNET, "act_fn": act})
    loss = model(
        lucid.randn(2, 3, 16, 16), lucid.tensor([3, 9]).long(), target=lucid.randn(2, 3, 16, 16)
    ).loss
    assert loss is not None and bool(loss.isfinite().all().item())
    optimizer = optim.SGD(list(model.parameters()), lr=1e-2)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    model.eval()
    sample = model.generate(model.make_scheduler(), n_samples=1, num_inference_steps=2).samples
    assert tuple(sample.shape) == (1, 3, 16, 16) and bool(sample.isfinite().all().item())


# ---------------------------------------------------------------------------
# NCSN: the RefineNet is ELU throughout, so that backbone accepts nothing else
# ---------------------------------------------------------------------------


def _refinenet(**over: object) -> NCSNConfig:
    kwargs: dict[str, Any] = dict(
        sample_size=16,
        base_channels=8,
        channel_mult=(1, 2, 2, 2),
        num_res_blocks=1,
        attention_resolutions=(),
        resnet_groups=8,
        num_noise_levels=4,
        backbone="refinenet",
    )
    kwargs.update(over)
    return NCSNConfig(**kwargs)


@pytest.mark.parametrize("value", [v for v in _ALL if v != "elu"])
def test_the_refinenet_backbone_refuses_an_activation_it_does_not_apply(value: str) -> None:
    with pytest.raises(ValueError, match=r"NCSNConfig\(backbone='refinenet'\): act_fn"):
        _refinenet(act_fn=value)


def test_the_refinenet_backbone_builds_with_elu_and_the_unet_takes_every_activation() -> None:
    model = NCSNModel(_refinenet(act_fn="elu"))
    assert any("RefineNet" in type(m).__name__ for m in model.modules())
    for value in _ALL:
        NCSNConfig(act_fn=value, backbone="ddpm_unet")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# VQ-VAE: one shared set with the VAE (the annotation used to omit elu)
# ---------------------------------------------------------------------------


def test_vqvae_and_vae_annotate_the_same_activations() -> None:
    assert typing.get_type_hints(VQVAEConfig)["act_fn"] == GenerativeActivation
    assert (
        typing.get_type_hints(VQVAEConfig)["act_fn"] == typing.get_type_hints(VAEConfig)["act_fn"]
    )
    assert _accepted(VQVAEConfig) == _accepted(VAEConfig) == frozenset(_ALL)


def test_vqvae_builds_and_trains_under_elu() -> None:
    config = VQVAEConfig(
        sample_size=8,
        hidden_channels=8,
        residual_hidden_channels=8,
        embedding_dim=8,
        num_embeddings=16,
        act_fn="elu",
    )
    model = VQVAEForImageGeneration(config)
    out = model(lucid.randn(2, 3, 8, 8))
    assert out.loss is not None and bool(out.loss.isfinite().all().item())
    out.loss.backward()
    assert generative_activation("elu", lucid.tensor([-1.0])).tolist() != [-1.0]
