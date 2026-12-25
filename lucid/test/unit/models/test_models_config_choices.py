"""A mode field of a model config refuses a value its model cannot build (LCD-1165).

Many builders pick between layouts with ``if cfg.x == "a" ... else``, so a misspelt
``backbone="refinnet"`` used to build the other network without a word.  The class this
file closes is not any one field but "a string mode field the config does not refuse":

* **refusal** — every ``Literal``-typed or plain ``str`` field of every concrete config under
  ``lucid.models`` refuses an unknown value with a ``ValueError`` that names it.  The sites are
  found by walking the annotations, so a family added later is held without being listed; a
  field that is free text on purpose is in :data:`_FREE_TEXT` with the reason.
* **acceptance** — every value an annotation lists builds, or is in :data:`_NARROWER` with the
  reason the family handles fewer values than the shared base declares.
* **model side** — the values a config accepts are exactly the ones the model handles: a
  dispatch function that raises on a name is asked about every name in the zoo, and a field the
  model reads with ``if ... else`` is built once per accepted value and must come out different
  for each, so no accepted value falls through into another one's branch.

Only the fields LCD-1165 added a refusal for need a model-side probe; the ones validated earlier
are in :data:`_VALIDATED_BEFORE` and pinned by their own family tests.
"""

import dataclasses
import types
import typing
from collections.abc import Callable, Hashable
from typing import Any

import pytest

import lucid
import lucid.models  # noqa: F401  (imports every family, so every config subclass exists)
import lucid.nn as nn
from lucid.models._base import ModelConfig
from lucid.models._registry import _REGISTRY
from lucid.models._utils._generative import (
    GENERATIVE_ACTIVATION_LAYERS,
    flow_prior_log_prob,
    flow_prior_sample,
    generative_activation,
    make_beta_schedule,
    trace_probe,
)
from lucid.models._utils._reconstruction import image_reconstruction_loss
from lucid.models._utils._text import text_activation
from lucid.models.generative._common._config import TraceMethod
from lucid.models.generative.dit._model import DiTModel, _CrossAttentionBlock, _PlainBlock
from lucid.models.generative.dreamer import DreamerConfig, DreamerModel
from lucid.models.generative.dreamer_v2 import DreamerV2Config, DreamerV2Model
from lucid.models.generative.dreamer_v3 import DreamerV3Config, DreamerV3Model
from lucid.models.generative.flow_matching import FlowMatchingModel
from lucid.models.generative.flow_matching._model import _path_coefficients
from lucid.models.generative.jit import JiTForImageGeneration
from lucid.models.generative.mean_flow import MeanFlowForImageGeneration
from lucid.models.generative.ncsn import NCSNModel
from lucid.models.generative.nice import NICEModel
from lucid.models.generative.neural_ode import NeuralODEModel
from lucid.models.generative.rectified_flow import RectifiedFlowModel
from lucid.models.generative.stable_diffusion import StableDiffusionConfig
from lucid.models.generative.stable_diffusion._scheduler import DDIMScheduler
from lucid.models.generative.tvm import TVMForImageGeneration, TVMModel
from lucid.models.generative.vae import VAEForImageGeneration
from lucid.models.generative.vqvae import VQVAEForImageGeneration
from lucid.models.multimodal.clip import CLIPModel
from lucid.models.multimodal.clip._towers import _QuickGELU
from lucid.models.text.bert import BERTModel
from lucid.models.text.roformer import RoFormerModel
from lucid.models.text.transformer import TransformerConfig
from lucid.models.text.transformer._config import _LAYER_ACTIVATIONS
from lucid.models.text.transformer._model import _activation as _transformer_activation
from lucid.models.vision.ijepa import IJEPAModel
from lucid.models.vision.vjepa import VJEPAModel
from lucid.test.unit.compile import _zoo_matrix as zoo

# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

_BAD = "__nope__"


def _config_classes() -> list[type[ModelConfig]]:
    """Every concrete config class defined under ``lucid.models``, base tiers included."""
    found: dict[str, type[ModelConfig]] = {}
    stack: list[type[ModelConfig]] = [ModelConfig]
    while stack:
        for sub in stack.pop().__subclasses__():
            stack.append(sub)
            if sub.__module__.startswith("lucid.models.") and sub.model_type != "base":
                found[sub.__name__] = sub
    return [found[name] for name in sorted(found)]


def _literal_strings(hint: object) -> tuple[str, ...] | None:
    """The string values an annotation lists, or ``None`` if it holds no ``Literal`` of strings.

    Looks through ``X | None`` and ``tuple[X, ...]``: a per-stage tuple of modes (CSPNet's
    ``block_type``) lists the values of one entry.
    """
    origin = typing.get_origin(hint)
    if origin is typing.Literal:
        values = typing.get_args(hint)
        return values if all(isinstance(v, str) for v in values) else None
    if origin in (types.UnionType, typing.Union, tuple, list):
        for member in typing.get_args(hint):
            found = _literal_strings(member)
            if found is not None:
                return found
    return None


def _is_text(hint: object) -> bool:
    """Whether an annotation is plain ``str`` (optionally inside a union)."""
    if hint is str:
        return True
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        return any(_is_text(member) for member in typing.get_args(hint))
    return False


# A mode value that is valid only next to another field's value: the family's other mode would
# otherwise build a network that ignores it.  Every value of the field is tried with these set.
_COMPANION: dict[tuple[str, str], dict[str, object]] = {
    ("NCSNConfig", "backbone"): {"act_fn": "elu"}  # RefineNet applies ELU and nothing else
}


@dataclasses.dataclass(frozen=True)
class _Site:
    """One string mode field of one config class."""

    config_class: type[ModelConfig]
    field: str
    #: The values the annotation lists; ``None`` for a plain ``str`` field.
    listed: tuple[str, ...] | None
    #: Whether the field is a tuple holding one mode per stage.
    per_entry: bool

    @property
    def key(self) -> tuple[str, str]:
        return (self.config_class.__name__, self.field)

    @property
    def id(self) -> str:
        return f"{self.config_class.__name__}.{self.field}"

    def spread(self, value: str) -> object:
        """``value`` in the shape the field takes: a tuple of it for a per-stage field."""
        if not self.per_entry:
            return value
        default = getattr(self.config_class(), self.field)
        return tuple(value for _ in default)

    def accepts(self, value: str) -> bool:
        try:
            self.config_class(**{**_COMPANION.get(self.key, {}), self.field: self.spread(value)})
        except ValueError:
            return False
        return True


def _sites() -> list[_Site]:
    sites: list[_Site] = []
    for config_class in _config_classes():
        hints = typing.get_type_hints(config_class)
        default = config_class()
        for f in dataclasses.fields(config_class):
            if not f.init:
                continue
            hint = hints[f.name]
            listed = _literal_strings(hint)
            if listed is None and not _is_text(hint):
                continue
            sites.append(
                _Site(config_class, f.name, listed, isinstance(getattr(default, f.name), tuple))
            )
    return sites


_SITES = _sites()
_BY_KEY = {site.key: site for site in _SITES}


def _site_ids(sites: list[_Site]) -> list[str]:
    return [site.id for site in sites]


# Free text on purpose: the config cannot say which strings are valid, and why.
_FREE_TEXT: dict[tuple[str, str], str] = {
    (
        "CoAtNetConfig",
        "variant",
    ): "an informational label of the checkpointed variant; no builder reads it",
    (
        "CvTConfig",
        "variant",
    ): "an informational label of the checkpointed variant; no builder reads it",
    (
        "PVTConfig",
        "variant",
    ): "an informational label of the checkpointed variant; no builder reads it",
}

# A family handles fewer of the values its annotation lists than the shared base declares.
_NARROWER: dict[tuple[str, str], tuple[frozenset[str], str]] = {
    ("StableDiffusionConfig", "beta_schedule"): (
        frozenset({"cosine"}),
        "the family's sampler schedule builds linear and scaled_linear only",
    ),
    ("CLIPConfig", "act_fn"): (
        frozenset({"gelu", "relu", "silu"}),
        "both towers build QuickGELU, the activation the released weights were trained with",
    ),
    ("TransformerConfig", "hidden_act"): (
        frozenset({"silu", "swish"}),
        "nn.TransformerEncoderLayer runs relu or gelu; the other two have no layer",
    ),
}

# Fields a config refused before LCD-1165; the family's own test covers the model side.
_VALIDATED_BEFORE = frozenset(
    {
        ("CSPNetConfig", "stem_pool"),
        ("CSPNetConfig", "block_type"),
        ("DreamerV3Config", "dense_init"),
        ("FCNConfig", "backbone"),
        ("FCNConfig", "variant"),
        ("InceptionConfig", "version"),
        ("LeNetConfig", "activation"),
        ("LeNetConfig", "pooling"),
        ("MobileNetV3Config", "variant"),
        ("MobileNetV4Config", "variant"),
        ("RectifiedFlowConfig", "t_schedule"),
        ("ResNetConfig", "block_type"),
        ("SENetConfig", "block_type"),
        ("SKNetConfig", "block_type"),
        ("ScoreSDEConfig", "sde_type"),
        ("UNetConfig", "block"),
        ("VJEPA2Config", "objective"),
        ("ViTConfig", "classifier"),
    }
)

_UNIVERSE: tuple[str, ...] = tuple(
    sorted(
        {value for site in _SITES for value in site.listed or ()}
        | {"quick_gelu", "gelu_new", "tanh", "swish", "elu", _BAD}
    )
)

_CHOICE_SITES = [site for site in _SITES if site.key not in _FREE_TEXT]
_LISTED_SITES = [site for site in _SITES if site.listed is not None]


# ---------------------------------------------------------------------------
# Refusal and acceptance — every site, found by annotation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("site", _CHOICE_SITES, ids=_site_ids(_CHOICE_SITES))
def test_every_mode_field_refuses_an_unknown_value(site: _Site) -> None:
    with pytest.raises(ValueError, match=site.field):
        site.config_class(**{**_COMPANION.get(site.key, {}), site.field: site.spread(_BAD)})


@pytest.mark.parametrize("site", _LISTED_SITES, ids=_site_ids(_LISTED_SITES))
def test_every_listed_value_builds_unless_the_family_says_why_not(site: _Site) -> None:
    assert site.listed is not None
    narrower, _ = _NARROWER.get(site.key, (frozenset(), ""))
    for value in site.listed:
        if value in narrower:
            assert not site.accepts(value), f"{site.id}: {value!r} is declared narrower but built"
        else:
            assert site.accepts(
                value
            ), f"{site.id}: the annotation lists {value!r}, the config refuses it"


def test_the_free_text_table_is_current() -> None:
    for key, reason in _FREE_TEXT.items():
        assert reason, key
        site = _BY_KEY[key]
        assert (
            site.listed is None
        ), f"{site.id} lists its values now: validate it and drop the entry"
        assert site.accepts(_BAD), f"{site.id} refuses an unknown value now: drop the entry"


def test_the_narrower_table_is_current() -> None:
    for key, (values, reason) in _NARROWER.items():
        assert reason, key
        site = _BY_KEY[key]
        assert site.listed is not None and values <= set(site.listed), key


def test_the_site_walk_sees_the_zoo() -> None:
    """The guard on the guard: the discovery must not quietly shrink to a few families."""
    assert len(_SITES) >= 90
    ids = {site.id for site in _SITES}
    assert {
        "NCSNConfig.backbone",
        "DiTConfig.conditioning",
        "BERTConfig.hidden_act",
        "VAEConfig.recon_loss",
        "NICEConfig.input_reorder",
        "CSPNetConfig.block_type",
        "ResNetConfig.block_type",
        "IJEPAConfig.objective",
        "CLIPConfig.act_fn",
    } <= ids
    domains = {site.config_class.__module__.split(".")[2] for site in _SITES}
    assert {"vision", "text", "generative", "multimodal"} <= domains


# ---------------------------------------------------------------------------
# Model side — the accepted set is what the model handles
# ---------------------------------------------------------------------------


def _accepted(site: _Site) -> tuple[str, ...]:
    """The values of the zoo's vocabulary that the config accepts."""
    return tuple(value for value in _UNIVERSE if site.accepts(value))


def _ok(call: Callable[[], object]) -> bool:
    """Whether a dispatch the model owns takes the name (``ValueError`` / ``KeyError`` = no)."""
    try:
        call()
    except (ValueError, KeyError):
        return False
    return True


def _registered_config(config_class: type[ModelConfig], **extra: object) -> ModelConfig:
    """The smallest registered factory's config for ``config_class``, shrunk and overridden."""
    pool = [
        (e.params or 10**12, n, e)
        for n, e in _REGISTRY.items()
        if type(e.default_config) is config_class
    ]
    _, name, entry = min(pool, key=lambda item: item[:2])
    overrides = {
        **zoo.shrink(entry.default_config),
        **zoo.SPECS.get(str(entry.family), zoo.Spec()).overrides,
    }
    return dataclasses.replace(entry.default_config, **{**overrides, **extra})


def _signature(model: nn.Module) -> Hashable:
    """Every parameter and buffer of ``model`` by name and shape."""
    return tuple((name, tuple(t.shape)) for name, t in model.state_dict().items())


def _all_different(by_value: dict[str, Hashable]) -> None:
    """No two accepted values built the same thing: none fell through into another's branch."""
    assert len(by_value) >= 2, "a choice with one value has nothing to tell apart"
    seen: dict[Hashable, str] = {}
    for value, what in by_value.items():
        assert what not in seen, f"{value!r} builds exactly what {seen[what]!r} builds"
        seen[what] = value


def _fingerprint(tensor: lucid.Tensor) -> Hashable:
    return tuple(round(float(v), 6) for v in tensor.reshape(-1).tolist())


def _same_values(site: _Site, handled: set[str]) -> None:
    assert handled == set(
        _accepted(site)
    ), f"{site.id}: the model handles {sorted(handled)}, the config accepts {sorted(_accepted(site))}"


# -- function and table dispatch: ask the model's own function about every name ----------------


def _probe_generative_activation(site: _Site) -> None:
    x = lucid.tensor([-1.0, 0.5])
    handled = {v for v in _UNIVERSE if _ok(lambda v=v: generative_activation(v, x))}
    assert set(GENERATIVE_ACTIVATION_LAYERS) == handled, "the layer table names the function's set"
    if set(_accepted(site)) == _SILU_NAMES:
        _probe_silu_only_activation(site)
        return
    _same_values(site, handled)


# SiLU under both its names: the architecture (adaLN modulation, SwiGLU, the released weights)
# fixes it, so a family accepts these two and refuses the rest.  That every such family builds
# SiLU, and no other activation, is walked over the whole zoo in ``test_models_act_fn``.
_SILU_NAMES = {"silu", "swish"}


def _probe_silu_only_activation(site: _Site) -> None:
    x = lucid.tensor([-1.0, 0.5])
    assert set(_accepted(site)) == _SILU_NAMES
    assert generative_activation("silu", x).tolist() == generative_activation("swish", x).tolist()
    assert GENERATIVE_ACTIVATION_LAYERS["silu"] is GENERATIVE_ACTIVATION_LAYERS["swish"]
    assert GENERATIVE_ACTIVATION_LAYERS["silu"] is nn.SiLU


def _probe_text_activation(site: _Site) -> None:
    x = lucid.tensor([-1.0, 0.5])
    if site.config_class is TransformerConfig:
        # The stock layers take relu or gelu; the table maps each accepted name onto one of them.
        assert set(_accepted(site)) == set(_LAYER_ACTIVATIONS)
        layer_names = set(_LAYER_ACTIVATIONS.values())
        assert layer_names == {"relu", "gelu"}
        for name in _LAYER_ACTIVATIONS:
            nn.TransformerEncoderLayer(8, 2, 16, activation=_LAYER_ACTIVATIONS[name])
            config = TransformerConfig(
                hidden_size=8,
                num_attention_heads=2,
                intermediate_size=16,
                hidden_act=name,
                decoder_vocab_size=None,
                num_hidden_layers=1,
                num_decoder_layers=1,
                vocab_size=16,
                max_position_embeddings=16,
                pad_token_id=0,
            )
            assert _transformer_activation(config) == _LAYER_ACTIVATIONS[name]
        return
    handled = {v for v in _UNIVERSE if _ok(lambda v=v: text_activation(v, x))}
    _same_values(site, handled)


def _probe_clip_activation(site: _Site) -> None:
    model = CLIPModel(_registered_config(site.config_class))
    kinds = {type(m).__name__ for m in model.modules()}
    assert _QuickGELU.__name__ in kinds and not kinds & {"GELU", "ReLU", "SiLU"}
    assert _accepted(site) == ("quick_gelu",)


def _probe_beta_schedule(site: _Site) -> None:
    if site.config_class is StableDiffusionConfig:
        handled = {v for v in _UNIVERSE if site.accepts(v)}
        by_value = {
            v: _fingerprint(DDIMScheduler(StableDiffusionConfig(beta_schedule=v)).betas[::97])
            for v in handled
        }
        _all_different(by_value)
        return
    handled = {v for v in _UNIVERSE if _ok(lambda v=v: make_beta_schedule(8, v))}
    _same_values(site, handled)


def _probe_prior(site: _Site) -> None:
    h = lucid.zeros(2, 3)
    handled = {v for v in _UNIVERSE if _ok(lambda v=v: flow_prior_log_prob(v, h))}
    sampled = {v for v in _UNIVERSE if _ok(lambda v=v: flow_prior_sample(v, (2, 3)))}
    assert handled == sampled
    _same_values(site, handled)


def _probe_trace_noise(site: _Site) -> None:
    like = lucid.zeros(2, 3)
    _same_values(site, {v for v in _UNIVERSE if _ok(lambda v=v: trace_probe(like, v))})


def _probe_path(site: _Site) -> None:
    t = lucid.tensor(0.3)
    handled = {
        v
        for v in _UNIVERSE
        if _ok(lambda v=v: _path_coefficients(v, t, sigma_min=1e-4, beta_min=0.1, beta_max=20.0))
    }
    _same_values(site, handled)


def _probe_trace_method(site: _Site) -> None:
    accepted = _accepted(site)
    assert set(accepted) == set(typing.get_args(TraceMethod)) == {"exact", "hutchinson"}
    for value in accepted:
        config = dataclasses.replace(site.config_class(), trace_method=value)
        assert config.resolved_trace_method == value
    default = site.config_class()
    assert default.resolved_trace_method in accepted
    wide = dataclasses.replace(default, exact_trace_max_dim=1)
    assert wide.resolved_trace_method == "hutchinson"


def _probe_time_conditioning(site: _Site) -> None:
    r, t = lucid.tensor([0.2]), lucid.tensor([0.7])
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        model = MeanFlowForImageGeneration(
            _registered_config(site.config_class, time_conditioning=value)
        )
        trunk = model.mean_flow
        inputs = trunk._time_inputs(r, t)
        assert len(inputs) == trunk._num_time_inputs()
        seen[value] = tuple(_fingerprint(x) for x in inputs)
    _all_different(seen)
    # the model's table names exactly the accepted modes
    model = MeanFlowForImageGeneration(_registered_config(site.config_class))
    handled = set()
    for value in _UNIVERSE:
        object.__setattr__(model.mean_flow.config, "time_conditioning", value)
        if _ok(model.mean_flow._num_time_inputs):
            handled.add(value)
    _same_values(site, handled)


def _probe_time_sampler(site: _Site) -> None:
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        config = _registered_config(site.config_class, time_sampler=value)
        model: Any
        if site.config_class.__name__ == "TVMConfig":
            model = TVMForImageGeneration(config)
        else:
            model = MeanFlowForImageGeneration(config)
        lucid.manual_seed(5)
        draws = model._sample_times(8, "cpu")
        seen[value] = tuple(_fingerprint(d) for d in draws)
    _all_different(seen)


def _probe_time_embedding_init(site: _Site) -> None:
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        lucid.manual_seed(3)
        model = TVMModel(_registered_config(site.config_class, time_embedding_init=value))
        seen[value] = _fingerprint(model.time_embed.fc1.weight[:2, :4])
    _all_different(seen)


# -- structure: build once per accepted value, the parameters must differ ----------------------


def _probe_backbone(site: _Site) -> None:
    assert (
        site.config_class.__name__ == "NCSNConfig"
    ), "NCSN is the one family with a backbone choice"
    # RefineNet fixes four cascades, so the registered six-stage ladder is cut to four.
    fits = {
        "channel_mult": (1, 2, 2, 2),
        "sample_size": 16,
        "base_channels": 16,
        "resnet_groups": 8,
        "act_fn": "elu",  # RefineNet applies ELU only (LCD-1166)
    }
    seen = {
        value: type(
            NCSNModel(_registered_config(site.config_class, backbone=value, **fits)).unet
        ).__name__
        for value in _accepted(site)
    }
    _all_different(seen)


def _probe_conditioning(site: _Site) -> None:
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        model = DiTModel(_registered_config(site.config_class, conditioning=value))
        seen[value] = (
            tuple(sorted({type(b).__name__ + str(getattr(b, "gated", "")) for b in model.blocks})),
            _signature(model),
        )
        kinds = {type(b) for b in model.blocks}
        assert (_CrossAttentionBlock in kinds) == (value == "cross_attention")
        assert (_PlainBlock in kinds) == (value == "in_context")
    _all_different(seen)


def _probe_field(site: _Site) -> None:
    fields = {"_PlanarField", "_VectorField"}
    seen = {}
    for value in _accepted(site):
        model = NeuralODEModel(_registered_config(site.config_class, field=value))
        built = {type(m).__name__ for m in model.modules()} & fields
        assert len(built) == 1, f"{value!r} built {sorted(built)}"
        seen[value] = built.pop()
    _all_different(seen)


def _probe_rectified_flow_structure(site: _Site) -> None:
    seen = {
        value: _signature(
            RectifiedFlowModel(_registered_config(site.config_class, **{site.field: value}))
        )
        for value in _accepted(site)
    }
    _all_different(seen)


def _probe_action_space(site: _Site) -> None:
    models: dict[type[ModelConfig], type[nn.Module]] = {
        DreamerConfig: DreamerModel,
        DreamerV2Config: DreamerV2Model,
        DreamerV3Config: DreamerV3Model,
    }
    seen = {
        value: _signature(
            models[site.config_class](_registered_config(site.config_class, action_space=value))
        )
        for value in _accepted(site)
    }
    _all_different(seen)


def _probe_actor_grad(site: _Site) -> None:
    accepted = _accepted(site)
    assert set(accepted) == {"auto", "dynamics", "reinforce", "both"}
    for value in set(accepted) - {"auto"}:
        for space in ("continuous", "discrete"):
            config = dataclasses.replace(site.config_class(), actor_grad=value, action_space=space)
            assert config.resolved_actor_grad == value
    auto = {
        space: dataclasses.replace(
            site.config_class(), actor_grad="auto", action_space=space
        ).resolved_actor_grad
        for space in ("continuous", "discrete")
    }
    assert auto == {"continuous": "dynamics", "discrete": "reinforce"}


def _probe_position_embedding_type(site: _Site) -> None:
    accepted = _accepted(site)
    assert len(accepted) == 1, "only one position scheme is built"
    names = {n for n, _ in _registered_model(site).named_parameters()}
    has_table = any("position_embeddings" in n for n in names)
    assert has_table == (accepted == ("absolute",))


def _registered_model(site: _Site) -> nn.Module:
    models: dict[str, type[nn.Module]] = {"BERTConfig": BERTModel, "RoFormerConfig": RoFormerModel}
    return models[site.config_class.__name__](_registered_config(site.config_class))


# -- behaviour: build once per accepted value, the output must differ --------------------------


def _probe_recon_loss(site: _Site) -> None:
    wrapper = {"VAEConfig": VAEForImageGeneration, "VQVAEConfig": VQVAEForImageGeneration}[
        site.config_class.__name__
    ]
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        model = wrapper(_registered_config(site.config_class, recon_loss=value))
        lucid.manual_seed(1)
        target = lucid.rand(2, 3, 4, 4)
        recon = lucid.rand(2, 3, 4, 4)
        loss = image_reconstruction_loss(recon, target, model._recon_loss)
        seen[value] = _fingerprint(loss.reshape(1))
    _all_different(seen)


def _probe_input_reorder(site: _Site) -> None:
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        lucid.manual_seed(2)
        model = NICEModel(_registered_config(site.config_class, input_reorder=value))
        lucid.manual_seed(4)
        x = lucid.randn(2, model.config.input_dim)
        seen[value] = _fingerprint(model.log_prob(x))
    _all_different(seen)


def _probe_objective(site: _Site) -> None:
    models: dict[str, Any] = {"IJEPAConfig": IJEPAModel, "VJEPAConfig": VJEPAModel}
    lucid.manual_seed(6)
    prediction, target = lucid.randn(2, 5, 4), lucid.randn(2, 5, 4)
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        model = models[site.config_class.__name__](
            _registered_config(site.config_class, objective=value)
        )
        seen[value] = _fingerprint(model._discrepancy(prediction, target).reshape(1))
    _all_different(seen)


def _probe_prediction_type(site: _Site) -> None:
    """DDPM reads all three (its ε / x0 / v conversion, and the scheduler); DiT and Stable
    Diffusion train and sample the noise only, so they accept ``epsilon`` and nothing else."""
    from lucid.models.generative.ddpm import DDPMConfig, DDPMForImageGeneration

    if site.config_class.__name__ in ("DiTConfig", "StableDiffusionConfig"):
        assert _accepted(site) == ("epsilon",), site.id
        return
    seen: dict[str, Hashable] = {}
    for value in _accepted(site):
        config = DDPMConfig(
            sample_size=8,
            out_channels=6,
            base_channels=16,
            channel_mult=(1, 2),
            num_res_blocks=1,
            attention_resolutions=(4,),
            resnet_groups=8,
            learn_sigma=True,
            num_train_timesteps=20,
            prediction_type=value,
        )
        model = DDPMForImageGeneration(config)
        assert model.make_scheduler().prediction_type == value  # the scheduler takes it too
        lucid.manual_seed(7)
        pred, x_t = lucid.randn(2, 3, 8, 8), lucid.randn(2, 3, 8, 8)
        t = lucid.tensor([3, 11])
        seen[value] = _fingerprint(model._to_x_start(pred, x_t, t)[0, 0, 0])
    _all_different(seen)


def _probe_solver(site: _Site) -> None:
    """The config takes exactly the names ``lucid.diffeq`` integrates, and each model runs the
    one it was given: three fixed-step methods give three different samples."""
    y0, grid = lucid.ones(1), [0.0, 0.5, 1.0]
    names = ("euler", "RK4", "rk-4", "implicit_adams", "Radau_IIA3", "dopri5", "tsit5", "rk44")
    handled = {v for v in names if _ok(lambda v=v: lucid.diffeq.odeint(_decay, y0, grid, method=v))}
    accepted = {v for v in names if site.accepts(v)}
    steps: dict[str, int] = {}
    if site.config_class.__name__ == "NeuralODEConfig":
        # Its step count is a config field: fixed-step names need it, adaptive ones refuse it.
        steps = {"solver_steps": 2}
        accepted |= {v for v in names if _ok(lambda v=v: site.config_class(solver=v, **steps))}
    assert handled == accepted == set(names) - {"rk44"}
    models: dict[str, Any] = {
        "FlowMatchingConfig": FlowMatchingModel,
        "NeuralODEConfig": NeuralODEModel,
        "RectifiedFlowConfig": RectifiedFlowModel,
    }
    seen: dict[str, Hashable] = {}
    for value in ("euler", "midpoint", "rk4"):
        lucid.manual_seed(8)
        model = models[site.config_class.__name__](
            _registered_config(site.config_class, solver=value, **steps)
        ).eval()
        for p in model.parameters():
            nn.init.normal_(p, std=0.1)
        lucid.manual_seed(9)
        size = model.config.sample_size
        height, width = size if isinstance(size, tuple) else (size, size)
        x = lucid.randn(1, model.config.in_channels, height, width)
        if isinstance(model, NeuralODEModel):  # one solve over its two end points
            out = model.decode(x.reshape(1, -1))
        else:
            out = model.sample(noise=x, steps=2)
        seen[value] = _fingerprint(out)
    _all_different(seen)


def _probe_sampling_method(site: _Site) -> None:
    """Each stepper the config lists gives its own sample."""
    seen: dict[str, Hashable] = {}
    for value in ("heun", "euler"):
        lucid.manual_seed(8)
        config = _registered_config(site.config_class, sampling_method=value)
        model = JiTForImageGeneration(config).eval()
        for p in model.parameters():
            nn.init.normal_(p, std=0.1)
        lucid.manual_seed(9)
        size = model.config.sample_size
        assert isinstance(size, int)
        noise = lucid.randn(1, model.config.in_channels, size, size)
        seen[value] = _fingerprint(model.generate(1, steps=2, noise=noise).samples)
    _all_different(seen)


def _decay(t: lucid.Tensor, y: lucid.Tensor) -> lucid.Tensor:
    return -y


_PROBES: dict[str, Callable[[_Site], None]] = {
    "solver": _probe_solver,
    "sampling_method": _probe_sampling_method,
    "act_fn": lambda site: (
        _probe_clip_activation(site)
        if site.config_class.__module__.startswith("lucid.models.multimodal")
        else _probe_generative_activation(site)
    ),
    "cnn_act": _probe_generative_activation,
    "hidden_act": _probe_text_activation,
    "position_embedding_type": _probe_position_embedding_type,
    "beta_schedule": _probe_beta_schedule,
    "prediction_type": _probe_prediction_type,
    "conditioning": _probe_conditioning,
    "action_space": _probe_action_space,
    "actor_grad": _probe_actor_grad,
    "path": _probe_path,
    "trace_method": _probe_trace_method,
    "trace_noise": _probe_trace_noise,
    "time_conditioning": _probe_time_conditioning,
    "time_sampler": _probe_time_sampler,
    "time_embedding_init": _probe_time_embedding_init,
    "backbone": _probe_backbone,
    "input_reorder": _probe_input_reorder,
    "prior": _probe_prior,
    "field": _probe_field,
    "embedding_type": _probe_rectified_flow_structure,
    "progressive": _probe_rectified_flow_structure,
    "progressive_input": _probe_rectified_flow_structure,
    "recon_loss": _probe_recon_loss,
    "objective": _probe_objective,
}

# A base tier builds no model, and a family may carry a shared field its model never reads.
_NO_MODEL_SIDE: dict[tuple[str, str], str] = {
    ("MultimodalModelConfig", "act_fn"): "a base tier; CLIP narrows it and is probed",
    (
        "DiTConfig",
        "beta_schedule",
    ): "DiT feeds the field to make_beta_schedule, probed on the base tier",
    (
        "DDPMConfig",
        "beta_schedule",
    ): "DDPM feeds the field to make_beta_schedule, probed on the base tier",
}

# The listed modes, and ``solver``: a plain ``str`` whose names ``lucid.diffeq`` owns.
_PROBED_SITES = [
    site
    for site in _CHOICE_SITES
    if (site.listed is not None or site.field == "solver")
    and site.key not in _VALIDATED_BEFORE
    and site.key not in _NO_MODEL_SIDE
]


@pytest.mark.parametrize("site", _PROBED_SITES, ids=_site_ids(_PROBED_SITES))
def test_the_accepted_values_are_what_the_model_handles(site: _Site) -> None:
    _PROBES[site.field](site)


def test_every_added_refusal_has_a_model_side_probe() -> None:
    """A mode field validated by this change names no probe-less site."""
    unprobed = [site.id for site in _PROBED_SITES if site.field not in _PROBES]
    assert (
        not unprobed
    ), f"no model-side probe for {unprobed}: write one, or say why in _NO_MODEL_SIDE"
    assert len(_PROBED_SITES) >= 45


def test_the_exemption_tables_name_real_sites() -> None:
    for table in (_NO_MODEL_SIDE, _VALIDATED_BEFORE, _FREE_TEXT, _NARROWER, _COMPANION):
        for key in table:
            assert key in _BY_KEY, key
    assert not set(_VALIDATED_BEFORE) & set(_NO_MODEL_SIDE)
