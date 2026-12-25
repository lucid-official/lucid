"""Every zoo config refuses a size that is zero or negative, and a rate outside ``[0, 1)``.

LCD-1109 / LCD-1113 / LCD-1118 closed the classes one field name at a time, and the
depth sweep that guarded them follows a name pattern (``depth|layers|repeats...``),
so a field called ``num_attention_heads`` or ``frequency_embedding_size`` slipped
through it: ``BERTConfig(num_attention_heads=-1)`` was accepted (``768 % -1 == 0``),
``num_attention_heads=0`` was a raw ``ZeroDivisionError``, and about sixty more
integer fields in thirty configs took ``-1`` and built a model that fails later.

This file follows the *type*, not the name.  For every config class defined under
``lucid.models`` it finds each ``int`` field (a scalar, an entry of a tuple, a leaf of
a nested tuple, an ``int | None`` left unset) from the dataclass itself, and tries
``-1`` and ``0`` in each one:

* the value must be refused with a ``ValueError`` (not a ``ZeroDivisionError`` or a
  ``TypeError``), unless the field is in a small allow-list below that says why the
  value is legitimate;
* every allow-list entry must really be accepted, so the list cannot go stale and
  cannot hide a field that was later hardened.

A field added to any config later is held to the rule without anyone listing it:
a new count that accepts ``-1`` fails here, and a new one where ``0`` is genuine
has to say so, with a reason, in the allow-list.

Dropout-like rates (``dropout``, ``drop_path_rate``, ``attention_dropout``, ...) are
swept the same way, by name: one rule for the whole zoo, ``[0, 1)``.
"""

import dataclasses
import math
import re
import types
import typing
from typing import Any

import pytest

import lucid.models  # noqa: F401  (imports every family, so every config subclass exists)
from lucid.models._base import ModelConfig
from lucid.models._utils._common import (
    TokenIdRangeError,
    check_divisible,
    check_dropout,
    check_finite,
    check_non_negative,
    check_open_probability,
    check_positive,
    check_probability,
    check_token_ids,
)
from lucid.models.generative.flow_matching import FlowMatchingConfig
from lucid.models.generative.neural_ode import NeuralODEConfig
from lucid.models.generative.rectified_flow import RectifiedFlowConfig
from lucid.models.text.bert import BERTConfig
from lucid.models.text.gpt2 import GPT2Config
from lucid.models.text.t5 import T5Config
from lucid.models.text.transformer import TransformerConfig
from lucid.models.vision._common import _detection_transformer, _rcnn
from lucid.models.vision.detr import DETRConfig
from lucid.models.vision.mask2former import Mask2FormerConfig
from lucid.models.vision.maskformer import MaskFormerConfig

# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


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


_CONFIGS = _config_classes()

type _Path = tuple[int, ...]


def _int_leaves(value: object, path: _Path = ()) -> list[_Path]:
    """Index path of every ``int`` (``bool`` is not one) inside a nested tuple."""
    if isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [path]
    if isinstance(value, tuple):
        return [leaf for i, item in enumerate(value) for leaf in _int_leaves(item, (*path, i))]
    return []


def _with_leaf(value: object, path: _Path, bad: object) -> object:
    """``value`` with the entry at ``path`` replaced by ``bad``."""
    if not path:
        return bad
    assert isinstance(value, tuple)
    head, rest = path[0], path[1:]
    return (*value[:head], _with_leaf(value[head], rest, bad), *value[head + 1 :])


def _unset_int(config_class: type[ModelConfig], field: dataclasses.Field[Any]) -> bool:
    """Whether ``field`` is an ``int | None`` whose default leaves it unset."""
    hint = typing.get_type_hints(config_class)[field.name]
    members = typing.get_args(hint) if isinstance(hint, types.UnionType) else ()
    return int in members and type(None) in members


type _Site = tuple[type[ModelConfig], str, _Path]


def _int_sites() -> list[_Site]:
    """Every ``(config, field, path)`` that holds an ``int`` the model reads as a size."""
    sites: list[_Site] = []
    for config_class in _CONFIGS:
        default = config_class()
        for field in dataclasses.fields(config_class):
            if not field.init:
                continue
            value = getattr(default, field.name)
            leaves = [()] if value is None and _unset_int(config_class, field) else []
            leaves += _int_leaves(value)
            sites += [(config_class, field.name, path) for path in leaves]
    return sites


_SITES = _int_sites()


def _label(field: str, path: _Path) -> str:
    return field + "".join(f"[{i}]" for i in path)


_SITE_FIELDS = {(c.__name__, field) for c, field, _ in _SITES}

# ---------------------------------------------------------------------------
# What is legitimate.  Every entry is accepted (the test checks it), so the list
# says exactly where a refusal is *not* the rule, and why.
# ---------------------------------------------------------------------------

#: A token id: 0 is a real id.  Ids are held to ``[0, vocab_size)`` (see the token-id section
#: below), so -1 is refused too, except where the id is handed to ``Embedding(padding_idx=...)``.
_TOKEN_IDS = {"pad_token_id", "bos_token_id", "eos_token_id", "decoder_start_token_id"}
_TOKEN_SITES = {key for key in _SITE_FIELDS if key[1] in _TOKEN_IDS}
#: ``pad_token_id`` becomes ``Embedding(padding_idx=...)``, where a negative index counts from the end.
_PAD_FROM_END = {("BERTConfig", "pad_token_id"), ("RoFormerConfig", "pad_token_id")}

#: ``(config, field)`` where ``0`` builds the model and means "none" (or "no stage").
_ZERO_OK: dict[tuple[str, str], str] = {
    # transformer / residual stages the builders leave empty without complaint
    **{
        (cfg, "depths"): "a zero-depth stage builds empty"
        for cfg in (
            "CSPNetConfig",
            "ConvNeXtConfig",
            "CrossViTConfig",
            "CvTConfig",
            "EfficientFormerConfig",
            "InceptionNeXtConfig",
            "MaxViTConfig",
            "PVTConfig",
            "SwinConfig",
        )
    },
    ("ViTConfig", "depth"): "a trunk of no blocks",
    ("DenseNetConfig", "block_config"): "a dense block with no layers",
    ("EfficientFormerConfig", "num_vit"): "no attention blocks, an all-MetaBlock net",
    ("DETRConfig", "num_encoder_layers"): "no encoder (the reference accepts 0)",
    ("DETRConfig", "num_decoder_layers"): "no decoder layers",
    ("MaskFormerConfig", "num_encoder_layers"): "no pixel-decoder encoder",
    ("MaskFormerConfig", "num_decoder_layers"): "no decoder layers",
    ("Mask2FormerConfig", "swin_depths"): "a zero-depth Swin stage builds empty",
    ("Mask2FormerConfig", "num_encoder_layers"): "no pixel-decoder encoder",
    ("EfficientDetConfig", "fpn_repeats"): "no BiFPN layers",
    ("EfficientDetConfig", "head_repeats"): "no head convs",
    ("EfficientDetConfig", "phi"): "D0 is phi=0; phi only labels the scaling row",
    ("MaskRCNNConfig", "mask_num_convs"): "a mask head with no intermediate convs",
    ("VQVAEConfig", "num_residual_layers"): "no residual stack",
    ("VJEPA2Config", "num_pooler_layers"): "cross-attention only, no self-attention pooler",
    # a switch whose off position is 0
    ("DIAMONDConfig", "attn_depths"): "0 = no attention at that resolution",
    ("DIAMONDConfig", "burn_in"): "no burn-in frames",
    ("DriftingConfig", "noise_classes"): "no style codebook",
    ("DriftingConfig", "n_cls_tokens"): "no in-context tokens",
    ("DriftingConfig", "neg_per_sample"): "no guidance negatives",
    ("JiTConfig", "in_context_len"): "no class tokens",
    ("JiTConfig", "in_context_start"): "the class tokens enter before the first block",
    ("FasterRCNNConfig", "roi_sampling_ratio"): "0 = adaptive sampling (RoIAlign)",
    ("MaskRCNNConfig", "roi_sampling_ratio"): "0 = adaptive sampling (RoIAlign)",
    ("RCNNConfig", "context_pad"): "a tight crop",
    ("ResNeStConfig", "drop_block_size"): "DropBlock is skipped under one pixel",
    ("SKNetConfig", "min_attn_channels"): "no floor (Eq. 4)",
    ("ScoreSDEConfig", "corrector_steps"): "predictor only, no corrector",
    ("StableDiffusionConfig", "steps_offset"): "the offset is optional",
    # an index, a label or a derived value, not a size
    ("FCNConfig", "ignore_index"): "a class index (and -100 is the usual 'ignore')",
    ("YOLOV3Config", "anchor_masks"): "an index into the anchor table",
}
_ZERO_OK |= dict.fromkeys(_TOKEN_SITES, "a token id")

#: ``(config, field)`` where a negative value is legitimate.
_NEGATIVE_OK: dict[tuple[str, str], str] = {
    ("FCNConfig", "ignore_index"): "a class index (and -100 is the usual 'ignore')"
}
_NEGATIVE_OK |= dict.fromkeys(
    _PAD_FROM_END, "a padding_idx, which counts from the end of the table"
)


def test_the_sweep_sees_the_whole_zoo() -> None:
    """A guard on the guard: the discovery must not come up short or skip a domain."""
    names = {(c.__name__, field) for c, field, _ in _SITES}
    assert {
        # the fields LCD-1129 found by hand, in every domain
        ("BERTConfig", "num_attention_heads"),
        ("GPT2Config", "intermediate_size"),
        ("T5Config", "max_position_embeddings"),
        ("TransformerConfig", "num_attention_heads"),
        ("DiTConfig", "num_classes"),
        ("MeanFlowConfig", "num_classes"),
        ("TVMConfig", "frequency_embedding_size"),
        ("EfficientDetConfig", "fpn_channels"),
        ("EfficientFormerConfig", "num_heads"),
        ("FCNConfig", "classifier_hidden_channels"),
        ("RealNVPConfig", "num_bits"),
        ("Mask2FormerConfig", "swin_embed_dim"),
        ("YOLOV3Config", "strides"),
        # an ``int | None`` left unset
        ("BERTConfig", "pad_token_id"),
        ("MaxViTConfig", "stem_width"),
        # a nested tuple
        ("CrossViTConfig", "depths"),
    } <= names
    domains = {c.__module__.split(".")[2] for c, _, _ in _SITES}
    assert {"vision", "text", "generative", "multimodal"} <= domains
    assert len(_CONFIGS) >= 78
    assert len(_SITES) >= 600


def test_every_allow_list_entry_names_a_field_that_exists() -> None:
    """A renamed or removed field must leave the allow-lists, not linger in them."""
    assert [key for key in (*_ZERO_OK, *_NEGATIVE_OK) if key not in _SITE_FIELDS] == []


# ---------------------------------------------------------------------------
# -1 and 0 in every integer field
# ---------------------------------------------------------------------------


def _outcome(config_class: type[ModelConfig], field: str, value: object) -> str:
    """``accepted``, ``refused`` (a ValueError), or the other exception's name."""
    try:
        config_class(**{field: value})
    except ValueError:
        return "refused"
    except Exception as exc:  # the point: an exception that is not the ValueError contract
        return type(exc).__name__
    return "accepted"


def _sweep(
    config_class: type[ModelConfig], bad: int, legit: dict[tuple[str, str], str]
) -> list[str]:
    """What is wrong with ``bad`` in each integer field of ``config_class``."""
    default = config_class()
    wrong: list[str] = []
    for cls, field, path in _SITES:
        if cls is not config_class:
            continue
        value = _with_leaf(getattr(default, field), path, bad)
        outcome = _outcome(config_class, field, value)
        allowed = (config_class.__name__, field) in legit
        label = _label(field, path)
        if allowed and outcome != "accepted":
            wrong.append(f"{label}={bad} is allow-listed but was {outcome}")
        elif not allowed and outcome != "refused":
            wrong.append(f"{label}={bad} was {outcome}, not refused with a ValueError")
    return wrong


_CONFIG_IDS = [c.__name__ for c in _CONFIGS]


@pytest.mark.parametrize("config_class", _CONFIGS, ids=_CONFIG_IDS)
def test_every_integer_field_refuses_a_negative_value(config_class: type[ModelConfig]) -> None:
    """``-1`` is no size: ``768 % -1`` is ``0``, ``range(-1)`` is empty, ``Linear(8, -1)`` is an
    engine ``InvalidArgument`` at build time.  Refused at construction, by field name."""
    assert _sweep(config_class, -1, _NEGATIVE_OK) == []


@pytest.mark.parametrize("config_class", _CONFIGS, ids=_CONFIG_IDS)
def test_every_integer_field_refuses_zero_unless_zero_means_none(
    config_class: type[ModelConfig],
) -> None:
    """``0`` builds a zero-width layer or a raw ``ZeroDivisionError``; it is accepted only
    where the model reads it as "none" (see ``_ZERO_OK``)."""
    assert _sweep(config_class, 0, _ZERO_OK) == []


def test_a_zero_head_count_is_a_value_error_not_a_zero_division_error() -> None:
    """``BERTConfig(num_attention_heads=0)`` was a raw ``ZeroDivisionError``; ``-1`` was accepted."""
    with pytest.raises(
        ValueError, match=r"BERTConfig: num_attention_heads must be positive, got 0"
    ):
        BERTConfig(num_attention_heads=0)
    with pytest.raises(
        ValueError, match=r"BERTConfig: num_attention_heads must be positive, got -1"
    ):
        BERTConfig(num_attention_heads=-1)
    with pytest.raises(ValueError, match=r"hidden_size \(770\) must be divisible by"):
        BERTConfig(hidden_size=770)


@pytest.mark.parametrize("by", [0, -1, -4])
def test_check_divisible_refuses_a_divisor_that_is_not_a_size(by: int) -> None:
    """``64 % 0`` is a ZeroDivisionError and ``64 % -1`` is ``0``: the helper checks the divisor."""
    with pytest.raises(ValueError, match=rf"Cfg: num_heads must be positive, got {by}"):
        check_divisible("Cfg", "dim", 64, "num_heads", by)


@pytest.mark.parametrize("value", [0, -8])
def test_check_divisible_refuses_a_width_that_is_not_a_size(value: int) -> None:
    with pytest.raises(ValueError, match=rf"Cfg: dim must be positive, got {value}"):
        check_divisible("Cfg", "dim", value, "num_heads", 4)


def test_mask2former_refuses_a_swin_width_that_does_not_split_across_its_heads() -> None:
    """It built, then failed in forward with ``ShapeMismatch (reshape)``; ``SwinConfig`` refuses it."""
    with pytest.raises(ValueError, match=r"swin stage width\[0\] \(100\) must be divisible by"):
        Mask2FormerConfig(swin_embed_dim=100, swin_num_heads=(3, 6, 12, 24))
    Mask2FormerConfig(swin_embed_dim=96, swin_num_heads=(3, 6, 12, 24))


def test_the_fpn_rcnn_validator_has_no_unused_level_parameter() -> None:
    """``fpn_levels=`` was never passed by a caller; the level count is the module's constant."""
    import inspect

    assert list(inspect.signature(_rcnn.validate_fpn_rcnn_config).parameters) == ["cfg"]
    assert _rcnn.__all__ == ["validate_fpn_rcnn_config"]


@pytest.mark.parametrize("config_class", [FlowMatchingConfig, NeuralODEConfig, RectifiedFlowConfig])
@pytest.mark.parametrize(
    "overrides", [{"rtol": 0.0}, {"atol": -1e-5}, {"exact_trace_max_dim": 0}], ids=str
)
def test_the_continuous_flow_families_share_one_solver_check(
    config_class: type[ModelConfig], overrides: dict[str, float]
) -> None:
    """Neural ODE, Flow Matching and Rectified Flow refuse the same solver values."""
    with pytest.raises(ValueError):
        config_class(**overrides)


@pytest.mark.parametrize(
    ("config_class", "own_size"),
    [(DETRConfig, "num_bbox_layers"), (MaskFormerConfig, "fpn_out_channels")],
)
def test_the_detection_transformer_check_covers_the_shared_and_the_family_fields(
    config_class: type[ModelConfig], own_size: str
) -> None:
    """DETR and MaskFormer share one validator; the family's own size rides along."""
    assert _detection_transformer.__all__ == ["validate_detection_transformer_config"]
    for field in ("num_queries", "d_model", "n_head", own_size):
        with pytest.raises(ValueError, match=field):
            config_class(**{field: 0})
    with pytest.raises(ValueError, match="d_model"):
        config_class(d_model=30, n_head=8)
    with pytest.raises(ValueError, match="dropout"):
        config_class(dropout=1.0)


# ---------------------------------------------------------------------------
# Dropout-like rates: one rule, [0, 1)
# ---------------------------------------------------------------------------

_DROP_NAME = re.compile(r"drop")

#: A label-drop *probability* (classifier-free guidance), where 1 is a legitimate
#: setting ("always unconditional"), so its range is ``[0, 1]``.
_PROBABILITY_FIELDS = {"class_dropout"}


def _rate_sites() -> list[tuple[type[ModelConfig], str]]:
    """Every config field named like a rate of discarding activations, from its float type."""
    sites: list[tuple[type[ModelConfig], str]] = []
    for config_class in _CONFIGS:
        hints = typing.get_type_hints(config_class)
        for field in dataclasses.fields(config_class):
            if not _DROP_NAME.search(field.name):
                continue
            hint = hints[field.name]
            members = typing.get_args(hint) if isinstance(hint, types.UnionType) else (hint,)
            if float in members:
                sites.append((config_class, field.name))
    return sites


_RATES = _rate_sites()


def test_the_rate_sweep_sees_the_whole_zoo() -> None:
    """A guard on the guard: named rates from every domain, none missed."""
    names = {(c.__name__, field) for c, field in _RATES}
    assert {
        ("ViTConfig", "dropout"),
        ("SwinConfig", "drop_path_rate"),
        ("DETRConfig", "dropout"),
        ("MaskFormerConfig", "dropout"),
        ("Mask2FormerConfig", "dropout"),
        ("FastRCNNConfig", "dropout"),
        ("RCNNConfig", "dropout"),
        ("ScoreSDEConfig", "dropout"),
        ("DDPMConfig", "dropout"),
        ("BERTConfig", "classifier_dropout"),
        ("GPT2Config", "hidden_dropout"),
        ("DiTConfig", "class_dropout"),
    } <= names
    assert len(_RATES) >= 70


@pytest.mark.parametrize("config_class", _CONFIGS, ids=_CONFIG_IDS)
def test_every_dropout_rate_is_refused_outside_zero_to_one(config_class: type[ModelConfig]) -> None:
    """``dropout=-1.0`` built a model for DETR, MaskFormer, Mask2Former, Fast R-CNN and R-CNN
    (and ``2.0`` for most vision configs) while DDPM and ScoreSDE refused it.  One rule, set
    through :func:`check_dropout`: a rate is in ``[0, 1)``."""
    wrong: list[str] = []
    for cls, field in _RATES:
        if cls is not config_class:
            continue
        probability = field in _PROBABILITY_FIELDS
        for bad in (-1.0, 2.0, math.nan) + (() if probability else (1.0,)):
            if _outcome(config_class, field, bad) != "refused":
                wrong.append(f"{field}={bad} was not refused with a ValueError")
        for good in (0.0, 0.5) + ((1.0,) if probability else ()):
            if _outcome(config_class, field, good) != "accepted":
                wrong.append(f"{field}={good} was not accepted")
    assert wrong == []


def test_check_dropout_names_the_field_and_skips_an_unset_optional() -> None:
    check_dropout("Cfg", dropout=0.0, classifier_dropout=None)
    with pytest.raises(ValueError, match=r"Cfg: drop_path_rate must be in \[0, 1\), got 1.0"):
        check_dropout("Cfg", dropout=0.1, drop_path_rate=1.0)
    with pytest.raises(ValueError, match=r"Cfg: dropout\[1\] must be in \[0, 1\), got -0.1"):
        check_dropout("Cfg", dropout=(0.0, -0.1))


# ---------------------------------------------------------------------------
# The shared range helpers themselves
# ---------------------------------------------------------------------------

_NOT_NUMBERS = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0])
def test_check_positive_refuses_what_is_not_a_finite_positive_number(bad: float) -> None:
    """``inf`` passed ``> 0``; an epsilon, ratio or scale of infinity is no value a builder can use."""
    with pytest.raises(ValueError, match=r"Cfg: eps must be (positive|finite)"):
        check_positive("Cfg", eps=bad)
    check_positive("Cfg", eps=1e-12)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -1e-9])
def test_check_non_negative_refuses_nan_inf_and_negatives(bad: float) -> None:
    with pytest.raises(ValueError, match=r"Cfg: weight must be (non-negative|finite)"):
        check_non_negative("Cfg", weight=bad)
    check_non_negative("Cfg", weight=0.0)


@pytest.mark.parametrize("bad", [*_NOT_NUMBERS, -0.1, 1.1])
def test_check_probability_is_the_closed_unit_interval(bad: float) -> None:
    with pytest.raises(ValueError, match=r"Cfg: ema\[1\] must be in \[0, 1\]"):
        check_probability("Cfg", ema=(0.5, bad))
    check_probability("Cfg", ema=(0.0, 1.0), unset=None)


@pytest.mark.parametrize("bad", [*_NOT_NUMBERS, 0.0, 1.0, -0.1, 1.1])
def test_check_open_probability_excludes_both_end_points(bad: float) -> None:
    with pytest.raises(ValueError, match=r"Cfg: prior must be in \(0, 1\)"):
        check_open_probability("Cfg", prior=bad)
    check_open_probability("Cfg", prior=0.01)


@pytest.mark.parametrize("bad", _NOT_NUMBERS)
def test_check_finite_refuses_only_non_numbers(bad: float) -> None:
    with pytest.raises(ValueError, match=r"Cfg: offset must be finite"):
        check_finite("Cfg", offset=bad)
    check_finite("Cfg", offset=-1e9)
    check_finite("Cfg", offset=0.0, unset=None)


def test_check_token_ids_holds_ids_to_the_vocabulary() -> None:
    check_token_ids("Cfg", 100, pad_token_id=0, eos_token_id=99, bos_token_id=None)
    for bad in (100, 101, -1):
        with pytest.raises(
            ValueError, match=rf"Cfg: eos_token_id must be a token id in \[0, 100\), got {bad}"
        ):
            check_token_ids("Cfg", 100, eos_token_id=bad)


def test_check_token_ids_names_every_id_it_refuses() -> None:
    """One message and one ``fields`` tuple cover every stranded id, so one fix can move them all
    (``resize_token_embeddings`` builds its hint from ``fields``)."""
    with pytest.raises(TokenIdRangeError) as raised:
        check_token_ids("Cfg", 10, pad_token_id=0, bos_token_id=10, eos_token_id=12, extra=None)
    assert isinstance(raised.value, ValueError)
    assert raised.value.fields == ("bos_token_id", "eos_token_id")
    assert str(raised.value) == (
        "Cfg: bos_token_id must be a token id in [0, 10), got 10; "
        "eos_token_id must be a token id in [0, 10), got 12"
    )


def test_check_token_ids_lets_a_padding_row_count_from_the_end() -> None:
    """``Embedding(padding_idx=-1)`` is the last row, so a negative pad id is legal where the
    family hands it to the embedding, and only down to ``-vocab_size``."""
    check_token_ids("Cfg", 100, from_end=("pad_token_id",), pad_token_id=-100)
    for bad in (-101, 100):
        with pytest.raises(
            ValueError, match=rf"pad_token_id must be a token id in \[-100, 100\), got {bad}"
        ):
            check_token_ids("Cfg", 100, from_end=("pad_token_id",), pad_token_id=bad)


# ---------------------------------------------------------------------------
# Token ids are rows of the vocabulary
# ---------------------------------------------------------------------------

_TEXT_CONFIGS = [c for c in _CONFIGS if hasattr(c, "token_id_fields")]


def test_the_token_id_sweep_sees_the_text_zoo() -> None:
    """A guard on the guard: every text config, with the id fields each one holds."""
    assert {c.__name__ for c in _TEXT_CONFIGS} >= {
        "LanguageModelConfig",
        "BERTConfig",
        "GPTConfig",
        "GPT2Config",
        "RoFormerConfig",
        "T5Config",
        "TransformerConfig",
    }
    assert {name for c in _TEXT_CONFIGS for name in c.token_id_fields} == _TOKEN_IDS
    assert "decoder_start_token_id" in T5Config.token_id_fields


def test_no_config_skips_the_range_check_on_a_token_id() -> None:
    """``unchecked_token_ids`` is the mechanism for a skip, and nothing uses it: GPT-2's published
    50256 sat there until the call sites that shrink the vocabulary named their own ids."""
    held = {
        (c.__name__, name): reason
        for c in _TEXT_CONFIGS
        for name, reason in c.unchecked_token_ids.items()
    }
    assert held == {}
    assert {(c.__name__, n) for c in _TEXT_CONFIGS for n in c.signed_token_ids} == _PAD_FROM_END


def test_gpt2_with_a_smaller_vocabulary_names_ids_inside_it() -> None:
    """The published 50256 is the last row of the full table, not of a shrunk one."""
    refused = r"GPT2Config: \w+_token_id must be a token id in \[0, 32\), got 50256"
    for ids in ({}, {"bos_token_id": None}, {"eos_token_id": None}):
        with pytest.raises(ValueError, match=refused):
            GPT2Config(vocab_size=32, **ids)
    for ids in ({"bos_token_id": None, "eos_token_id": None}, {"bos_token_id": 31}):
        assert GPT2Config(vocab_size=32, **{"eos_token_id": 31, **ids}).vocab_size == 32
    assert GPT2Config().eos_token_id == 50_256  # the full table keeps its published row


@pytest.mark.parametrize("config_class", _TEXT_CONFIGS, ids=lambda c: c.__name__)
def test_every_token_id_is_a_row_of_the_vocabulary(config_class: type[ModelConfig]) -> None:
    """An id at or past ``vocab_size`` is refused where it is written, not at the embedding lookup
    (on Metal an out-of-range row reads ``nan``); the last row is accepted."""
    vocab = config_class().vocab_size  # type: ignore[attr-defined]
    wrong: list[str] = []
    for name in config_class.token_id_fields:  # type: ignore[attr-defined]
        key = (config_class.__name__, name)
        from_end = key in _PAD_FROM_END
        for bad in (vocab, vocab + 1, 10 * vocab, -vocab - 1 if from_end else -1):
            if _outcome(config_class, name, bad) == "accepted":
                wrong.append(f"{name}={bad} should be refused")
        for good in (0, vocab - 1, -vocab if from_end else 0):
            if _outcome(config_class, name, good) != "accepted":
                wrong.append(f"{name}={good} should be accepted")
    assert wrong == []


def test_the_transformer_ids_index_the_decoder_vocabulary() -> None:
    """The decoder emits, pads and stops on them, so a smaller target vocabulary bounds them."""
    TransformerConfig(decoder_vocab_size=50, share_embeddings=False, eos_token_id=49)
    with pytest.raises(ValueError, match=r"eos_token_id must be a token id in \[0, 50\), got 50"):
        TransformerConfig(decoder_vocab_size=50, share_embeddings=False, eos_token_id=50)
    with pytest.raises(ValueError, match="decoder_vocab_size must be positive"):
        TransformerConfig(decoder_vocab_size=-1)


def test_t5_shares_one_rule_for_all_four_ids() -> None:
    with pytest.raises(
        ValueError, match=r"decoder_start_token_id must be a token id in \[0, 32128\)"
    ):
        T5Config(decoder_start_token_id=32128)


# ---------------------------------------------------------------------------
# Float fields: classified by what the number *means*, then every class is probed
# ---------------------------------------------------------------------------

PROB, OPEN_PROB, POS, NONNEG, FINITE = (
    "probability",
    "open_probability",
    "positive",
    "non_negative",
    "finite",
)

#: Per class, the values that are outside it.  A config may refuse more (a paper that needs
#: ``0 < discount <= 1`` says so itself); this is the floor every float field has to clear.
_BAD: dict[str, tuple[float, ...]] = {
    PROB: (math.nan, math.inf, -math.inf, -0.1, 1.1),
    OPEN_PROB: (math.nan, math.inf, -math.inf, -0.1, 0.0, 1.0, 1.1),
    POS: (math.nan, math.inf, -math.inf, -1.0, 0.0),
    NONNEG: (math.nan, math.inf, -math.inf, -1.0),
    FINITE: (math.nan, math.inf, -math.inf),
}

_Domain = tuple[str, str]

#: By *meaning*, with the reason; a name that two families read differently has an entry in
#: ``_FLOAT_OVERRIDES`` below.  The list is checked for completeness: a float field added to any
#: config that is not classified here fails ``test_every_float_field_is_classified``.
_FLOAT_DOMAINS: dict[str, _Domain] = {
    # --- a share, a threshold or a probability: [0, 1] ---------------------------------------
    **dict.fromkeys(
        (
            "bbox_reg_iou_thresh",
            "bg_iou_thresh_lo",
            "fg_iou_thresh",
            "iou_bg_thresh",
            "iou_fg_thresh",
            "roi_bg_iou_thresh",
            "roi_fg_iou_thresh",
            "rpn_bg_iou_thresh",
            "rpn_fg_iou_thresh",
        ),
        (PROB, "an IoU threshold"),
    ),
    **dict.fromkeys(("nms_thresh", "rpn_nms_thresh"), (PROB, "an IoU threshold for suppression")),
    **dict.fromkeys(
        ("score_thresh", "rpn_score_thresh", "mask_thresh"),
        (PROB, "a cut-off on a sigmoid / softmax output"),
    ),
    **dict.fromkeys(
        ("positive_fraction", "roi_positive_fraction", "rpn_positive_fraction"),
        (PROB, "the positive share of a sampled batch"),
    ),
    "importance_sample_ratio": (PROB, "the share of points drawn by importance"),
    "focal_alpha": (PROB, "the focal-loss class-balance weight"),
    **dict.fromkeys(("mask_ratio_min", "mask_ratio_max"), (PROB, "the masked share of tokens")),
    "label_smoothing": (PROB, "the share of target mass moved to the other classes"),
    "unimix": (PROB, "the share of a uniform distribution mixed into the categorical"),
    **dict.fromkeys(
        ("critic_ema", "return_ema_decay", "target_ema_decay", "eval_ema_decay", "bn_momentum"),
        (PROB, "an EMA rate"),
    ),
    **dict.fromkeys(("discount", "lambda_", "gamma"), (PROB, "a discount / lambda-return factor")),
    "kl_balance": (PROB, "the share of the KL on the prior side"),
    "slow_target_fraction": (PROB, "the share of the slow target mixed in"),
    "actor_grad_mix": (PROB, "the share of the dynamics gradient"),
    **dict.fromkeys(
        ("ratio_t_equals_s", "ratio_r_not_t", "no_cfg_frac"), (PROB, "a sampling fraction")
    ),
    "code_reset_threshold": (PROB, "a fraction of a code's fair share of the batch"),
    "data_constraint": (PROB, "the width of the logit squash, as a share of [0, 1]"),
    **dict.fromkeys(
        ("ema", "context_scale", "target_scale", "short_range_scale", "long_range_scale"),
        (PROB, "an (low, high) pair of fractions"),
    ),
    "guidance_interval": (PROB, "the span of t in [0, 1] guidance is applied over"),
    **dict.fromkeys(("beta_start", "beta_end"), (PROB, "a per-step noise rate of a schedule")),
    # --- a probability that goes through a logit: (0, 1) -------------------------------------
    "focal_prior_prob": (OPEN_PROB, "the class-head prior; the bias is -log((1 - p) / p)"),
    # --- a scale, a ratio, a tolerance, a temperature: > 0 -----------------------------------
    **dict.fromkeys(
        ("layer_norm_eps", "bn_eps", "langevin_eps", "adaptive_weight_eps", "atol", "rtol"),
        (POS, "an epsilon or a tolerance"),
    ),
    **dict.fromkeys(
        ("initializer_range", "init_std", "init_range", "initializer_factor"),
        (POS, "the spread of the weight initialiser"),
    ),
    **dict.fromkeys(
        (
            "mlp_ratio",
            "mlp_ratios",
            "predictor_mlp_ratio",
            "swin_mlp_ratio",
            "attn_ratio",
            "block_ratio",
            "bottle_ratio",
            "expand_ratio",
            "branch_ratio",
            "rd_ratio",
            "oversample_ratio",
        ),
        (POS, "a width ratio: the layer it sizes would be empty"),
    ),
    **dict.fromkeys(
        ("width_mult", "depth_mult", "backbone_width_coeff", "backbone_depth_coeff"),
        (POS, "a scale factor on widths / depths"),
    ),
    **dict.fromkeys(
        (
            "anchors",
            "anchor_ratios",
            "anchor_scales",
            "rpn_anchor_ratios",
            "bbox_reg_weights",
            "spatial_scale",
            "img_scale",
            "aspect_ratio",
            "target_aspect",
        ),
        (POS, "a box size, aspect ratio or scale"),
    ),
    **dict.fromkeys(("temperature", "temperatures"), (POS, "a softmax temperature")),
    **dict.fromkeys(
        ("logit_scale_init", "logit_scale_max"),
        (POS, "CLIP's tau, stored as log(1/tau), and its cap"),
    ),
    **dict.fromkeys(
        ("rope_base", "rotary_base"), (POS, "the frequency base of a rotary embedding")
    ),
    "fourier_scale": (POS, "the std of the Fourier time features"),
    **dict.fromkeys(
        ("sigma_data", "sigma_max", "sigma_min", "snr", "beta_min", "beta_max"),
        (POS, "a noise scale or a rate of a score-based SDE"),
    ),
    **dict.fromkeys(
        ("actor_init_std", "actor_min_std", "actor_max_std", "min_std", "actor_mean_scale"),
        (POS, "the std / scale of a policy distribution"),
    ),
    **dict.fromkeys(
        ("lognorm_std", "p_std", "s_std", "t_std", "gap_std", "latent_std"),
        (POS, "the std of a sampled distribution"),
    ),
    "bin_range": (POS, "the half-width of the two-hot support"),
    "ema_schedule_scale": (POS, "the horizon of the target-encoder momentum ramp"),
    "smooth_l1_beta": (POS, "the quadratic/linear crossover of the Smooth-L1 loss"),
    "guidance_range": (POS, "(w_min, w_max): beta = 1 / w is drawn from it"),
    # --- a weight, a floor, a power, a gain where 0 switches the term off: >= 0 -----------------
    **dict.fromkeys(
        (
            "box_loss_weight",
            "class_weight",
            "dice_weight",
            "mask_weight",
            "no_object_weight",
            "entropy_weight",
            "kl_weight",
            "overshoot_reward_weight",
            "overshoot_weight",
            "reward_loss_scale",
            "pcont_scale",
            "lambda_coord",
            "lambda_noobj",
            "dyn_scale",
            "rep_scale",
            "pred_scale",
            "replay_value_scale",
            "critic_slowreg",
            "vlb_weight",
            "actor_entropy",
            "commitment_cost",
        ),
        (NONNEG, "a loss weight; 0 drops the term"),
    ),
    **dict.fromkeys(
        (
            "free_nats",
            "rpn_min_size",
            "focal_gamma",
            "adaptive_weight_power",
            "sigma_offset_noise",
            "layer_scale_init",
            "init_scale",
            "backbone_bn_eps",
            "actor_outscale",
            "scale_a",
            "scale_b",
            "scale_c",
            "se_ratio",
            "cfg_min",
            "cfg_max",
            "guidance_scale",
            "return_low",
            "return_high",
        ),
        (NONNEG, "a floor, gain, power or percentile; 0 is the off position"),
    ),
    # --- a location: any real ------------------------------------------------------------------
    **dict.fromkeys(
        ("gap_mean", "p_mean", "lognorm_mean", "s_mean", "t_mean", "latent_mean"),
        (FINITE, "the mean of a (log-)normal draw or a latent statistic"),
    ),
    # t is drawn from [time_eps, 1]; 0 is the exact endpoint and the config has always taken it.
    "time_eps": (NONNEG, "the smallest t drawn; the config accepts [0, 1)"),
    # A negative exponent makes alpha^-k rise with alpha, which is still a density on the
    # bounded [cfg_min, cfg_max]; k = 0 is the uniform draw.  Only non-finite is meaningless.
    "neg_cfg_pw": (FINITE, "the exponent of a power-law draw on a bounded interval"),
}

#: Where the same name means something else in one family.
_FLOAT_OVERRIDES: dict[tuple[str, str], _Domain] = {
    ("FlowMatchingConfig", "sigma_min"): (NONNEG, "exactly 0 is the plain linear path"),
    # kappa mixes the model's own conditional field into the target; the config has always let
    # any value below 1 through and no lower bound is cited, so none is invented here.
    ("MeanFlowConfig", "guidance_mix"): (FINITE, "an unbounded-below mixing weight, capped at 1"),
    ("JiTConfig", "noise_scale"): (POS, "the deviation of the noise the flow starts from"),
}

#: A tuple field that defaults to ``None``: the exemplar to put the bad entry into.
_FLOAT_EXEMPLARS: dict[tuple[str, str], tuple[float, ...]] = {
    ("TVMConfig", "guidance_range"): (1.0, 2.0)
}


def _float_leaves(value: object, path: _Path = ()) -> list[_Path]:
    """Index path of every ``float`` inside a nested tuple (``bool`` and ``int`` are not)."""
    if isinstance(value, float):
        return [path]
    if isinstance(value, tuple):
        return [leaf for i, item in enumerate(value) for leaf in _float_leaves(item, (*path, i))]
    return []


def _float_sites() -> list[_Site]:
    """Every ``(config, field, path)`` that holds a ``float`` outside the dropout family."""
    rates = set(_RATES)
    sites: list[_Site] = []
    for config_class in _CONFIGS:
        default = config_class()
        for field in dataclasses.fields(config_class):
            if not field.init or (config_class, field.name) in rates:
                continue
            value = getattr(default, field.name)
            value = _FLOAT_EXEMPLARS.get((config_class.__name__, field.name), value)
            sites += [(config_class, field.name, path) for path in _float_leaves(value)]
    return sites


_FLOAT_SITES = _float_sites()


def _domain_of(config_class: type[ModelConfig], field: str) -> _Domain | None:
    return _FLOAT_OVERRIDES.get((config_class.__name__, field)) or _FLOAT_DOMAINS.get(field)


def test_every_float_field_is_classified() -> None:
    """A new float field has to say what its number means; none is left to chance."""
    loose = sorted({f"{c.__name__}.{f}" for c, f, _ in _FLOAT_SITES if _domain_of(c, f) is None})
    assert loose == []
    used = {f for _, f, _ in _FLOAT_SITES}
    assert [name for name in _FLOAT_DOMAINS if name not in used] == []
    assert [key for key in _FLOAT_OVERRIDES if key[1] not in used] == []
    assert {domain for domain, _ in _FLOAT_DOMAINS.values()} == set(_BAD)


def test_the_float_sweep_sees_the_whole_zoo() -> None:
    """A guard on the guard: float sites from every domain, every class, none missed."""
    fields = {(c.__name__, f) for c, f, _ in _FLOAT_SITES}
    assert {
        ("BERTConfig", "layer_norm_eps"),
        ("BERTConfig", "initializer_range"),
        ("ViTConfig", "mlp_ratio"),
        ("EfficientDetConfig", "focal_prior_prob"),
        ("FasterRCNNConfig", "rpn_nms_thresh"),
        ("DETRConfig", "score_thresh"),
        ("CLIPConfig", "logit_scale_init"),
        ("DreamerV3Config", "discount"),
        ("DIAMONDConfig", "p_mean"),
        ("VJEPAConfig", "ema"),
        ("CSPNetConfig", "expand_ratio"),
    } <= fields
    assert {c.__module__.split(".")[2] for c, _, _ in _FLOAT_SITES} == {
        "vision",
        "text",
        "generative",
        "multimodal",
    }
    assert len({c for c, _, _ in _FLOAT_SITES}) >= 60
    assert len(_FLOAT_SITES) >= 300


@pytest.mark.parametrize("config_class", _CONFIGS, ids=_CONFIG_IDS)
def test_every_float_field_refuses_what_is_outside_its_class(
    config_class: type[ModelConfig],
) -> None:
    """``eps=-1`` and ``iou_thresh=1.5`` built a model that misbehaves later; ``nan`` and ``inf``
    passed every ``<= 0`` comparison.  Each field is probed with the values outside its class."""
    default = config_class()
    wrong: list[str] = []
    for cls, field, path in _FLOAT_SITES:
        if cls is not config_class:
            continue
        domain, _ = _domain_of(cls, field) or ("", "")
        base = _FLOAT_EXEMPLARS.get((cls.__name__, field), getattr(default, field))
        for bad in _BAD[domain]:
            if _outcome(cls, field, _with_leaf(base, path, bad)) != "refused":
                wrong.append(f"{_label(field, path)}={bad} ({domain}) was not refused")
    assert wrong == []
