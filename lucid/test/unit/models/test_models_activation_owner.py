"""The one owner of the generative activations: functional form, layer form, timestep MLP (LCD-1166).

``generative_activation`` applies a name inside a ``forward``; ``GENERATIVE_ACTIVATION_LAYERS`` is
the same set of names as layers, for a network that keeps its activation as a module (Genie's
feed-forward, the timestep MLP).  Two lists of one set of names drift, so the tests pin that they
cannot: the same names, the same function, the same refusal.
"""

import dataclasses
from typing import Literal, get_args

import pytest

import lucid
import lucid.nn as nn
from lucid.models._utils._common import declared_choices
from lucid.models._utils._generative import (
    GENERATIVE_ACTIVATION_LAYERS,
    generative_activation,
    generative_activation_layer,
    timestep_mlp,
)
from lucid.models.generative._common._config import (
    EpsilonPrediction,
    GenerativeActivation,
    PredictionType,
    SiLUActivation,
)
from lucid.models.generative.ddpm import DDPMConfig
from lucid.models.generative.dit import DiTConfig

_NAMES = get_args(GenerativeActivation)
_POINTS = lucid.tensor([-3.0, -1.0, -0.25, 0.0, 0.5, 2.0])


def test_the_layer_table_names_exactly_the_annotation() -> None:
    assert set(GENERATIVE_ACTIVATION_LAYERS) == set(_NAMES)


@pytest.mark.parametrize("name", _NAMES)
def test_a_layer_applies_the_function_the_name_names(name: str) -> None:
    assert generative_activation_layer(name)(_POINTS).tolist() == (
        generative_activation(name, _POINTS).tolist()
    )


@pytest.mark.parametrize("name", _NAMES)
def test_every_layer_is_new_and_has_no_parameters(name: str) -> None:
    first, second = generative_activation_layer(name), generative_activation_layer(name)
    assert first is not second
    assert not list(first.parameters()) and not list(first.buffers())


def test_swish_is_the_same_function_as_silu() -> None:
    assert generative_activation("swish", _POINTS).tolist() == (
        generative_activation("silu", _POINTS).tolist()
    )
    assert type(generative_activation_layer("swish")) is type(generative_activation_layer("silu"))


def test_both_forms_refuse_the_same_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unsupported generative activation 'tanh'"):
        generative_activation_layer("tanh")
    with pytest.raises(ValueError, match="Unsupported generative activation 'tanh'"):
        generative_activation("tanh", _POINTS)


def test_the_silu_only_alias_lists_names_the_owner_builds_as_one_function() -> None:
    names = get_args(SiLUActivation)
    assert set(names) <= set(_NAMES)
    expected = generative_activation("silu", _POINTS).tolist()
    assert all(generative_activation(name, _POINTS).tolist() == expected for name in names)


# -- the timestep MLP -------------------------------------------------------------------------


def _reference() -> nn.TimestepEmbedding:
    return nn.TimestepEmbedding(in_dim=8, out_dim=32, flip_sin_to_cos=False)


def test_the_default_timestep_mlp_is_exactly_the_stock_embedding() -> None:
    """Why DDPM / Flow Matching keep every checkpoint key: SiLU builds what they built before."""
    lucid.manual_seed(0)
    mine = timestep_mlp(8, 32, "silu")
    lucid.manual_seed(0)
    stock = _reference()
    assert type(mine) is nn.TimestepEmbedding
    assert type(mine.act) is nn.SiLU
    assert [(k, tuple(v.shape)) for k, v in mine.state_dict().items()] == [
        (k, tuple(v.shape)) for k, v in stock.state_dict().items()
    ]
    t = lucid.tensor([3, 40])
    assert mine(t).tolist() == stock(t).tolist()


@pytest.mark.parametrize("name", [n for n in _NAMES if n != "silu"])
def test_the_timestep_mlp_applies_the_named_activation(name: str) -> None:
    lucid.manual_seed(0)
    mlp = timestep_mlp(8, 32, name)
    t = lucid.tensor([3, 40])
    hidden = mlp.linear_1(mlp._sinusoidal(t))
    expected = mlp.linear_2(generative_activation(name, hidden))
    assert mlp(t).tolist() == expected.tolist()


def test_a_non_default_activation_changes_the_timestep_embedding() -> None:
    lucid.manual_seed(0)
    silu = timestep_mlp(8, 32, "silu")
    lucid.manual_seed(0)
    relu = timestep_mlp(8, 32, "relu")
    t = lucid.tensor([3, 40])
    assert silu(t).tolist() != relu(t).tolist()


def test_the_timestep_mlp_refuses_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unsupported generative activation"):
        timestep_mlp(8, 32, "tanh")


# ---------------------------------------------------------------------------
# The base config reads the accepted set from the annotation of the concrete class
# ---------------------------------------------------------------------------


def test_declared_choices_reads_the_literal_of_the_class_it_is_given() -> None:
    @dataclasses.dataclass
    class Wide:
        mode: Literal["a", "b", "c"] = "a"

    @dataclasses.dataclass
    class Narrow(Wide):
        mode: Literal["a", "b"] = "a"

    assert declared_choices(Wide, "mode") == ("a", "b", "c")
    assert declared_choices(Narrow, "mode") == ("a", "b")


def test_declared_choices_refuses_a_field_that_lists_nothing() -> None:
    @dataclasses.dataclass
    class Free:
        mode: str = "a"

    with pytest.raises(TypeError, match="Literal"):
        declared_choices(Free, "mode")


def test_a_family_that_narrows_a_field_is_held_to_its_annotation_by_the_base_check() -> None:
    assert declared_choices(DDPMConfig, "act_fn") == get_args(GenerativeActivation)
    assert declared_choices(DDPMConfig, "prediction_type") == get_args(PredictionType)
    assert declared_choices(DiTConfig, "act_fn") == get_args(SiLUActivation)
    assert declared_choices(DiTConfig, "prediction_type") == get_args(EpsilonPrediction)
    with pytest.raises(ValueError, match=r"DiTConfig: act_fn must be one of \('silu', 'swish'\)"):
        DiTConfig(act_fn="relu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"DiTConfig: prediction_type must be one of"):
        DiTConfig(prediction_type="v_prediction")  # type: ignore[arg-type]
    DDPMConfig(act_fn="relu", prediction_type="v_prediction")
