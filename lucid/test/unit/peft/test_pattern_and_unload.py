"""Unused ``rank_pattern`` / ``alpha_pattern`` keys warn, and whose trained head a merge keeps."""

import warnings
from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, get_peft_model
from lucid.test.unit.peft._parity import adapter_library


def _net() -> nn.Module:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))


@pytest.mark.parametrize("field", ["rank_pattern", "alpha_pattern"])
def test_a_pattern_key_that_reaches_nothing_warns(field: str) -> None:
    config = LoraConfig(r=2, target_modules=["0"], **{field: {"0": 1, "9": 1}})  # type: ignore[arg-type]
    with pytest.warns(RuntimeWarning, match=rf"{field} keys did not match.*\['9'\]"):
        get_peft_model(_net(), config)


def test_a_pattern_key_for_an_adapted_parameter_is_used() -> None:
    config = LoraConfig(r=2, target_parameters=["0.weight"], rank_pattern={"0.weight": 1})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        get_peft_model(_net(), config)


def _two_heads() -> PeftModel:
    """Adapters ``a`` (active) and ``b``, each with its own copy of the last layer."""
    peft = get_peft_model(
        _net(), LoraConfig(r=2, target_modules=["0"], modules_to_save=["2"]), adapter_name="a"
    )
    peft.add_adapter("b", LoraConfig(r=2, target_modules=["0"], modules_to_save=["2"]))
    wrapper = peft.base_model.model[2]
    with lucid.no_grad():
        for value, name in ((1.0, "a"), (2.0, "b")):
            wrapper.modules_to_save[name].weight.fill_(value)
    return peft


@pytest.mark.parametrize(("names", "value"), [(None, 1.0), (["a"], 1.0), (["b"], 2.0)])
def test_a_merge_keeps_the_copy_of_the_adapter_named(names: list[str] | None, value: float) -> None:
    merged = _two_heads().merge_and_unload(adapter_names=names)
    assert bool((merged[2].weight == value).all().item())


def test_a_merge_of_two_adapters_that_train_one_module_changes_nothing() -> None:
    peft = _two_heads()
    before = peft.base_model.model[0].base_layer.weight.detach().clone()
    with pytest.raises(ValueError, match="Only one adapter can be set"):
        peft.merge_and_unload(adapter_names=["a", "b"])
    assert lucid.equal(peft.base_model.model[0].base_layer.weight, before)


def test_an_unload_puts_the_original_back() -> None:
    original = _net()[2].weight.detach().clone()
    assert lucid.equal(_two_heads().unload()[2].weight, original)


def _theirs(ref: ModuleType, **fields: object) -> Any:
    net = ref.nn.Sequential(ref.nn.Linear(4, 4), ref.nn.ReLU(), ref.nn.Linear(4, 4))
    library = adapter_library()
    return library.get_peft_model(net, library.LoraConfig(**fields), adapter_name="a")


@pytest.mark.parity
@pytest.mark.parametrize("field", ["rank_pattern", "alpha_pattern"])
def test_the_reference_warns_of_the_same_keys(ref: ModuleType, field: str) -> None:
    with pytest.warns(RuntimeWarning, match=rf"{field} keys did not match.*\['9'\]"):
        _theirs(ref, r=2, target_modules=["0"], **{field: {"0": 1, "9": 1}})


@pytest.mark.parity
@pytest.mark.parametrize(("names", "value"), [(None, 1.0), (["b"], 2.0)])
def test_the_reference_keeps_the_same_copy(
    ref: ModuleType, names: list[str] | None, value: float
) -> None:
    library = adapter_library()
    fields = {"r": 2, "target_modules": ["0"], "modules_to_save": ["2"]}
    peft = _theirs(ref, **fields)
    peft.add_adapter("b", library.LoraConfig(**fields))
    with ref.no_grad():
        for fill, name in ((1.0, "a"), (2.0, "b")):
            peft.base_model.model[2].modules_to_save[name].weight.fill_(fill)
    merged = peft.merge_and_unload(adapter_names=names)
    assert bool((merged[2].weight == value).all())
