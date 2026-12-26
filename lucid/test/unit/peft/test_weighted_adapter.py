"""What ``add_weighted_adapter`` merges of ``lora_bias``, and what it refuses, as the reference does."""

from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, get_peft_model
from lucid.test.unit.peft._parity import across, adapter_library, gap


def _net() -> nn.Module:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 4))


def _fill(peft: PeftModel, adapter: str) -> None:
    """Give ``adapter`` factors and, where it has them, biases that are not zero."""
    for index in (0, 2):
        layer = peft.base_model.model[index]
        with lucid.no_grad():
            for table in (layer.lora_A, layer.lora_B):
                for parameter in table[adapter].parameters():
                    parameter.copy_(lucid.randn(*parameter.shape))


def _pair(a_bias: bool, b_bias: bool) -> PeftModel:
    def config(bias: bool, alpha: int) -> LoraConfig:
        return LoraConfig(r=2, lora_alpha=alpha, lora_bias=bias, target_modules=["0", "2"])

    peft = get_peft_model(_net(), config(a_bias, 4), adapter_name="a")
    peft.add_adapter("b", config(b_bias, 6))
    lucid.manual_seed(1)
    _fill(peft, "a")
    _fill(peft, "b")
    return peft


@pytest.mark.parametrize(("a_bias", "b_bias"), [(True, False), (False, True), (True, True)])
def test_the_bias_is_the_weighted_sum_of_the_scaled_biases(a_bias: bool, b_bias: bool) -> None:
    peft = _pair(a_bias, b_bias)
    peft.base_model.add_weighted_adapter(["a", "b"], [0.5, -2.0], "mix", combination_type="cat")
    assert peft.peft_config["mix"].lora_bias
    x = lucid.randn(3, 6)
    for index in (0, 2):
        layer = peft.base_model.model[index]
        inputs = x if index == 0 else lucid.randn(3, 5)
        base = layer.base_layer(inputs)
        added = {}
        for name in ("a", "b", "mix"):
            layer.set_adapter(name)
            added[name] = layer(inputs) - base
        expected = 0.5 * added["a"] - 2.0 * added["b"]
        assert lucid.allclose(added["mix"], expected, atol=1e-5)


def test_no_biased_source_makes_an_unbiased_adapter() -> None:
    peft = _pair(False, False)
    peft.base_model.add_weighted_adapter(["a", "b"], [0.5, 0.5], "mix", combination_type="cat")
    assert not peft.peft_config["mix"].lora_bias
    assert peft.base_model.model[0].lora_B["mix"].bias is None


@pytest.mark.parametrize(("kind", "match"), [("use_dora", "DoRA"), ("target_parameters", "Par")])
def test_a_source_the_reference_refuses_is_refused(kind: str, match: str) -> None:
    extra: dict[str, Any] = {
        "use_dora": {"use_dora": True},
        "target_parameters": {"target_parameters": ["0.weight"], "target_modules": ["2"]},
    }[kind]
    config = LoraConfig(**{"r": 2, "target_modules": ["0"], **extra})
    peft = get_peft_model(_net(), config, adapter_name="a")
    peft.add_adapter("b", LoraConfig(r=2, target_modules=["2"]))
    with pytest.raises(ValueError, match=f"does not support .*{match}"):
        peft.base_model.add_weighted_adapter(["a", "b"], [0.5, 0.5], "mix")
    assert sorted(peft.peft_config) == ["a", "b"]


def _twin(ref: ModuleType, net: nn.Module) -> Any:
    twin = ref.nn.Sequential(ref.nn.Linear(6, 5), ref.nn.ReLU(), ref.nn.Linear(5, 4))
    with ref.no_grad():
        for index in (0, 2):
            twin[index].weight.copy_(across(ref, net[index].weight))
            twin[index].bias.copy_(across(ref, net[index].bias))
    return twin


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["linear", "cat", "svd"])
@pytest.mark.parametrize(("a_bias", "b_bias"), [(True, False), (True, True)])
def test_the_combined_adapter_is_the_references(
    ref: ModuleType, kind: str, a_bias: bool, b_bias: bool
) -> None:
    library = adapter_library()
    mine = _pair(a_bias, b_bias)

    def config(bias: bool, alpha: int) -> Any:
        return library.LoraConfig(r=2, lora_alpha=alpha, lora_bias=bias, target_modules=["0", "2"])

    theirs = library.get_peft_model(_twin(ref, _net()), config(a_bias, 4), adapter_name="a")
    theirs.add_adapter("b", config(b_bias, 6))
    with ref.no_grad():
        for index in (0, 2):
            layer, other = mine.base_model.model[index], theirs.base_model.model[index]
            for name in ("a", "b"):
                for table in ("lora_A", "lora_B"):
                    for leaf, value in getattr(layer, table)[name].named_parameters():
                        getattr(getattr(other, table)[name], leaf).copy_(across(ref, value))
    mine.base_model.add_weighted_adapter(["a", "b"], [0.7, -0.4], "mix", combination_type=kind)
    theirs.base_model.add_weighted_adapter(["a", "b"], [0.7, -0.4], "mix", combination_type=kind)
    mine.set_adapter("mix")
    theirs.set_adapter("mix")
    x = lucid.randn(3, 6)
    assert gap(ref, mine(x), theirs(across(ref, x))) < 1e-4


@pytest.mark.parity
def test_the_reference_refuses_dora(ref: ModuleType) -> None:
    library = adapter_library()
    peft = library.get_peft_model(
        _twin(ref, _net()),
        library.LoraConfig(r=2, target_modules=["0"], use_dora=True),
        adapter_name="a",
    )
    peft.add_adapter("b", library.LoraConfig(r=2, target_modules=["2"]))
    with pytest.raises(ValueError, match="does not support DoRA"):
        peft.base_model.add_weighted_adapter(["a", "b"], [0.5, 0.5], "mix")
