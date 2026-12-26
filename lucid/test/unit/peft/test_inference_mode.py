"""``inference_mode`` puts an adapter's own modules in eval mode, and merged models unmerge on a switch."""

from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, get_peft_model
from lucid.test.unit.peft._parity import adapter_library


def _net() -> nn.Module:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 4))


def _config(**fields: object) -> LoraConfig:
    fields = {"r": 2, "lora_dropout": 0.5, "target_modules": ["0"], **fields}
    return LoraConfig(modules_to_save=["2"], **fields)  # type: ignore[arg-type]


def _modes(layer: Any, wrapper: Any, adapter: str) -> tuple[bool, bool, bool]:
    return (
        layer.lora_dropout[adapter].training,
        layer.lora_A[adapter].training,
        wrapper.modules_to_save[adapter].training,
    )


def _of(peft: PeftModel, adapter: str = "default") -> tuple[bool, bool, bool]:
    return _modes(peft.base_model.model[0], peft.base_model.model[2], adapter)


def _scenario(peft: Any, modes: Any) -> list[object]:
    """The modes after each step a user can take; run on Lucid and on the reference."""
    seen: list[object] = []
    peft.train()
    seen.append(modes(peft, "default"))
    peft.set_adapter("default", inference_mode=True)
    seen.append(modes(peft, "default"))
    peft.set_adapter("default")
    seen.append(modes(peft, "default"))
    peft.eval()
    peft.set_adapter("default")
    seen.append(modes(peft, "default"))
    return seen


_EXPECTED = [(True,) * 3, (False,) * 3, (True,) * 3, (False,) * 3]


def test_set_adapter_sets_the_mode_of_the_adapters_modules() -> None:
    assert _scenario(get_peft_model(_net(), _config()), _of) == _EXPECTED


def test_under_inference_mode_nothing_is_dropped_or_trained() -> None:
    peft = get_peft_model(_net(), _config(init_lora_weights=False))
    peft.train()
    peft.set_adapter("default", inference_mode=True)
    x = lucid.randn(8, 6)
    assert lucid.equal(peft(x), peft(x))
    assert not any(p.requires_grad for p in peft.parameters())


def test_an_adapter_added_for_inference_starts_in_eval_mode() -> None:
    peft = get_peft_model(_net(), _config())
    peft.train()
    peft.add_adapter("frozen", _config(inference_mode=True))
    layer = peft.base_model.model[0]
    assert not layer.lora_dropout["frozen"].training
    assert layer.lora_dropout["default"].training


def test_switching_a_merged_model_unmerges_it_with_a_warning() -> None:
    peft = get_peft_model(_net(), _config(init_lora_weights=False))
    peft.add_adapter("other", _config(init_lora_weights=False))
    peft.eval()
    weight = peft.base_model.model[0].base_layer.weight.detach().clone()
    peft.merge_adapter()
    with pytest.warns(UserWarning, match="Unmerging the model first"):
        peft.set_adapter("other")
    assert not peft.base_model.model[0].merged
    assert lucid.allclose(peft.base_model.model[0].base_layer.weight, weight, atol=1e-6)


def test_a_head_of_an_eval_model_stays_in_eval_mode_across_a_switch() -> None:
    peft = get_peft_model(_net().eval(), _config())
    peft.set_adapter("default")
    wrapper = peft.base_model.model[2]
    assert not wrapper.training and not wrapper.modules_to_save["default"].training


def _twin(ref: ModuleType) -> Any:
    return ref.nn.Sequential(ref.nn.Linear(6, 5), ref.nn.ReLU(), ref.nn.Linear(5, 4))


def _reference(ref: ModuleType, **fields: object) -> Any:
    library = adapter_library()
    given = {"r": 2, "lora_dropout": 0.5, "target_modules": ["0"], "modules_to_save": ["2"]}
    return library.get_peft_model(_twin(ref), library.LoraConfig(**(given | fields)))


@pytest.mark.parity
def test_the_modes_are_the_references(ref: ModuleType) -> None:
    theirs = _reference(ref)
    assert _scenario(theirs, _of) == _EXPECTED


@pytest.mark.parity
def test_the_reference_unmerges_on_a_switch_with_the_same_warning(ref: ModuleType) -> None:
    theirs = _reference(ref)
    theirs.merge_adapter()
    with pytest.warns(UserWarning, match="Unmerging the model first"):
        theirs.set_adapter("default")
    assert not theirs.base_model.model[0].merged


@pytest.mark.parity
def test_the_reference_keeps_that_head_in_eval_mode(ref: ModuleType) -> None:
    library = adapter_library()
    config = library.LoraConfig(r=2, target_modules=["0"], modules_to_save=["2"])
    theirs = library.get_peft_model(_twin(ref).eval(), config)
    theirs.set_adapter("default")
    wrapper = theirs.base_model.model[2]
    assert not wrapper.training and not wrapper.modules_to_save["default"].training
