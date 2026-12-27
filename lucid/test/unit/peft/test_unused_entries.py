"""An ``exclude_modules`` or ``target_modules`` that reaches nothing says so."""

import warnings
from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import IA3Config, LoHaConfig, LoraConfig, PeftConfig, PeftMixedModel, get_peft_model
from lucid.test.unit.peft._parity import adapter_library


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        lucid.manual_seed(0)
        self.fc = nn.Linear(4, 4)
        self.act = nn.ReLU()
        self.head = nn.Linear(4, 4)


def _config(kind: str, **fields: Any) -> PeftConfig:
    if kind == "ia3":
        return IA3Config(target_modules=["fc"], feedforward_modules=[], **fields)
    if kind == "loha":
        return LoHaConfig(r=2, target_modules=["fc"], **fields)
    return LoraConfig(r=2, target_modules=["fc"], **fields)


def _messages(config: PeftConfig) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        get_peft_model(_Net(), config)
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("kind", ["lora", "ia3", "loha"])
@pytest.mark.parametrize(
    ("excluded", "named"),
    [(["nothing_here", "other"], "['nothing_here', 'other']"), (r"nope\..*", r"'nope\\..*'")],
)
def test_an_exclusion_that_leaves_nothing_out_warns(
    kind: str, excluded: str | list[str], named: str
) -> None:
    found = _messages(_config(kind, exclude_modules=excluded))
    assert [m for m in found if "exclude_modules" in m and named in m], found


@pytest.mark.parametrize("kind", ["lora", "ia3", "loha"])
@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"exclude_modules": ["head"]},
        # A module that was never a target is still left out.
        {"exclude_modules": ["act"]},
        # One used entry keeps the unused one beside it quiet, as in the reference.
        {"exclude_modules": ["act", "nothing_here"]},
        {"exclude_modules": r"he.d"},
        # ``modules_to_save`` keeps a module out too.
        {"exclude_modules": ["nothing_here"], "modules_to_save": ["head"]},
    ],
)
def test_an_exclusion_that_is_used_says_nothing(kind: str, fields: dict[str, Any]) -> None:
    assert not [m for m in _messages(_config(kind, **fields)) if "exclude_modules" in m]


def test_a_second_adapter_and_a_mixed_model_warn_too() -> None:
    config = LoraConfig(r=2, target_modules=["fc"], exclude_modules=["nothing_here"])
    model = get_peft_model(_Net(), LoraConfig(r=2, target_modules=["fc"]))
    with pytest.warns(UserWarning, match="nothing_here"):
        model.add_adapter("second", config)
    with pytest.warns(UserWarning, match="nothing_here"):
        PeftMixedModel(_Net(), config)


def test_target_modules_that_match_nothing_beside_parameters_warn() -> None:
    config = LoraConfig(r=2, target_modules=["nothing_here"], target_parameters=["fc.weight"])
    with pytest.warns(RuntimeWarning, match=r"target_modules=\['nothing_here'\] were set"):
        get_peft_model(_Net(), config)


def _theirs(ref: ModuleType, **fields: object) -> list[str]:
    net = ref.nn.Module()
    net.fc, net.act, net.head = ref.nn.Linear(4, 4), ref.nn.ReLU(), ref.nn.Linear(4, 4)
    library = adapter_library()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        library.get_peft_model(net, library.LoraConfig(r=2, **fields))
    return [str(w.message) for w in caught]


@pytest.mark.parity
@pytest.mark.parametrize(
    "excluded", [["nothing_here"], ["head"], ["act", "nothing_here"], r"nope\..*"]
)
def test_the_reference_warns_under_the_same_condition(
    ref: ModuleType, excluded: str | list[str]
) -> None:
    fields: dict[str, Any] = {"target_modules": ["fc"], "exclude_modules": excluded}
    ours = _messages(LoraConfig(r=2, **fields))
    theirs = _theirs(ref, **fields)
    assert any("exclude_modules" in m for m in ours) == any("exclude_modules" in m for m in theirs)
