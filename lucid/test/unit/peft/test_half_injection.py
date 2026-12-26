"""An injection that fails half-way leaves the model as it was (every method that targets modules).

``test_failed_adapter_add`` holds an add that fails once it is built.  Here the failure comes
from inside the build, at each of the points it goes through, on the last call there, so as
much as possible has been done by then: making a layer, giving an adapter to a layer that is
there, putting a layer in the tree, and widening the finished adapter.
"""

import dataclasses
import functools
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid.nn as nn
from lucid.peft import IA3Config, LoraConfig, PeftConfig, PeftModel, PeftType, get_peft_model
from lucid.peft.tuners import _tuner as tuner_module
from lucid.peft.tuners._base import _TUNERS
from lucid.peft.tuners._layer import _BaseTunerLayer
from lucid.test.unit.peft._tuner_recipes import same
from lucid.test.unit.peft.test_failed_adapter_add import (
    _F32,
    _TARGETED,
    _assert_unchanged,
    _narrowed,
    _recipe,
    _snapshot,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:You are trying to modify a model with PEFT for a second time:UserWarning"
)

#: Where a first adapter can fail, and where a second one can: only a second meets a layer
#: that is there, and only when it reaches the first's module.
_FIRST = ["_create_new_module", "_set_submodule", "_widen_adapter", "update_layer"]
_SECOND = [(stage, reaches) for stage in _FIRST for reaches in ("0", "both")]
_SECOND.append(("_add_to_layer", "both"))


class _Fault(RuntimeError):
    pass


def _owners(stage: str, peft_type: PeftType) -> dict[object, str]:
    """What holds the function ``stage`` names, each with the attribute to replace."""
    if stage == "_set_submodule":
        return {tuner_module: stage}
    if stage == "_widen_adapter":
        return {_BaseTunerLayer: stage}
    if stage == "update_layer":
        classes = _TUNERS[peft_type]._layer_types.values()
        return {cls: stage for cls in classes if hasattr(cls, stage)}
    return {_TUNERS[peft_type]: stage}


def _failing(
    patch: pytest.MonkeyPatch, stage: str, peft_type: PeftType, nth: int | None
) -> list[int]:
    """Count the calls of ``stage`` in the returned list, and fail call number ``nth``.

    ``update_layer`` runs before it fails, so the layer holds all of the new adapter by then.
    """
    calls = [0]

    def counted(real: Callable[..., object]) -> Callable[..., object]:
        @functools.wraps(real)
        def call(*args: object, **kwargs: object) -> object:
            calls[0] += 1
            late = stage == "update_layer"
            if calls[0] == nth and not late:
                raise _Fault(stage)
            made = real(*args, **kwargs)
            if calls[0] == nth:
                raise _Fault(stage)
            return made

        return call

    for owner, name in _owners(stage, peft_type).items():
        replaced = counted(getattr(owner, name))
        bound = stage in ("_create_new_module", "_add_to_layer")  # class methods
        patch.setattr(owner, name, staticmethod(replaced) if bound else replaced)
    return calls


def _calls(stage: str, peft_type: PeftType, run: Callable[[], object]) -> int:
    with pytest.MonkeyPatch.context() as patch:
        calls = _failing(patch, stage, peft_type, None)
        run()
    return calls[0]


def _training(model: nn.Module) -> list[tuple[str, bool]]:
    return [(name, m.training) for name, m in model.named_modules()]


def _flags(model: nn.Module) -> list[tuple[str, int, bool]]:
    return [(n, id(p), p.requires_grad) for n, p in model.named_parameters(remove_duplicate=False)]


@pytest.mark.parametrize("stage", _FIRST)
@pytest.mark.parametrize("peft_type", _TARGETED, ids=lambda t: t.name)
def test_a_first_adapter_that_fails_half_way_leaves_the_model(
    peft_type: PeftType, stage: str, device: str, tmp_path: Path
) -> None:
    recipe = _recipe(peft_type)
    config = recipe.config(_F32, device, tmp_path)
    n = _calls(stage, peft_type, lambda: get_peft_model(recipe.base(_F32, device), config))
    assert n, f"a first {peft_type.name} adapter does not go through {stage}"
    model = recipe.base(_F32, device)
    modules = [(name, id(m)) for name, m in model.named_modules(remove_duplicate=False)]
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    flags, training, attributes = _flags(model), _training(model), sorted(model.__dict__)
    with pytest.MonkeyPatch.context() as patch:
        _failing(patch, stage, peft_type, n)
        with pytest.raises(_Fault):
            get_peft_model(model, recipe.config(_F32, device, tmp_path))
    assert [(name, id(m)) for name, m in model.named_modules(remove_duplicate=False)] == modules
    assert model.state_dict().keys() == state.keys()
    assert all(same(model.state_dict()[k], v) for k, v in state.items())
    assert _flags(model) == flags
    assert _training(model) == training
    assert sorted(model.__dict__) == attributes


@pytest.mark.parametrize(("stage", "reaches"), _SECOND)
@pytest.mark.parametrize("peft_type", _TARGETED, ids=lambda t: t.name)
def test_a_second_adapter_that_fails_half_way_leaves_the_model(
    peft_type: PeftType, stage: str, reaches: str, device: str, tmp_path: Path
) -> None:
    """Beside a first adapter on ``2`` alone, so the second meets a layer and a bare module."""
    recipe = _recipe(peft_type)

    def built() -> PeftModel:
        first = _narrowed(recipe.config(_F32, device, tmp_path), "2")
        return get_peft_model(recipe.base(_F32, device), first, adapter_name="first")

    def second() -> PeftConfig:
        config = recipe.second(_F32, device, tmp_path)
        if reaches == "both":
            return config
        if isinstance(config, IA3Config):  # its feedforward modules are some of its targets
            config = dataclasses.replace(config, feedforward_modules=[], target_modules=["0", "2"])
        return _narrowed(config, "0")

    dry = built()
    n = _calls(stage, peft_type, lambda: dry.add_adapter("second", second()))
    assert n, f"a second {peft_type.name} adapter does not go through {stage}"
    peft = built()
    before, training = _snapshot(peft), _training(peft)
    with pytest.MonkeyPatch.context() as patch:
        _failing(patch, stage, peft_type, n)
        with pytest.raises(_Fault):
            peft.add_adapter("second", second())
    _assert_unchanged(before, _snapshot(peft))
    assert _training(peft) == training
    for name, layer in peft.base_model.model.named_modules():  # no table keeps the name
        kept = [k for k, v in vars(layer).items() if isinstance(v, dict) and "second" in v]
        assert not kept, f"{name}.{kept} still hold 'second'"
    peft.add_adapter("second", second())
    assert sorted(peft.peft_config) == ["first", "second"]


@pytest.mark.parametrize("init", ["pissa", "olora"])
def test_a_rewritten_weight_is_put_back(init: str, device: str, tmp_path: Path) -> None:
    recipe = _recipe(PeftType.LORA)
    model = recipe.base(_F32, device)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    config = LoraConfig(r=2, target_modules=["0", "2"], init_lora_weights=init)
    with pytest.MonkeyPatch.context() as patch:
        _failing(patch, "_create_new_module", PeftType.LORA, 2)
        with pytest.raises(_Fault):
            get_peft_model(model, config)
    assert model.state_dict().keys() == state.keys()
    assert all(same(model.state_dict()[k], v) for k, v in state.items())
