"""A tuner that refuses its model leaves the model as it found it (every registered host).

Constructing a tuner is one transaction: whatever raises, wherever it raises — a layout that
finds no head to hook after ``modules_to_save`` wrapped the others, a layer that cannot be built
for the second target after the first was initialised in place, the last step of the
constructor — the model keeps its modules, its parameters (the same objects, the same values,
the same ``requires_grad``), its attributes and its hooks.  The hosts come from the registry,
so a method added later is held to it without a row here.
"""

import dataclasses

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import LoraConfig, PeftConfig, PeftType, TaskType
from lucid.peft.tuners._base import _TUNERS, _AdapterHost
from lucid.peft.tuners._prompt._encoder import _Injection
from lucid.peft.tuners._prompt._tuner import _PromptLearningTuner
from lucid.peft.tuners.lora import AstraConfig, preprocess_astra
from lucid.peft.tuners.lora._inits import _Init
from lucid.test._helpers.special_tokens import NO_SPECIAL_TOKENS
from lucid.test.audit._builders import BUILDERS

_HOSTS = sorted(_TUNERS.values(), key=lambda host: host.__name__)
_PROMPTS = [host for host in _HOSTS if issubclass(host, _PromptLearningTuner)]
_IN_FRONT = [host for host in _PROMPTS if host._encoder_class.injection == _Injection.EMBEDDINGS]
_FACTORISING = sorted(s.spelling for s in _Init._strategies.values() if s.factorises)


class _Refused(Exception):
    """What the forced refusal raises."""


def _refuse(self: object) -> None:
    raise _Refused


def _fresh(host: type[_AdapterHost]) -> tuple[nn.Module, PeftConfig]:
    """The model ``host``'s audit builder adapts, taken back out, and the config it stored."""
    built = BUILDERS[host]()
    config = next(iter(built.peft_config.values()))
    return built.unload(), config


def _serving(hosts: list[type[_AdapterHost]], task: TaskType) -> list[type[_AdapterHost]]:
    """The ``hosts`` whose config takes ``task`` (a method for one task, CPT's, never meets another)."""
    serving = []
    for host in hosts:
        _, config = _fresh(host)
        try:
            dataclasses.replace(config, task_type=task)
        except ValueError:
            continue
        serving.append(host)
    return serving


def _serving(hosts: list[type[_AdapterHost]], task: TaskType) -> list[type[_AdapterHost]]:
    """The ``hosts`` whose config takes ``task`` (a method for one task, CPT's, never meets another)."""
    serving = []
    for host in hosts:
        _, config = _fresh(host)
        try:
            dataclasses.replace(config, task_type=task)
        except ValueError:
            continue
        serving.append(host)
    return serving


def _state(model: nn.Module) -> dict[str, object]:
    """Everything a refused construction must not change: a comparable snapshot of ``model``."""
    return {
        "state_dict": list(model.state_dict()),
        "modules": {
            name: (id(module), type(module), len(module._forward_pre_hooks))
            for name, module in model.named_modules(remove_duplicate=False)
        },
        "parameters": {
            name: (id(param), param.requires_grad, param.clone())
            for name, param in model.named_parameters(remove_duplicate=False)
        },
        "attributes": sorted(model.__dict__),
    }


def _assert_unchanged(before: dict[str, object], after: dict[str, object]) -> None:
    assert after["state_dict"] == before["state_dict"]
    assert after["modules"] == before["modules"]
    assert after["attributes"] == before["attributes"]
    kept, now = before["parameters"], after["parameters"]
    assert isinstance(kept, dict) and isinstance(now, dict)
    assert list(now) == list(kept)
    for name, (ident, flag, value) in kept.items():
        assert now[name][:2] == (ident, flag), name
        assert bool((now[name][2] == value).all().item()), f"{name} was rewritten"


def _with_a_module_trained_in_full(config: PeftConfig, name: str) -> PeftConfig:
    """``config`` that also trains the module ``name`` in full, which every host that can plans before it mutates."""
    if not any(field.name == "modules_to_save" for field in dataclasses.fields(config)):
        return config  # X-LoRA trains its classifier alone
    return dataclasses.replace(config, modules_to_save=[name])


def _lm() -> nn.Module:
    return create_model(
        "gpt2_small_lm",
        vocab_size=16,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=8,
        tie_word_embeddings=False,
        **NO_SPECIAL_TOKENS,
    )


def test_the_registry_has_every_family_this_guard_is_for() -> None:
    assert len(_HOSTS) >= 10
    assert {PeftType.LORA, PeftType.PROMPT_TUNING} <= set(_TUNERS)
    assert _IN_FRONT and _FACTORISING == ["astra", "lora_ga", "olora", "pissa"]


@pytest.mark.parametrize("host", _HOSTS, ids=lambda host: host.__name__)
def test_a_failure_in_the_last_step_leaves_the_model_as_it_was(
    host: type[_AdapterHost], monkeypatch: pytest.MonkeyPatch
) -> None:
    model, config = _fresh(host)
    # A language model's head, or the audit's second linear layer.
    module_to_save = "lm_head" if "lm_head" in dict(model.named_modules()) else "2"
    config = _with_a_module_trained_in_full(config, module_to_save)
    before = _state(model)
    monkeypatch.setattr(host, "_mark_only_adapters_as_trainable", _refuse)
    with pytest.raises(_Refused):
        host(model, config, "default")
    _assert_unchanged(before, _state(model))
    monkeypatch.undo()
    assert isinstance(host(model, config, "default"), host), "the model is fit to be adapted again"


@pytest.mark.parametrize(
    "host", _serving(_PROMPTS, TaskType.SEQ_2_SEQ_LM), ids=lambda host: host.__name__
)
def test_a_prompt_on_a_model_without_an_encoder_and_decoder_is_refused_whole(
    host: type[_AdapterHost],
) -> None:
    _, config = _fresh(host)
    model = _lm()
    config = dataclasses.replace(
        config, task_type=TaskType.SEQ_2_SEQ_LM, modules_to_save=["lm_head"]
    )
    before = _state(model)
    with pytest.raises(NotImplementedError, match="get_encoder"):
        host(model, config, "default")
    _assert_unchanged(before, _state(model))


@pytest.mark.parametrize(
    "host", _serving(_IN_FRONT, TaskType.TOKEN_CLS), ids=lambda host: host.__name__
)
def test_a_token_level_prompt_without_a_head_to_cut_is_refused_whole(
    host: type[_AdapterHost],
) -> None:
    _, config = _fresh(host)
    model = _lm()
    config = dataclasses.replace(config, task_type=TaskType.TOKEN_CLS, modules_to_save=["lm_head"])
    before = _state(model)
    with pytest.raises(NotImplementedError, match="classifier / score"):
        host(model, config, "default")
    _assert_unchanged(before, _state(model))


def _prepared(
    net: nn.Sequential, init: str, *, r: int, targets: list[str], built: list[str]
) -> LoraConfig:
    """The config that adapts ``built``; ``astra`` first gathers what it needs over ``targets``."""
    if init != "astra":
        return LoraConfig(r=r, target_modules=built, init_lora_weights=init)
    config = LoraConfig(
        r=r, target_modules=targets, init_lora_weights=init, astra_config=AstraConfig()
    )
    preprocess_astra(net, config, run_model=lambda: net(lucid.randn(16, 6)))
    return dataclasses.replace(config, target_modules=built)


@pytest.mark.parametrize("init", _FACTORISING)
def test_an_initialisation_that_rewrites_the_base_is_undone_when_a_later_layer_is_refused(
    init: str,
) -> None:
    lucid.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 2))
    before = _state(net)
    # The first layer takes rank 4 and is rewritten; the second, of two outputs, cannot.
    config = _prepared(net, init, r=4, targets=["0"], built=["0", "2"])
    with pytest.raises(ValueError, match="r <= (min|out_features)"):
        _TUNERS[PeftType.LORA](net, config, "default")
    _assert_unchanged(before, _state(net))


@pytest.mark.parametrize("init", _FACTORISING)
def test_an_initialisation_that_rewrites_the_base_is_undone_when_the_constructor_fails_late(
    init: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    lucid.manual_seed(0)
    net = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 2))
    before = _state(net)
    host = _TUNERS[PeftType.LORA]
    config = _prepared(net, init, r=2, targets=["0", "2"], built=["0", "2"])
    monkeypatch.setattr(host, "_mark_only_adapters_as_trainable", _refuse)
    with pytest.raises(_Refused):
        host(net, config, "default")
    _assert_unchanged(before, _state(net))
