"""A prompt stays on whichever stack runs once ``modules_to_save`` copies it (LCD-1306)."""

from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import (
    PeftConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptTuningConfig,
    get_peft_model,
)

_METHODS: dict[str, type[PeftConfig]] = {
    "prompt": PromptTuningConfig,
    "prefix": PrefixTuningConfig,
}
_SMALL: dict[str, object] = {
    "vocab_size": 32,
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 16,
    "bos_token_id": None,
    "eos_token_id": None,
    "pad_token_id": 0,
}
_T5: dict[str, object] = {
    "vocab_size": 32,
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_decoder_layers": 1,
    "num_attention_heads": 2,
    "head_dim": 4,
    "intermediate_size": 16,
}
_MODELS: dict[str, tuple[str, str, dict[str, object]]] = {
    "gpt2": ("gpt2_small_lm", "CAUSAL_LM", _SMALL),
    "bert": ("bert_base_cls", "SEQ_CLS", _SMALL),
    "t5": ("t5_small_seq2seq", "SEQ_2_SEQ_LM", _T5),
}
# The stack, both stacks, and the module that holds them.
_CASES = [
    ("t5", ["encoder"]),
    ("t5", ["decoder"]),
    ("t5", ["encoder", "decoder"]),
    ("t5", ["t5"]),
    ("gpt2", ["transformer"]),
    ("bert", ["bert"]),
]
_IDS = [f"{family}-{'+'.join(saved)}" for family, saved in _CASES]


def _base(family: str) -> nn.Module:
    lucid.manual_seed(0)
    name, _, overrides = _MODELS[family]
    return create_model(name, **overrides).eval()


def _config(method: str, family: str, saved: list[str] | None = None) -> PeftConfig:
    return _METHODS[method](  # type: ignore[call-arg]
        task_type=_MODELS[family][1], num_virtual_tokens=2, modules_to_save=saved
    )


def _batch(family: str) -> dict[str, lucid.Tensor]:
    ids = lucid.tensor([[2, 3, 4]]).long()
    if family == "t5":
        return {"input_ids": ids, "decoder_input_ids": ids}
    return {"input_ids": ids}


def _logits(model: nn.Module, family: str) -> lucid.Tensor:
    return model(**_batch(family)).logits


def _step(model: PeftModel, family: str, name: str, saved: bool) -> None:
    """One backward pass under ``name`` reaches its prompt, its copies and nothing else."""
    tuner = model.base_model
    model.set_adapter(name)
    model.zero_grad(set_to_none=True)
    logits = _logits(model, family)
    lucid.manual_seed(1)
    (logits * lucid.randn_like(logits)).sum().backward()
    for held, encoder in tuner.prompt_encoder.items():
        grads = [p.grad for p in encoder.parameters() if p.grad is not None]
        if held == name:
            assert any(float(g.abs().sum()) > 0.0 for g in grads), name
        else:
            assert not grads, held
    trained = {n for n, p in model.named_parameters() if p.grad is not None}
    if saved:
        assert any(f"modules_to_save.{name}." in n for n in trained)
    assert not any("original_module" in n for n in trained)


def _no_stray_hooks(model: nn.Module, tuner: object) -> None:
    for module in model.modules():
        for hook in module._forward_pre_hooks.values():
            assert getattr(hook, "_tuner", tuner) is tuner


@pytest.mark.parametrize("method", list(_METHODS))
@pytest.mark.parametrize(("family", "saved"), _CASES, ids=_IDS)
def test_a_later_adapter_saves_a_hooked_stack(family: str, saved: list[str], method: str) -> None:
    model = get_peft_model(_base(family), _config(method, family))
    before = _logits(model, family)
    model.add_adapter("x", _config(method, family, saved))
    _no_stray_hooks(model, model.base_model)
    assert lucid.equal(_logits(model, family), before)
    _step(model, family, "x", saved=True)
    _step(model, family, "default", saved=False)
    _step(model, family, "x", saved=True)
    model.set_adapter("default")
    assert lucid.equal(_logits(model, family), before)


@pytest.mark.parametrize("method", list(_METHODS))
@pytest.mark.parametrize(("family", "saved"), _CASES, ids=_IDS)
def test_the_first_adapter_saves_a_hooked_stack(family: str, saved: list[str], method: str) -> None:
    model = get_peft_model(_base(family), _config(method, family, saved))
    model.add_adapter("x", _config(method, family))
    _no_stray_hooks(model, model.base_model)
    _step(model, family, "default", saved=True)
    model.set_adapter("x")
    model.zero_grad(set_to_none=True)
    _logits(model, family).sum().backward()
    assert any(p.grad is not None for p in model.base_model.prompt_encoder["x"].parameters())
    _step(model, family, "default", saved=True)


@pytest.mark.parametrize("method", list(_METHODS))
@pytest.mark.parametrize(("family", "saved"), _CASES, ids=_IDS)
def test_delete_and_unload_after_a_later_save(family: str, saved: list[str], method: str) -> None:
    base = _base(family)
    plain = _logits(base, family)
    model = get_peft_model(base, _config(method, family))
    before = _logits(model, family)
    model.add_adapter("x", _config(method, family, saved))
    model.set_adapter("x")
    model.delete_adapter("x")
    assert lucid.equal(_logits(model, family), before)
    model.add_adapter("y", _config(method, family, saved))
    _step(model, family, "y", saved=True)
    restored = model.unload()
    assert not any(m._forward_pre_hooks for m in restored.modules())
    assert lucid.equal(_logits(restored, family), plain)


@pytest.mark.parametrize("method", list(_METHODS))
@pytest.mark.parametrize(("family", "saved"), _CASES, ids=_IDS)
def test_saved_and_loaded(family: str, saved: list[str], method: str, tmp_path: Path) -> None:
    model = get_peft_model(_base(family), _config(method, family))
    model.add_adapter("x", _config(method, family, saved))
    model.set_adapter("x")
    with lucid.no_grad():
        for name, param in model.named_parameters():
            if "modules_to_save.x." in name:
                param.add_(0.01)
    wanted = _logits(model, family)
    model.save_pretrained(str(tmp_path))
    loaded = PeftModel.from_pretrained(_base(family), str(tmp_path))
    loaded.load_adapter(str(tmp_path / "x"), "x")
    loaded.set_adapter("x")
    _no_stray_hooks(loaded, loaded.base_model)
    assert lucid.allclose(_logits(loaded, family), wanted)


def test_generation_counts_the_prefix_rows_once() -> None:
    model = get_peft_model(_base("t5"), _config("prefix", "t5"))
    ids = lucid.tensor([[2, 3, 4]]).long()
    before = model.generate(input_ids=ids, max_new_tokens=3)
    model.add_adapter("x", _config("prefix", "t5", ["t5"]))
    model.set_adapter("default")
    assert lucid.equal(model.generate(input_ids=ids, max_new_tokens=3), before)
