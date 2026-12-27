"""One model's prompt adapters share a task type (LCD-1328).

The hooks that read a prompt are placed for the first adapter's task, so an adapter of another
task would be read in the wrong layout.  The reference library accepts such an adapter; here it
is refused before anything changes.
"""

import copy
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import PeftConfig, PeftModel, PrefixTuningConfig, PromptTuningConfig, get_peft_model

_METHODS = [PrefixTuningConfig, PromptTuningConfig]
_IDS = lucid.tensor([[1, 2, 3]]).long()


def _lm() -> nn.Module:
    lucid.manual_seed(0)
    model: nn.Module = create_model(
        "gpt2_small_lm",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        bos_token_id=None,
        eos_token_id=None,
    )
    return model.eval()


def _adapted(method: type[PeftConfig], task: str | None) -> PeftModel:
    config = method(task_type=task, num_virtual_tokens=3)  # type: ignore[call-arg]
    return get_peft_model(_lm(), config).eval()


def _logits(model: nn.Module) -> lucid.Tensor:
    with lucid.no_grad():
        logits: lucid.Tensor = model(input_ids=_IDS).logits
    return logits


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("task", ["SEQ_2_SEQ_LM", "SEQ_CLS", None])
def test_an_adapter_of_another_task_is_refused_before_anything_changes(
    method: type[PeftConfig], task: str | None, tmp_path: Path
) -> None:
    peft = _adapted(method, "CAUSAL_LM")
    wanted = _logits(peft)
    trainable = [p.requires_grad for p in peft.parameters()]
    other = method(task_type=task, num_virtual_tokens=3)  # type: ignore[call-arg]
    source = copy.deepcopy(peft)
    source.peft_config["default"].task_type = other.task_type
    source.save_pretrained(tmp_path)
    named = f"task_type={task!r}.*task_type='CAUSAL_LM'"

    with pytest.raises(ValueError, match=named):
        peft.add_adapter("other", other)
    for name in ("other", "default"):
        with pytest.raises(ValueError, match=named):
            peft.load_adapter(tmp_path, name)

    assert list(peft.peft_config) == ["default"]
    assert [p.requires_grad for p in peft.parameters()] == trainable
    assert lucid.equal(_logits(peft), wanted)


def test_the_hooked_task_outlives_the_adapters(tmp_path: Path) -> None:
    peft = _adapted(PromptTuningConfig, "CAUSAL_LM")
    with pytest.warns(UserWarning):
        peft.add_adapter("second", PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=2))
        peft.delete_adapter("default")
    peft.delete_adapter("second")
    with pytest.raises(ValueError, match="task_type"):
        peft.add_adapter("third", PromptTuningConfig(num_virtual_tokens=2))


def test_set_adapter_refuses_a_mixed_model_an_older_release_built() -> None:
    peft = _adapted(PromptTuningConfig, "CAUSAL_LM")
    peft.add_adapter("second", PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=2))
    peft.peft_config["second"].task_type = (
        _adapted(PromptTuningConfig, None).peft_config["default"].task_type
    )
    del vars(peft.base_model)["_hooked_task"]
    with pytest.raises(ValueError, match="task_type"):
        peft.set_adapter("second")
    assert peft.active_adapter == "default"
