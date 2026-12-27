"""One model's prompt adapters share a layout (LCD-1328).

The hooks that read a prompt are placed for the first adapter's task: on a single stack, or on an
encoder and a decoder.  An adapter whose task puts it on the other would be read wrongly and is
refused before anything changes.  Tasks of one layout sit beside each other, as in the reference
library; the output shapes below are its release 0.22.0 on the same GPT-2.
"""

from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import PeftConfig, PrefixTuningConfig, PromptTuningConfig, get_peft_model

_METHODS = [PrefixTuningConfig, PromptTuningConfig]
_IDS = lucid.tensor([[1, 2, 3]]).long()
_SINGLE = ["CAUSAL_LM", "SEQ_CLS", "TOKEN_CLS", "QUESTION_ANS", "FEATURE_EXTRACTION", None]
#: (first, other): one on a single stack, one on an encoder-decoder.
_CROSSING = [
    ("CAUSAL_LM", "SEQ_2_SEQ_LM"),
    ("SEQ_CLS", "SEQ_2_SEQ_LM"),
    (None, "SEQ_2_SEQ_LM"),
    ("SEQ_2_SEQ_LM", "CAUSAL_LM"),
    ("SEQ_2_SEQ_LM", "SEQ_CLS"),
    ("SEQ_2_SEQ_LM", None),
]


def _config(method: type[PeftConfig], task: str | None, virtual: int = 3) -> PeftConfig:
    return method(task_type=task, num_virtual_tokens=virtual)  # type: ignore[call-arg]


def _model(task: str | None) -> nn.Module:
    lucid.manual_seed(0)
    sizes = dict(vocab_size=32, num_hidden_layers=2, num_attention_heads=2)
    if task == "SEQ_2_SEQ_LM":
        model: nn.Module = create_model(
            "t5_small_seq2seq",
            hidden_size=16,
            num_decoder_layers=2,
            head_dim=8,
            intermediate_size=32,
            **sizes,
        )
    else:
        name = "gpt2_small_cls" if task == "SEQ_CLS" else "gpt2_small_lm"
        model = create_model(name, hidden_size=16, bos_token_id=None, eos_token_id=None, **sizes)
    return model.eval()


def _logits(model: nn.Module) -> lucid.Tensor:
    call = {"input_ids": _IDS}
    if model.base_model.peft_config["default"].task_type == "SEQ_2_SEQ_LM":
        call["decoder_input_ids"] = _IDS
    with lucid.no_grad():
        logits: lucid.Tensor = model(**call).logits
    return logits


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("second", _SINGLE)
@pytest.mark.parametrize("first", ["CAUSAL_LM", "FEATURE_EXTRACTION", None])
def test_tasks_of_one_layout_sit_beside_each_other(
    method: type[PeftConfig], first: str | None, second: str | None, tmp_path: Path
) -> None:
    peft = get_peft_model(_model(first), _config(method, first)).eval()
    peft.add_adapter("other", _config(method, second, virtual=2))
    peft.set_adapter("other")
    peft.eval()
    # The reference's rows: the input's, and the active prompt's where it goes in front of them.
    rows = 3 if method is PrefixTuningConfig else 5
    assert _logits(peft).shape == (1, rows, 32)
    peft.save_pretrained(tmp_path)
    again = get_peft_model(_model(first), _config(method, first)).eval()
    again.load_adapter(tmp_path / "other", "other")
    again.set_adapter("other")
    assert _logits(again).shape == (1, rows, 32)
    again.load_adapter(tmp_path / "other", "other")  # over the values it holds


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize(("first", "other"), _CROSSING)
def test_the_other_layout_is_refused_before_anything_changes(
    method: type[PeftConfig], first: str | None, other: str | None, tmp_path: Path
) -> None:
    peft = get_peft_model(_model(first), _config(method, first)).eval()
    wanted = _logits(peft)
    trainable = [p.requires_grad for p in peft.parameters()]
    get_peft_model(_model(other), _config(method, other)).save_pretrained(tmp_path)
    named = f"task_type={other!r}.*task_type={first!r}"

    with pytest.raises(ValueError, match=named):
        peft.add_adapter("other", _config(method, other))
    for name in ("other", "default"):
        with pytest.raises(ValueError, match=named):
            peft.load_adapter(tmp_path, name)

    assert list(peft.peft_config) == ["default"]
    assert [p.requires_grad for p in peft.parameters()] == trainable
    assert lucid.equal(_logits(peft), wanted)


def test_the_hooked_layout_outlives_the_adapters() -> None:
    peft = get_peft_model(_model("CAUSAL_LM"), _config(PromptTuningConfig, "CAUSAL_LM"))
    with pytest.warns(UserWarning):
        peft.add_adapter("second", _config(PromptTuningConfig, "CAUSAL_LM"))
        peft.delete_adapter("default")
    peft.delete_adapter("second")
    with pytest.raises(ValueError, match="task_type"):
        peft.add_adapter("third", _config(PromptTuningConfig, "SEQ_2_SEQ_LM"))


def test_set_adapter_refuses_a_mixed_model_an_older_release_built() -> None:
    peft = get_peft_model(_model("CAUSAL_LM"), _config(PromptTuningConfig, "CAUSAL_LM"))
    peft.add_adapter("second", _config(PromptTuningConfig, "CAUSAL_LM"))
    peft.peft_config["second"].task_type = _config(PromptTuningConfig, "SEQ_2_SEQ_LM").task_type
    del vars(peft.base_model)["_hooked_task"]
    with pytest.raises(ValueError, match="task_type"):
        peft.set_adapter("second")
    assert peft.active_adapter == "default"
