"""A prompt reads the model's token table as it is now, not as it was at ``get_peft_model`` (LCD-1256)."""

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import (
    PeftModel,
    PromptEncoderConfig,
    PromptLearningConfig,
    PromptTuningConfig,
    get_peft_model,
)

_TINY = dict(
    vocab_size=60,
    hidden_size=16,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    max_position_embeddings=32,
)
_HOSTS = {"CAUSAL_LM": "gpt_lm", "SEQ_CLS": "bert_base_cls"}


def _config(method: str, task: str) -> PromptLearningConfig:
    if method == "prompt":
        return PromptTuningConfig(num_virtual_tokens=4, task_type=task)
    return PromptEncoderConfig(num_virtual_tokens=4, task_type=task, encoder_hidden_size=8)


def _adapted(method: str, task: str, device: str) -> PeftModel:
    lucid.manual_seed(0)
    model = create_model(_HOSTS[task], **_TINY)
    return get_peft_model(model, _config(method, task)).eval().to(device)


def _ids(device: str, row: list[int]) -> lucid.Tensor:
    return lucid.tensor([row], dtype=lucid.int64, device=device)


@pytest.mark.parametrize("task", sorted(_HOSTS))
@pytest.mark.parametrize("method", ["prompt", "p-tuning"])
class TestTheTableIsLookedUpOnEveryCall:
    def test_a_swapped_table_is_read(self, method: str, task: str, device: str) -> None:
        peft = _adapted(method, task, device)
        ids = _ids(device, [1, 2, 3])
        before = peft(ids).logits
        peft.set_input_embeddings(nn.Embedding(60, 16).to(device))
        assert not lucid.allclose(peft(ids).logits, before)

    def test_a_resized_table_takes_the_new_ids(self, method: str, task: str, device: str) -> None:
        peft = _adapted(method, task, device)
        kept = peft(_ids(device, [1, 2, 3])).logits
        peft.resize_token_embeddings(80)
        old = peft(_ids(device, [1, 2, 3])).logits
        assert lucid.allclose(old[..., : kept.shape[-1]], kept, atol=1e-5)
        assert peft(_ids(device, [1, 79])).logits.shape[0] == 1


@pytest.mark.parametrize("method", ["prompt", "p-tuning"])
def test_a_compiled_call_follows_the_swap(method: str, device: str) -> None:
    peft = _adapted(method, "CAUSAL_LM", device)
    compiled = lucid.compile(peft)
    ids = _ids(device, [1, 2, 3])
    first = compiled(ids).logits
    assert lucid.allclose(compiled(ids).logits, first)
    peft.set_input_embeddings(nn.Embedding(60, 16).to(device))
    swapped = compiled(ids).logits
    assert not lucid.allclose(swapped, first)
    assert lucid.allclose(swapped, peft(ids).logits, atol=1e-5)


def test_the_checkpointing_hook_moves_to_the_new_table() -> None:
    lucid.manual_seed(0)
    model = create_model("gpt_lm", **_TINY)
    peft = get_peft_model(model, PromptTuningConfig(num_virtual_tokens=2, task_type="CAUSAL_LM"))
    base = peft.get_base_model()
    peft.prepare_model_for_gradient_checkpointing(base)
    peft.prepare_model_for_gradient_checkpointing(base)  # a second time adds nothing
    hooks = len(base.get_input_embeddings()._forward_hooks)
    table = nn.Embedding(60, 16).requires_grad_(False)
    base.set_input_embeddings(table)
    peft(_ids("cpu", [1, 2, 3]))
    seen: list[bool] = []
    table.register_forward_hook(lambda _m, _a, out: seen.append(out.requires_grad))
    peft(_ids("cpu", [1, 2, 3]))
    assert seen == [True]
    assert len(table._forward_hooks) == hooks + 1  # this test's own
