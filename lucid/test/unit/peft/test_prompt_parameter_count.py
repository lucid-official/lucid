"""``PeftModel.num_parameters`` counts what sits on the wrapper, such as a prompt encoder."""

import pytest

import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import (
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptLearningConfig,
    PromptTuningConfig,
    get_peft_model,
)


def _bert() -> nn.Module:
    return create_model(
        "bert_base_cls",
        vocab_size=60,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
    )


@pytest.mark.parametrize(
    "config_type", [PromptTuningConfig, PromptEncoderConfig, PrefixTuningConfig]
)
def test_the_prompt_encoder_is_counted(config_type: type[PromptLearningConfig]) -> None:
    peft = get_peft_model(_bert(), config_type(num_virtual_tokens=5, task_type="SEQ_CLS"))
    total = sum(p.numel() for p in peft.parameters())
    trainable = sum(p.numel() for p in peft.parameters() if p.requires_grad)
    assert any("prompt_encoder" in name for name, _ in peft.named_parameters())
    assert peft.num_parameters() == total
    assert peft.num_parameters(only_trainable=True) == trainable
    assert peft.get_nb_trainable_parameters() == (trainable, total)


def test_the_printed_share_counts_the_prompt_encoder(capsys: pytest.CaptureFixture[str]) -> None:
    peft = get_peft_model(_bert(), PromptTuningConfig(num_virtual_tokens=5, task_type="SEQ_CLS"))
    peft.print_trainable_parameters()
    assert f"all params: {peft.num_parameters():,d}" in capsys.readouterr().out
