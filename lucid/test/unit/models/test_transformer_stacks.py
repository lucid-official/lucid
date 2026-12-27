"""``TransformerModel`` and its seq2seq wrapper hand out their stacks (LCD-1296)."""

import pytest

import lucid
import lucid.nn as nn
import lucid.peft as peft
from lucid.models import create_model

_TINY: dict[str, object] = dict(
    vocab_size=32,
    hidden_size=8,
    num_hidden_layers=1,
    num_decoder_layers=1,
    num_attention_heads=2,
    intermediate_size=16,
    max_position_embeddings=16,
)


@pytest.mark.parametrize("name", ["transformer_base", "transformer_base_seq2seq"])
def test_stacks_are_handed_out(name: str) -> None:
    model = create_model(name, **_TINY)
    trunk = getattr(model, "transformer", None)
    trunk = model if isinstance(trunk, nn.Transformer) else trunk
    assert model.get_encoder() is trunk.transformer.encoder
    assert model.get_decoder() is trunk.transformer.decoder


def test_an_encoder_only_model_has_no_decoder() -> None:
    model = create_model(
        "transformer_base",
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        encoder_only=True,
    )
    assert isinstance(model.get_encoder(), nn.TransformerEncoder)
    with pytest.raises(RuntimeError, match="encoder-only"):
        model.get_decoder()


@pytest.mark.parametrize("config_class", [peft.PromptTuningConfig, peft.PrefixTuningConfig])
def test_prompt_learning_is_refused_up_front(config_class: type[peft.PeftConfig]) -> None:
    model = create_model("transformer_base_seq2seq", **_TINY)
    config = config_class(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=2)  # type: ignore[call-arg]
    with pytest.raises(NotImplementedError, match="do not take embeddings"):
        peft.get_peft_model(model, config)


@pytest.mark.parametrize("config_class", [peft.PromptTuningConfig, peft.PrefixTuningConfig])
def test_prompt_learning_still_works_on_t5(config_class: type[peft.PeftConfig]) -> None:
    lucid.manual_seed(0)
    model = create_model(
        "t5_small_seq2seq",
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_decoder_layers=1,
        num_attention_heads=2,
        head_dim=4,
        intermediate_size=16,
    )
    config = config_class(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=2)  # type: ignore[call-arg]
    wrapped = peft.get_peft_model(model, config)
    ids = lucid.tensor([[2, 3, 4]]).long()
    wrapped.eval()
    assert wrapped(input_ids=ids, decoder_input_ids=ids).logits.shape == (1, 3, 32)
    assert wrapped.generate(input_ids=ids, max_new_tokens=2).shape[0] == 1
