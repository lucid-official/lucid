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
    with pytest.raises(NotImplementedError, match="encoder-only"):
        model.get_decoder()
    config = peft.PrefixTuningConfig(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=2)
    with pytest.raises(NotImplementedError, match="encoder-only"):
        peft.get_peft_model(model, config)


@pytest.mark.parametrize("config_class", [peft.PromptTuningConfig, peft.PrefixTuningConfig])
def test_prompt_learning_is_refused_up_front(config_class: type[peft.PeftConfig]) -> None:
    model = create_model("transformer_base_seq2seq", **_TINY)
    config = config_class(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=2)  # type: ignore[call-arg]
    with pytest.raises(NotImplementedError, match="does not take embeddings"):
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


def _t5() -> nn.Module:
    lucid.manual_seed(0)
    return create_model(
        "t5_small_seq2seq",
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_decoder_layers=1,
        num_attention_heads=2,
        head_dim=4,
        intermediate_size=16,
    )


@pytest.mark.parametrize("saved", [["encoder"], ["decoder"], ["encoder", "decoder"]], ids="+".join)
@pytest.mark.parametrize("config_class", [peft.PromptTuningConfig, peft.PrefixTuningConfig])
def test_prompt_learning_with_a_saved_stack(
    config_class: type[peft.PeftConfig], saved: list[str]
) -> None:
    config = config_class(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=2, modules_to_save=saved)  # type: ignore[call-arg]
    model = peft.get_peft_model(_t5(), config)
    ids = lucid.tensor([[2, 3, 4]]).long()
    model.train()
    model(input_ids=ids, decoder_input_ids=ids).logits.sum().backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    prompt = [g for n, g in grads.items() if "prompt_encoder" in n]
    assert prompt and all(g is not None and float(g.abs().sum()) > 0.0 for g in prompt)
    assert any(g is not None for n, g in grads.items() if "modules_to_save" in n)

    model.eval()
    with_prompt = model(input_ids=ids, decoder_input_ids=ids).logits
    with model.disable_adapter():
        without = model(input_ids=ids, decoder_input_ids=ids).logits
    assert with_prompt.shape == (1, 3, 32) and not lucid.allclose(with_prompt, without)
    assert model.generate(input_ids=ids, max_new_tokens=2).shape[0] == 1
