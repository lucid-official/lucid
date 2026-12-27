"""``TransformerModel`` and its seq2seq wrapper hand out their stacks (LCD-1296)."""

import pytest

import lucid
import lucid.nn as nn
import lucid.peft as peft
from lucid.models import create_model
from lucid.utils.cache import DynamicCache, EncoderDecoderCache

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


class _Plain(nn.Module):
    """An encoder-decoder with no stacks of its own to hand out."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(32, 8)
        self.transformer = nn.Transformer(8, 2, 1, 1, 16, batch_first=True)

    def forward(self, input_ids: lucid.Tensor, decoder_input_ids: lucid.Tensor) -> lucid.Tensor:
        return self.transformer(self.embedding(input_ids), self.embedding(decoder_input_ids))


@pytest.mark.parametrize("config_class", [peft.PromptTuningConfig, peft.PrefixTuningConfig])
def test_a_plain_encoder_decoder_is_refused(config_class: type[peft.PeftConfig]) -> None:
    config = config_class(  # type: ignore[call-arg]
        task_type="SEQ_2_SEQ_LM",
        num_virtual_tokens=2,
        token_dim=8,
        num_layers=1,
        num_attention_heads=2,
    )
    with pytest.raises(NotImplementedError, match="inputs_embeds.*cache"):
        peft.get_peft_model(_Plain(), config)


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


def test_several_tokens_after_a_cached_prefix_stay_causal() -> None:
    lucid.manual_seed(0)
    model = create_model("transformer_base_seq2seq", **_TINY).eval()
    trunk = model.transformer
    source = lucid.tensor([[2, 3, 4]]).long()
    target = lucid.tensor([[5, 6, 7, 8]]).long()
    memory = trunk.encode(source)
    whole = trunk.decode(target, memory)
    cache = EncoderDecoderCache(DynamicCache(), DynamicCache())
    head = trunk.decode(target[:, :2], memory, past_key_value=cache, use_cache=True)
    tail = trunk.decode(target[:, 2:], memory, past_key_value=cache, use_cache=True)
    assert lucid.allclose(lucid.cat([head, tail], dim=1), whole, atol=1e-5)


def test_a_stack_is_called_as_its_nn_parent_is() -> None:
    """``src`` / ``tgt`` by name or position, and the parent's masks; no positions are added."""
    lucid.manual_seed(0)
    model = create_model("transformer_base", **_TINY).eval()
    encoder, decoder = model.get_encoder(), model.get_decoder()
    rows, target = lucid.randn(2, 5, 8), lucid.randn(2, 3, 8)
    ignored = lucid.tensor([[0, 0, 0, 0, 1], [0, 0, 0, 0, 0]]).bool()
    memory = encoder(src=rows, src_key_padding_mask=ignored)
    assert bool((memory == nn.TransformerEncoder.forward(encoder, rows, None, ignored)).all())
    assert bool((memory == encoder(rows, None, ignored)).all())
    out = decoder(tgt=target, memory=memory, memory_key_padding_mask=ignored)
    assert bool((out == decoder(target, memory, None, None, None, ignored)).all())


@pytest.mark.parametrize("extra", ["attention_mask", "embeddings", "cache"])
def test_a_stack_refuses_a_mix_of_the_two_calls(extra: str) -> None:
    """The trunk's arguments beside the parent's were ignored without a word."""
    model = create_model("transformer_base", **_TINY).eval()
    rows = lucid.randn(1, 3, 8)
    given = {
        "attention_mask": lucid.ones(1, 3),
        "embeddings": rows,
        "cache": EncoderDecoderCache(DynamicCache(), DynamicCache()),
    }
    with pytest.raises(TypeError, match="input rows as its lucid.nn class does"):
        model.get_decoder()(rows, rows, **{extra: given[extra]})
    if extra != "cache":
        with pytest.raises(TypeError, match="input rows as its lucid.nn class does"):
            model.get_encoder()(rows, **{extra: given[extra]})


@pytest.mark.parametrize("config_class", [peft.PromptTuningConfig, peft.PrefixTuningConfig])
def test_a_stack_called_by_itself_does_not_drop_the_prompt(
    config_class: type[peft.PeftConfig],
) -> None:
    config = config_class(task_type="SEQ_2_SEQ_LM", num_virtual_tokens=2)  # type: ignore[call-arg]
    model = create_model("transformer_base_seq2seq", **_TINY)
    wrapped = peft.get_peft_model(model, config).eval()
    rows = lucid.randn(1, 3, 8)
    stack, args = model.get_encoder(), (rows,)
    if config_class is peft.PrefixTuningConfig:
        stack, args = model.get_decoder(), (rows, rows)
    with pytest.raises(NotImplementedError, match="called by itself"):
        stack(*args)
    with wrapped.disable_adapter():
        assert stack(*args).shape == (1, 3, 8)
