"""Prompt, prefix and p-tuning on the plain encoder-decoder Transformer (LCD-1303).

The model behaves as Marian does under the reference: prompt rows go in front of the
encoder input and are numbered with it; prefix rows count as decoder positions.
"""

from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import (
    PeftConfig,
    PeftModel,
    PrefixTuningConfig,
    PromptEncoderConfig,
    PromptTuningConfig,
    get_peft_model,
    get_peft_model_state_dict,
)

_VIRTUAL = 3
_METHODS: dict[str, tuple[type[PeftConfig], dict[str, object]]] = {
    "prompt": (PromptTuningConfig, {}),
    "p_tuning": (PromptEncoderConfig, {"encoder_hidden_size": 8}),
    "prefix": (PrefixTuningConfig, {}),
    "projected_prefix": (PrefixTuningConfig, {"prefix_projection": True, "encoder_hidden_size": 8}),
}
_PROMPTS = ("prompt", "p_tuning")


def _model() -> nn.Module:
    lucid.manual_seed(0)
    return create_model(
        "transformer_base_seq2seq",
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=2,
        num_decoder_layers=2,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=16,
    )


def _adapted(method: str, device: str = "cpu", **fields: object) -> PeftModel:
    config_class, own = _METHODS[method]
    config = config_class(  # type: ignore[call-arg]
        task_type="SEQ_2_SEQ_LM", num_virtual_tokens=_VIRTUAL, **own, **fields
    )
    lucid.manual_seed(1)
    return get_peft_model(_model().to(device), config).eval()


def _batch(device: str = "cpu") -> tuple[lucid.Tensor, lucid.Tensor, lucid.Tensor]:
    lucid.manual_seed(2)
    source = lucid.randint(2, 32, (2, 5), device=device)
    target = lucid.randint(2, 32, (2, 4), device=device)
    mask = lucid.tensor([[1] * 5, [1, 1, 1, 0, 0]], device=device)
    return source, target, mask


def _causal(rows: int, keys: int, past: int) -> lucid.Tensor:
    return lucid.tensor(
        [[0.0 if k <= past + q else -1e30 for k in range(keys)] for q in range(rows)]
    )


@pytest.mark.parametrize("method", _METHODS)
def test_rows_go_where_the_reference_puts_them(method: str) -> None:
    """Against the plain stacks, driven by hand with the positions written out."""
    peft = _adapted(method)
    source, target, mask = _batch()
    logits = peft(input_ids=source, decoder_input_ids=target, attention_mask=mask).logits
    lm = peft.base_model.model
    trunk = lm.transformer
    encoder, decoder = trunk.transformer.encoder, trunk.transformer.decoder
    table = trunk.positional_encoding()
    scale = 8**0.5
    weights = get_peft_model_state_dict(peft)["prompt_embeddings"]
    if method in ("p_tuning", "projected_prefix"):  # an encoder makes the rows
        weights = peft.base_model.prompt_encoder["default"].prompts(1, None)[0]
    padding = mask == 0
    words = trunk.src_tok_emb(source) * scale
    targets = trunk.tgt_tok_emb(target) * scale
    with lucid.no_grad(), peft.disable_adapter():  # the stacks alone, no hooks
        if method in _PROMPTS:
            prompt = weights[:_VIRTUAL].unsqueeze(0).expand(2, -1, -1)
            rows = lucid.cat([prompt, words], dim=1) + table[: _VIRTUAL + 5]
            padding = lucid.cat([lucid.zeros((2, _VIRTUAL)).bool(), padding], dim=1)
            memory = encoder(rows, src_key_padding_mask=padding)
            decoded = decoder(
                targets + table[:4],
                memory,
                tgt_mask=_causal(4, 4, 0),
                memory_key_padding_mask=padding,
            )
        else:
            memory = encoder(words + table[:5], src_key_padding_mask=padding)
            planes = weights.reshape(_VIRTUAL, 4, 2, 4).permute(1, 2, 0, 3)
            cache = lucid.utils.cache.EncoderDecoderCache(
                lucid.utils.cache.DynamicCache(), lucid.utils.cache.DynamicCache()
            )
            for layer in range(2):
                block = 2 * layer % 2  # the pair of rows the reference gives this layer
                key, value = (planes[2 * block + i].expand(2, -1, -1, -1) for i in (0, 1))
                cache.update(key, value, layer)
            decoded = decoder(
                targets + table[_VIRTUAL : _VIRTUAL + 4],
                memory,
                tgt_mask=_causal(4, _VIRTUAL + 4, _VIRTUAL),
                memory_key_padding_mask=padding,
                past_key_value=cache,
                use_cache=True,
            )
        wanted = lm.lm_head(decoded)
    assert lucid.allclose(logits, wanted, atol=1e-5)


@pytest.mark.parametrize("method", _METHODS)
@pytest.mark.parametrize("beams", [1, 3])
def test_every_cache_generates_what_no_cache_does(method: str, beams: int) -> None:
    peft = _adapted(method)
    source, _, mask = _batch()
    call = dict(input_ids=source, attention_mask=mask, max_new_tokens=5, num_beams=beams)
    wanted = peft.generate(**call, use_cache=False).tolist()
    for implementation in ("dynamic", "static", "compiled"):
        assert peft.generate(**call, cache_implementation=implementation).tolist() == wanted
    with peft.disable_adapter():
        assert (
            peft.generate(**call).tolist()
            == _model()
            .eval()
            .generate(source, attention_mask=mask, max_new_tokens=5, num_beams=beams)
            .tolist()
        )


@pytest.mark.parametrize("method", _METHODS)
def test_an_adapter_saves_and_loads(method: str, tmp_path: Path) -> None:
    peft = _adapted(method)
    source, target, mask = _batch()
    call = dict(input_ids=source, decoder_input_ids=target, attention_mask=mask)
    wanted = peft(**call).logits
    peft.save_pretrained(tmp_path)
    loaded = PeftModel.from_pretrained(_model(), tmp_path).eval()
    assert lucid.allclose(loaded(**call).logits, wanted)


@pytest.mark.parametrize("method", _METHODS)
def test_the_prompt_alone_trains_beside_a_saved_decoder(method: str) -> None:
    peft = _adapted(method, modules_to_save=["decoder"])
    source, target, mask = _batch()
    peft.train()
    peft(input_ids=source, decoder_input_ids=target, attention_mask=mask).logits.sum().backward()
    trained = {n: p.grad for n, p in peft.named_parameters() if p.requires_grad}
    prompt = [g for n, g in trained.items() if "prompt_encoder" in n]
    assert prompt and all(g is not None and float(g.abs().sum()) > 0.0 for g in prompt)
    assert all("prompt_encoder" in n or "modules_to_save" in n for n in trained)


@pytest.mark.parametrize("method", _METHODS)
def test_prompt_rows_need_positions(method: str) -> None:
    peft = _adapted(method)
    long = lucid.ones((1, 16 - _VIRTUAL + 1)).long()
    short = lucid.ones((1, 2)).long()
    call = {"input_ids": long, "decoder_input_ids": short}
    if method not in _PROMPTS:
        call = {"input_ids": short, "decoder_input_ids": long}
    with pytest.raises(ValueError, match="max_position_embeddings"):
        peft(**call)


@pytest.mark.parametrize("method", ["prompt", "prefix"])
def test_metal(method: str) -> None:
    if not lucid.metal.is_available():
        pytest.skip("needs Metal")
    peft = _adapted(method, "metal")
    source, target, mask = _batch("metal")
    assert peft(input_ids=source, decoder_input_ids=target, attention_mask=mask).logits.shape == (
        2,
        4,
        32,
    )
    call = dict(input_ids=source, attention_mask=mask, max_new_tokens=5, num_beams=3)
    wanted = peft.generate(**call, use_cache=False).tolist()
    assert peft.generate(**call, cache_implementation="compiled").tolist() == wanted
