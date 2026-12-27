"""A prefix on an encoder-decoder gives the reference's outputs, layer order included (LCD-1322).

A tiny model of the reference's library and the zoo's T5 get the same weights.  The
reference's adapter library is not needed: the prefix is put into the reference model's
cache by the tensor steps that library takes from its stored rows.  Run with ``-m parity``.
"""

from types import ModuleType
from typing import Any

import numpy as np
import pytest

import lucid
from lucid.models import create_model
from lucid.peft import PrefixTuningConfig, get_peft_model
from lucid.peft._convert import t5_reference_name

pytestmark = pytest.mark.parity

_VIRTUAL, _HEADS, _HEAD_DIM = 3, 2, 8
_SOURCE = np.array([[5, 6, 7, 8]])
_TARGET = np.array([[0, 9, 10]])


def _reference_cache(ref: ModuleType, transformers: Any, rows: np.ndarray, layers: int) -> Any:
    """The cache the reference's adapter library builds for an encoder-decoder from ``rows``."""
    planes = ref.from_numpy(rows).view(1, _VIRTUAL, layers * 2, _HEADS, _HEAD_DIM)
    planes = ref.cat([planes, planes], dim=2)
    per_layer = planes.permute([2, 0, 3, 1, 4]).split(4)
    cache = transformers.EncoderDecoderCache(
        transformers.DynamicCache([(layer[0], layer[1]) for layer in per_layer]),
        transformers.DynamicCache(),
    )
    return cache


@pytest.mark.parametrize(("encoder", "decoder"), [(1, 1), (2, 2), (3, 3), (4, 4), (3, 2), (2, 3)])
def test_prefix_gives_the_reference_s_outputs(ref: ModuleType, encoder: int, decoder: int) -> None:
    transformers = pytest.importorskip("transformers")
    ref.manual_seed(0)
    source = transformers.T5ForConditionalGeneration(
        transformers.T5Config(
            vocab_size=32,
            d_model=_HEADS * _HEAD_DIM,
            d_kv=_HEAD_DIM,
            d_ff=32,
            num_layers=encoder,
            num_decoder_layers=decoder,
            num_heads=_HEADS,
            dropout_rate=0.0,
            tie_word_embeddings=True,
            pad_token_id=0,
            decoder_start_token_id=0,
            eos_token_id=1,
        )
    ).eval()
    zoo = create_model(
        "t5_small_seq2seq",
        vocab_size=32,
        hidden_size=_HEADS * _HEAD_DIM,
        num_hidden_layers=encoder,
        num_decoder_layers=decoder,
        num_attention_heads=_HEADS,
        head_dim=_HEAD_DIM,
        intermediate_size=32,
    ).eval()
    state = {}
    for key, value in source.state_dict().items():
        if not key.endswith(".embed_tokens.weight"):  # aliases of the shared table
            state[t5_reference_name(key, trunked=True)] = lucid.tensor(value.numpy())
    zoo.load_state_dict(state)
    config = PrefixTuningConfig(num_virtual_tokens=_VIRTUAL, task_type="SEQ_2_SEQ_LM")
    peft = get_peft_model(zoo, config).eval()
    weight = peft.prompt_encoder["default"].embedding.weight
    with lucid.no_grad():
        weight.copy_(lucid.randn(weight.shape))

    layers = max(encoder, decoder)
    rows = np.array(weight.numpy())
    with lucid.no_grad():
        ours = peft(
            input_ids=lucid.tensor(_SOURCE).long(), decoder_input_ids=lucid.tensor(_TARGET).long()
        ).logits.numpy()
    with ref.no_grad():
        theirs = source(
            input_ids=ref.from_numpy(_SOURCE),
            decoder_input_ids=ref.from_numpy(_TARGET),
            past_key_values=_reference_cache(ref, transformers, rows, layers),
        ).logits.numpy()
    np.testing.assert_allclose(ours, theirs, atol=2e-5)
