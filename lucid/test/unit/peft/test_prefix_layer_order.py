"""Which block of a prefix each decoder layer of an encoder-decoder reads (LCD-1322).

New adapters share the blocks out as the reference does (layer ``j`` of ``L`` reads block
``2j mod L``), so a file answers the same on either side.  A file this library saved up to
3.17.0 was trained with block ``j`` in layer ``j``, and keeps that through loads and saves.
The comparison with the reference model itself is in
``lucid/test/parity/models/test_peft_reference_prefix.py``.
"""

import json
import pickle
import struct
import warnings
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import PeftModel, PrefixTuningConfig, get_peft_model
from lucid.serialization import load_safetensors, save_safetensors

_VIRTUAL = 3
_KEY = "lucid_prefix_layer_order"
_SOURCE = lucid.tensor([[5, 6, 7, 8]]).long()
_TARGET = lucid.tensor([[0, 9, 10]]).long()


def _t5(encoder: int, decoder: int) -> nn.Module:
    lucid.manual_seed(0)
    model: nn.Module = create_model(
        "t5_small_seq2seq",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=encoder,
        num_decoder_layers=decoder,
        num_attention_heads=2,
        head_dim=8,
        intermediate_size=32,
    )
    return model.eval()


def _prefixed(encoder: int, decoder: int) -> PeftModel:
    config = PrefixTuningConfig(num_virtual_tokens=_VIRTUAL, task_type="SEQ_2_SEQ_LM")
    peft = get_peft_model(_t5(encoder, decoder), config).eval()
    weight = peft.prompt_encoder["default"].embedding.weight
    with lucid.no_grad():  # large enough that a block read by the wrong layer shows
        weight.copy_(lucid.randn(weight.shape))
    return peft


def _logits(model: nn.Module) -> lucid.Tensor:
    with lucid.no_grad():
        logits: lucid.Tensor = model(input_ids=_SOURCE, decoder_input_ids=_TARGET).logits
    return logits


def _metadata(directory: Path) -> dict[str, str]:
    raw = (directory / "adapter_model.safetensors").read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    held: dict[str, str] = json.loads(raw[8 : 8 + length])["__metadata__"]
    return held


def _as_released(directory: Path) -> None:
    """Make a saved adapter what 3.17.0 wrote: the format tag alone in its metadata."""
    path = str(directory / "adapter_model.safetensors")
    save_safetensors(load_safetensors(path), path, metadata={"format": "pt"})


def _as_reference(directory: Path, *, metadata_first: bool | None) -> None:
    """Make a saved adapter one without a Lucid mapping.

    The metadata goes before the tensors (the reference's writer), or is left out
    (``None``), which names no writer.
    """
    config_path = directory / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["auto_mapping"] = None
    config_path.write_text(json.dumps(config))
    path = directory / "adapter_model.safetensors"
    save_safetensors(load_safetensors(str(path)), str(path))
    raw = path.read_bytes()
    (length,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + length])
    header.pop("__metadata__", None)
    if metadata_first:
        header = {"__metadata__": {"format": "pt"}, **header}
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + raw[8 + length :])


@pytest.mark.parametrize("layers", [1, 2, 3, 4])
def test_decoder_layer_reads_the_reference_s_block(layers: int) -> None:
    peft = _prefixed(layers, layers)
    weight = peft.prompt_encoder["default"].embedding.weight
    blocks = weight.reshape(_VIRTUAL, 2 * layers, 2, 8).permute(1, 0, 2, 3)
    cache = peft.get_prompt(batch_size=1).self_attention_cache
    for layer in range(layers):
        pair = 2 * layer % layers
        held_pair = (cache.key_cache[layer], cache.value_cache[layer])
        for held, block in zip(held_pair, (2 * pair, 2 * pair + 1)):
            assert lucid.equal(held[0].permute(1, 0, 2), blocks[block])


@pytest.mark.parametrize(("encoder", "decoder"), [(3, 2), (2, 3)])
def test_prefix_is_as_deep_as_the_deeper_stack(encoder: int, decoder: int) -> None:
    peft = _prefixed(encoder, decoder)
    assert peft.peft_config["default"].num_layers == 3
    assert _logits(peft).shape == (1, 3, 32)
    args = {"input_ids": _SOURCE, "max_new_tokens": 4}
    dynamic = peft.generate(**args)
    for implementation in ("static", "compiled"):
        assert lucid.equal(peft.generate(**args, cache_implementation=implementation), dynamic)


def test_released_file_keeps_its_answers(tmp_path: Path) -> None:
    trained = _prefixed(3, 3)
    trained.set_prefix_layer_order("per_layer")
    expected = _logits(trained)
    trained.save_pretrained(tmp_path / "old")
    _as_released(tmp_path / "old")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loaded = PeftModel.from_pretrained(_t5(3, 3), tmp_path / "old")
    assert lucid.equal(_logits(loaded), expected)

    loaded.save_pretrained(tmp_path / "again")
    assert _metadata(tmp_path / "again") == {"format": "pt", _KEY: "per_layer"}
    assert lucid.equal(_logits(PeftModel.from_pretrained(_t5(3, 3), tmp_path / "again")), expected)


def test_new_file_says_its_order_and_loads_beside_a_released_one(tmp_path: Path) -> None:
    trained = _prefixed(3, 3)
    expected = _logits(trained)
    trained.save_pretrained(tmp_path / "new")
    assert _metadata(tmp_path / "new") == {"format": "pt", _KEY: "reference"}
    trained.set_prefix_layer_order("per_layer")
    old = _logits(trained)
    assert not lucid.allclose(old, expected)
    trained.save_pretrained(tmp_path / "old")
    _as_released(tmp_path / "old")

    loaded = PeftModel.from_pretrained(_t5(3, 3), tmp_path / "new")
    assert lucid.equal(_logits(loaded), expected)
    loaded.load_adapter(tmp_path / "old", "released")
    assert lucid.equal(_logits(loaded), expected)
    loaded.set_adapter("released")
    assert lucid.equal(_logits(loaded), old)


def test_reference_written_file_takes_the_reference_order(tmp_path: Path) -> None:
    trained = _prefixed(3, 3)
    expected = _logits(trained)
    trained.save_pretrained(tmp_path)
    _as_reference(tmp_path, metadata_first=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        loaded = PeftModel.from_pretrained(_t5(3, 3), tmp_path)
    assert lucid.equal(_logits(loaded), expected)


def test_file_of_an_unknown_writer_warns_and_can_be_set(tmp_path: Path) -> None:
    trained = _prefixed(3, 3)
    expected = _logits(trained)
    trained.set_prefix_layer_order("per_layer")
    old = _logits(trained)
    trained.save_pretrained(tmp_path)
    _as_reference(tmp_path, metadata_first=None)
    with pytest.warns(UserWarning, match="set_prefix_layer_order") as caught:
        loaded = PeftModel.from_pretrained(_t5(3, 3), tmp_path)
    (warned,) = [w for w in caught if "legacy layout" in str(w.message)]
    assert warned.filename == __file__
    assert lucid.equal(_logits(loaded), expected)
    loaded.set_prefix_layer_order("per_layer", adapter_name="default")
    assert lucid.equal(_logits(loaded), old)
    with pytest.warns(UserWarning, match="set_prefix_layer_order") as caught:
        loaded.load_adapter(tmp_path, "again")
    (warned,) = [w for w in caught if "legacy layout" in str(w.message)]
    assert warned.filename == __file__


@pytest.mark.parametrize("fault", ["unknown order", "unnamed writer as an error"])
def test_a_refused_file_leaves_the_model_as_it_was(tmp_path: Path, fault: str) -> None:
    _prefixed(3, 3).save_pretrained(tmp_path)
    path = str(tmp_path / "adapter_model.safetensors")
    expected: type[Exception] = ValueError
    if fault == "unknown order":
        save_safetensors(load_safetensors(path), path, metadata={_KEY: "zigzag"})
    else:
        _as_reference(tmp_path, metadata_first=None)
        expected = UserWarning

    base = _t5(3, 3)
    plain = _logits(base)
    held = _prefixed(3, 3)
    with lucid.no_grad():  # a value the file does not hold, to see it kept
        held.prompt_encoder["default"].embedding.weight.mul_(2.0)
    before = _logits(held)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(expected):
            PeftModel.from_pretrained(base, tmp_path)
        for name in ("new", "default"):
            with pytest.raises(expected):
                held.load_adapter(tmp_path, name)

    assert "peft_config" not in vars(base)
    assert lucid.equal(_logits(base), plain)
    assert list(held.peft_config) == ["default"]
    assert lucid.equal(_logits(held), before)


def test_a_single_stack_of_two_submodules_keeps_block_j(tmp_path: Path) -> None:
    lm = create_model(
        "gpt2_small_lm",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        bos_token_id=None,
        eos_token_id=None,
    )
    config = PrefixTuningConfig(
        num_virtual_tokens=_VIRTUAL, task_type="CAUSAL_LM", num_transformer_submodules=2
    )
    peft = get_peft_model(lm.eval(), config).eval()
    weight = peft.prompt_encoder["default"].embedding.weight
    blocks = weight.reshape(_VIRTUAL, 6, 2, 8).permute(1, 0, 2, 3)
    cache = peft.get_prompt(batch_size=1).self_attention_cache
    for layer in range(3):
        assert lucid.equal(cache.key_cache[layer][0].permute(1, 0, 2), blocks[2 * layer])
    peft.save_pretrained(tmp_path)
    assert _metadata(tmp_path) == {"format": "pt"}


def test_a_model_pickled_by_an_older_release_keeps_its_answers() -> None:
    trained = _prefixed(3, 3)
    trained.set_prefix_layer_order("per_layer")
    old = _logits(trained)
    # What 3.17.0 kept on the two objects: neither attribute.
    del vars(trained.prompt_encoder["default"])["layer_order"]
    del vars(trained.base_model)["_per_prompt"]
    loaded = pickle.loads(pickle.dumps(trained))
    assert lucid.equal(_logits(loaded), old)


def test_layer_order_is_refused_where_it_means_nothing(tmp_path: Path) -> None:
    single = _prefixed(1, 1)
    with pytest.raises(ValueError, match="two or more layers"):
        single.set_prefix_layer_order("per_layer")
    single.save_pretrained(tmp_path)
    assert _metadata(tmp_path) == {"format": "pt"}
    with pytest.raises(ValueError, match="'reference' or 'per_layer'"):
        _prefixed(2, 2).set_prefix_layer_order("legacy")  # type: ignore[arg-type]
