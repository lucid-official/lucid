"""The release an adapter file records, and what it means for ``MultiheadAttention`` factors."""

import json
import warnings
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, get_peft_model
from lucid.serialization import load_safetensors, save_safetensors
from lucid.test.unit.peft._parity import adapter_library

_OUTPUT_B = "base_model.model.attn.base_layer.out_proj.lora_B.weight"


class _Attending(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.attn(x, x, x, need_weights=False)[0]


def _base(seed: int = 0) -> _Attending:
    lucid.manual_seed(seed)
    return _Attending()


def _config() -> LoraConfig:
    return LoraConfig(r=2, target_modules=["attn"], init_lora_weights=False)


def _as_the_reference_writes(path: Path) -> None:
    """Move ``__metadata__`` to the front of the header, where the reference's writer puts it."""
    data = path.read_bytes()
    end = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:end])
    moved = {"__metadata__": header.pop("__metadata__"), **header}
    text = json.dumps(moved, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(len(text).to_bytes(8, "little") + text + data[end:])


def _saved(
    directory: Path, version: str | None, *, by_reference: bool = True
) -> tuple[lucid.Tensor, lucid.Tensor]:
    """An adapter saved to ``directory`` as recording ``version``: an input and the output.

    ``by_reference`` lays the weight file out as the reference's writer does.
    """
    peft = get_peft_model(_base(), _config())
    x = lucid.randn(2, 3, 8)
    output = peft.eval()(x)
    peft.save_pretrained(directory)
    path = directory / "adapter_config.json"
    fields = json.loads(path.read_text())
    if version is None:
        del fields["peft_version"]
    else:
        fields["peft_version"] = version
    if by_reference:
        fields["auto_mapping"] = None
        _as_the_reference_writes(directory / "adapter_model.safetensors")
    path.write_text(json.dumps(fields))
    return x, output


def _output_b(peft: PeftModel) -> lucid.Tensor:
    return peft.base_model.model.attn.out_proj_lora_B["default"].weight


def _written_b(directory: Path) -> lucid.Tensor:
    return load_safetensors(str(directory / "adapter_model.safetensors"))[_OUTPUT_B]


def test_every_saved_adapter_records_the_parity_release(tmp_path: Path) -> None:
    config = LoraConfig(r=2, target_modules=["0"], peft_version="0.17.0")
    get_peft_model(nn.Sequential(nn.Linear(4, 4)), config).save_pretrained(tmp_path)
    fields = json.loads((tmp_path / "adapter_config.json").read_text())
    assert fields["peft_version"] == "0.22.0"


@pytest.mark.parametrize("version", ["0.22.0", "0.21.2.dev0", "0.22.0.dev0@abc"])
def test_a_file_whose_factors_apply_once_loads_as_written(tmp_path: Path, version: str) -> None:
    x, output = _saved(tmp_path, version)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = PeftModel.from_pretrained(_base(), tmp_path)
    assert lucid.allclose(loaded(x), output, atol=1e-5)
    assert lucid.allclose(_output_b(loaded), _written_b(tmp_path))


@pytest.mark.parametrize("version", ["0.18.0", "0.21.2", "0.21.0.dev0"])
def test_an_older_files_output_factors_are_doubled(tmp_path: Path, version: str) -> None:
    x, _ = _saved(tmp_path, version)
    with pytest.warns(UserWarning, match="saved with PEFT < 0.22.0"):
        loaded = PeftModel.from_pretrained(_base(), tmp_path)
    assert lucid.allclose(_output_b(loaded), _written_b(tmp_path) * 2)
    again = tmp_path / "again"
    loaded.save_pretrained(again)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        twice = PeftModel.from_pretrained(_base(), again)
    assert lucid.allclose(twice(x), loaded.eval()(x), atol=1e-5)


def test_load_adapter_doubles_into_an_adapter_the_model_holds(tmp_path: Path) -> None:
    _saved(tmp_path, "0.21.2")
    peft = get_peft_model(_base(), _config())
    with pytest.warns(UserWarning, match="saved with PEFT < 0.22.0"):
        peft.load_adapter(tmp_path, "default")
    assert lucid.allclose(_output_b(peft), _written_b(tmp_path) * 2)


def test_a_reference_file_that_records_no_release_is_doubled(tmp_path: Path) -> None:
    _saved(tmp_path, None)
    with pytest.warns(UserWarning, match="saved with PEFT < 0.22.0"):
        loaded = PeftModel.from_pretrained(_base(), tmp_path)
    assert lucid.allclose(_output_b(loaded), _written_b(tmp_path) * 2)


@pytest.mark.parametrize("version", ["0.18.0", None])
def test_a_file_this_library_wrote_is_never_doubled(tmp_path: Path, version: str | None) -> None:
    x, output = _saved(tmp_path, version, by_reference=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = PeftModel.from_pretrained(_base(), tmp_path)
    assert lucid.allclose(loaded(x), output, atol=1e-5)


def test_a_file_that_does_not_say_who_wrote_it_is_refused(tmp_path: Path) -> None:
    _saved(tmp_path, "0.21.2", by_reference=False)
    weights = tmp_path / "adapter_model.safetensors"
    save_safetensors(load_safetensors(str(weights)), str(weights))
    fields = json.loads((tmp_path / "adapter_config.json").read_text())
    fields["auto_mapping"] = None
    (tmp_path / "adapter_config.json").write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="which library wrote it.*by 2"):
        PeftModel.from_pretrained(_base(), tmp_path)


def test_a_version_that_is_not_a_number_is_refused(tmp_path: Path) -> None:
    _saved(tmp_path, "latest")
    with pytest.raises(ValueError, match="not a version number"):
        PeftModel.from_pretrained(_base(), tmp_path)


@pytest.mark.parity
@pytest.mark.parametrize("version", ["0.22.0", "0.21.2"])
def test_the_reference_loads_a_saved_attention_adapter_and_computes_the_same(
    tmp_path: Path, ref: object, version: str
) -> None:
    library = adapter_library()
    x, _ = _saved(tmp_path, version)
    base = _base()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = PeftModel.from_pretrained(base, tmp_path)(x)

    theirs_base = ref.nn.Module()
    theirs_base.attn = ref.nn.MultiheadAttention(8, 2, batch_first=True)
    state = _base().attn
    with ref.no_grad():
        for name in ("in_proj_weight", "in_proj_bias"):
            getattr(theirs_base.attn, name).copy_(ref.tensor(getattr(state, name).numpy()))
        theirs_base.attn.out_proj.weight.copy_(ref.tensor(state.out_proj_weight.numpy()))
        theirs_base.attn.out_proj.bias.copy_(ref.tensor(state.out_proj_bias.numpy()))
    theirs_base.forward = lambda x: theirs_base.attn(x, x, x, need_weights=False)[0]
    theirs = library.PeftModel.from_pretrained(theirs_base, str(tmp_path)).eval()
    with ref.no_grad():
        output = theirs(ref.tensor(x.numpy()))
    assert lucid.allclose(ours, lucid.tensor(output.numpy()), atol=1e-5)
