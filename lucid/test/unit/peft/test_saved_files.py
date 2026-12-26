"""Adapter files written before this release load to the outputs they were saved with.

``_adapter_files`` holds them: written by Lucid 3.16.4, and one by release
0.21.2 of the reference adapter library, each with its base model's weights and
what it computed.
"""

import json
import warnings
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, get_peft_model
from lucid.serialization import load_safetensors

_FILES = Path(__file__).parent / "_adapter_files"


class _Attending(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(8, 2, batch_first=True)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.attn(x, x, x, need_weights=False)[0]


class _Classifying(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Linear(4, 4)
        self.pre_classifier = nn.Linear(4, 4)
        self.classifier = nn.Linear(4, 2)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.classifier(self.pre_classifier(self.enc(x)))


def _opened(name: str, make: Callable[[], nn.Module]) -> tuple[nn.Module, lucid.Tensor, Path]:
    """The base model saved beside the files of ``name``, its input, and the directory."""
    directory = _FILES / name
    net = make()
    net.load_state_dict(load_safetensors(str(directory / "base.st")))
    x = lucid.tensor(json.loads((directory / "io.json").read_text())["x"])
    return net, x, directory


def _wanted(directory: Path) -> lucid.Tensor:
    return lucid.tensor(json.loads((directory / "io.json").read_text())["y"])


@pytest.mark.parametrize("name", ["attention_versioned", "attention_unversioned"])
def test_an_attention_adapter_of_3_16_4_computes_what_it_did(name: str) -> None:
    net, x, directory = _opened(name, _Attending)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        peft = PeftModel.from_pretrained(net, directory, strict_adapter_check="error")
    assert lucid.allclose(peft(x), _wanted(directory), atol=1e-5)


def test_a_reference_attention_adapter_computes_what_it_did_there() -> None:
    net, x, directory = _opened("attention_reference_0_21_2", _Attending)
    with pytest.warns(UserWarning, match="saved with PEFT < 0.22.0"):
        peft = PeftModel.from_pretrained(net, directory, strict_adapter_check="error")
    assert lucid.allclose(peft(x), _wanted(directory), atol=1e-5)


@pytest.mark.parametrize("name", ["seq_enc", "seq_pre", "seq_both", "seq_all_linear"])
def test_a_classification_adapter_of_3_16_4_gets_no_head_its_file_lacks(name: str) -> None:
    net, x, directory = _opened(name, _Classifying)
    peft = PeftModel.from_pretrained(net, directory, strict_adapter_check="error")
    assert peft.peft_config["default"].modules_to_save == ["classifier"]
    assert lucid.allclose(peft(x), _wanted(directory), atol=1e-5)


def test_load_adapter_adds_no_head_the_file_lacks() -> None:
    net, x, directory = _opened("seq_enc", _Classifying)
    config = LoraConfig(r=2, target_modules=["enc"], task_type="SEQ_CLS")
    peft = get_peft_model(net, config)
    peft.load_adapter(directory, "old", strict_adapter_check="error")
    assert peft.peft_config["old"].modules_to_save == ["classifier"]


def _stacked() -> nn.Module:
    """The same model with its first head in an ``nn.Sequential``."""
    lucid.manual_seed(0)
    net = _Classifying()
    net.pre_classifier = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    return net


@pytest.mark.parametrize(
    ("targets", "held"),
    [(["enc"], ["classifier", "pre_classifier"]), (["enc", "pre_classifier.1"], ["classifier"])],
)
def test_a_stacked_head_stays_saved_after_a_load(
    targets: list[str], held: list[str], tmp_path: Path
) -> None:
    """A trained head is in the file as a whole, a targeted one only as its adapter."""
    config = LoraConfig(r=2, target_modules=targets, task_type="SEQ_CLS")
    first = get_peft_model(
        _stacked(), LoraConfig(r=2, target_modules=targets, modules_to_save=held)
    )
    first.save_pretrained(tmp_path)
    loaded = PeftModel.from_pretrained(_stacked(), tmp_path, config=config)
    assert sorted(loaded.peft_config["default"].modules_to_save or []) == held
