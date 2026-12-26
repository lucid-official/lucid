"""A saved directory holds one set of weights and beats a registered name (LCD-1245).

``save_pretrained`` wrote the format asked for and left the other file behind, and the reader
prefers ``model.safetensors``: saving ``weights.lucid`` over a SafeTensors save loaded the old
weights without a word.  ``PretrainedModel.from_pretrained`` also took a registered model over an
existing directory of the same name, where the Auto classes did the opposite, and a directory
that did not exist was reported as an unknown model.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
from lucid.models import (
    AutoConfig,
    AutoModelForImageClassification,
    PretrainedModel,
    create_model,
)
from lucid.models.vision.lenet import LeNetForImageClassification

type Loader = Callable[[str], object]

_LOADERS: dict[str, Loader] = {
    "PretrainedModel": LeNetForImageClassification.from_pretrained,
    "AutoModel": AutoModelForImageClassification.from_pretrained,
}


def _model(seed: int) -> PretrainedModel:
    lucid.manual_seed(seed)
    return create_model("lenet_5_cls")


def _weights(model: PretrainedModel) -> dict[str, list[float]]:
    return {key: value.flatten().tolist() for key, value in model.state_dict().items()}


@pytest.mark.parametrize("first", [True, False], ids=["from-safetensors", "from-lucid"])
def test_a_second_save_is_what_loads(first: bool, tmp_path: Path) -> None:
    _model(0).save_pretrained(str(tmp_path), safe_serialization=first)
    (tmp_path / "notes.txt").write_text("kept")
    second = _model(1)
    second.save_pretrained(str(tmp_path), safe_serialization=not first)

    loaded = LeNetForImageClassification.from_pretrained(str(tmp_path))

    assert _weights(loaded) == _weights(second)
    written = "weights.lucid" if first else "model.safetensors"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["config.json", "notes.txt", written]
    )


@pytest.mark.parametrize("safe", [True, False], ids=["safetensors", "lucid"])
def test_an_interrupted_save_keeps_the_weights_it_had(
    safe: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _model(0)
    first.save_pretrained(str(tmp_path), safe_serialization=not safe)
    config = (tmp_path / "config.json").read_text()

    def fail(_state: object, path: str, **_kwargs: object) -> None:
        Path(path).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(lucid, "save_safetensors" if safe else "save", fail)
    with pytest.raises(OSError, match="disk full"):
        _model(1).save_pretrained(str(tmp_path), safe_serialization=safe)
    monkeypatch.undo()

    kept = "weights.lucid" if safe else "model.safetensors"
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["config.json", kept])
    assert (tmp_path / "config.json").read_text() == config
    assert _weights(LeNetForImageClassification.from_pretrained(str(tmp_path))) == _weights(first)


@pytest.mark.parametrize("load", _LOADERS.values(), ids=_LOADERS)
def test_a_directory_beats_a_registered_name(
    load: Loader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saved = _model(0)
    saved.save_pretrained(str(tmp_path / "lenet_5_cls"))
    monkeypatch.chdir(tmp_path)

    loaded = load("lenet_5_cls")

    assert isinstance(loaded, PretrainedModel)
    assert _weights(loaded) == _weights(saved)
    assert loaded.name_or_path == "lenet_5_cls"


@pytest.mark.parametrize(
    "load", [*_LOADERS.values(), AutoConfig.from_pretrained], ids=[*_LOADERS, "AutoConfig"]
)
def test_a_missing_directory_is_not_called_an_unknown_model(load: Loader, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not an existing directory") as caught:
        load(str(tmp_path / "nowhere"))
    assert "Unknown model" not in str(caught.value)


@pytest.mark.parametrize(
    "load", [*_LOADERS.values(), AutoConfig.from_pretrained], ids=[*_LOADERS, "AutoConfig"]
)
def test_an_unknown_name_is_still_an_unknown_model(load: Loader) -> None:
    with pytest.raises(ValueError, match="Unknown model 'lenet_55_cls'. Did you mean"):
        load("lenet_55_cls")
