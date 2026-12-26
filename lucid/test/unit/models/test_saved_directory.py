"""A saved directory holds one set of weights and beats a registered name (LCD-1245).

``save_pretrained`` wrote the format asked for and left the other file behind, and the reader
prefers ``model.safetensors``: saving ``weights.lucid`` over a SafeTensors save loaded the old
weights without a word.  ``PretrainedModel.from_pretrained`` also took a registered model over an
existing directory of the same name, where the Auto classes did the opposite, and a directory
that did not exist was reported as an unknown model.
"""

import json
import os
import stat
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
from lucid.models import AutoConfig, AutoModelForImageClassification, PretrainedModel, create_model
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


_STEPS = ("stage-config", "replace-weights", "remove-stale", "replace-config")


@pytest.mark.parametrize("safe", [True, False], ids=["to-safetensors", "to-lucid"])
@pytest.mark.parametrize("step", _STEPS)
def test_a_failed_step_never_brings_back_old_weights(
    step: str, safe: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = _model(0)
    old.save_pretrained(str(tmp_path), safe_serialization=not safe)
    new = _model(1)
    replace, remove, dump = os.replace, os.remove, json.dump

    def fail() -> None:
        raise OSError("denied")

    def failing_replace(source: str, target: str) -> None:
        kind = "config" if target.endswith("config.json") else "weights"
        if step == f"replace-{kind}":
            fail()
        replace(source, target)

    def failing_remove(target: str) -> None:
        if step == "remove-stale" and not target.endswith(".tmp"):
            if target.endswith(("model.safetensors", "weights.lucid")):
                # Only the other format's file: the roll-back may remove its own.
                if target.endswith("weights.lucid" if safe else "model.safetensors"):
                    fail()
        remove(target)

    def failing_dump(*args: object, **kwargs: object) -> None:
        if step == "stage-config":
            fail()
        dump(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "replace", failing_replace)
    monkeypatch.setattr(os, "remove", failing_remove)
    monkeypatch.setattr(json, "dump", failing_dump)
    with pytest.raises(OSError, match="denied"):
        new.save_pretrained(str(tmp_path), safe_serialization=safe)
    monkeypatch.undo()

    loaded = _weights(LeNetForImageClassification.from_pretrained(str(tmp_path)))
    installed = step == "replace-config" or (step == "remove-stale" and safe)
    assert loaded == _weights(new if installed else old)
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]


def test_concurrent_saves_into_one_directory_all_succeed(tmp_path: Path) -> None:
    models = [_model(0), _model(1)]
    failures: list[BaseException] = []

    def save(model: PretrainedModel) -> None:
        try:
            for _ in range(40):
                model.save_pretrained(str(tmp_path))
        except OSError as error:
            failures.append(error)

    threads = [threading.Thread(target=save, args=(m,)) for m in models]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    LeNetForImageClassification.from_pretrained(str(tmp_path))


def test_a_users_file_of_the_staging_name_is_left(tmp_path: Path) -> None:
    (tmp_path / ".weights.lucid.tmp").write_text("mine")

    _model(0).save_pretrained(str(tmp_path))

    assert (tmp_path / ".weights.lucid.tmp").read_text() == "mine"


@pytest.mark.parametrize("safe", [True, False], ids=["safetensors", "lucid"])
def test_a_link_stays_a_link_and_modes_are_kept(safe: bool, tmp_path: Path) -> None:
    directory, store = tmp_path / "model", tmp_path / "store"
    store.mkdir()
    name = "model.safetensors" if safe else "weights.lucid"
    _model(0).save_pretrained(str(directory), safe_serialization=safe)
    for file in (name, "config.json"):
        (directory / file).rename(store / file)
        (store / file).chmod(0o600)
        (directory / file).symlink_to(store / file)
    second = _model(1)

    second.save_pretrained(str(directory), safe_serialization=safe)

    for file in (name, "config.json"):
        assert (directory / file).is_symlink()
        assert stat.S_IMODE((store / file).stat().st_mode) == 0o600
    assert _weights(LeNetForImageClassification.from_pretrained(str(directory))) == _weights(second)


@pytest.mark.parametrize("linked", ["written", "stale"])
@pytest.mark.parametrize("safe", [True, False], ids=["safetensors", "lucid"])
def test_a_link_between_the_two_formats_does_not_lose_the_weights(
    linked: str, safe: bool, tmp_path: Path
) -> None:
    written, stale = "weights.lucid", "model.safetensors"
    if safe:
        written, stale = stale, written
    link, target = (written, stale) if linked == "written" else (stale, written)
    (tmp_path / target).write_bytes(b"old")
    (tmp_path / link).symlink_to(target)
    model = _model(1)

    model.save_pretrained(str(tmp_path), safe_serialization=safe)

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["config.json", written])
    loaded = LeNetForImageClassification.from_pretrained(str(tmp_path))
    assert _weights(loaded) == _weights(model)


def test_a_new_file_has_the_mode_an_ordinary_open_gives(tmp_path: Path) -> None:
    (tmp_path / "ordinary").write_bytes(b"")

    _model(0).save_pretrained(str(tmp_path / "model"))

    ordinary = stat.S_IMODE((tmp_path / "ordinary").stat().st_mode)
    assert stat.S_IMODE((tmp_path / "model" / "weights.lucid").stat().st_mode) == ordinary


@pytest.mark.parametrize("load", _LOADERS.values(), ids=_LOADERS)
def test_a_tilde_is_said_not_to_be_expanded(load: Loader) -> None:
    with pytest.raises(ValueError, match="'~' is not expanded"):
        load("~/nowhere")


def test_the_docstring_says_whose_file_a_save_removes() -> None:
    documented = " ".join((PretrainedModel.save_pretrained.__doc__ or "").split())

    assert "removes the other format's weight file" in documented
    assert "whoever wrote it" in documented
