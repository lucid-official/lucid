"""``load_weight_entry`` while a local folder is being loaded, and unchanged otherwise (LCD-1243).

Inside ``_local_weights`` it records the module the entry belongs in and loads nothing; the
folder reader fills that module from its own file.
"""

import threading
from dataclasses import replace
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.weights._loading as _loading
from lucid.utils.transforms import ImageClassification
from lucid.weights import WeightEntry, load_weight_entry

_ENTRY = WeightEntry(
    url="https://example.invalid/repo/resolve/main/TAG/model.safetensors",
    sha256="0" * 64,
    num_classes=2,
    transforms=ImageClassification(crop_size=8, resize_size=8),
    meta={},
)
_OTHER = replace(_ENTRY, url=_ENTRY.url.replace("TAG", "OTHER"))


def _file(path: Path, value: float) -> Path:
    state = {"weight": lucid.full((2, 2), value), "bias": lucid.full((2,), value)}
    lucid.save_safetensors(state, str(path))
    return path


def _loaded(entry: WeightEntry = _ENTRY) -> float:
    model = nn.Linear(2, 2)
    load_weight_entry(model, entry, name="linear")
    return float(model.weight.flatten()[0].item())


@pytest.fixture
def downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    cached = _file(tmp_path / "cached.safetensors", 1.0)

    def download(url: str, sha256: str, *, name: str) -> Path:
        calls.append((url, sha256))
        return cached

    monkeypatch.setattr(_loading, "download", download)
    return calls


def test_without_a_local_file_it_downloads(downloads: list[tuple[str, str]]) -> None:
    assert _loaded() == 1.0
    assert downloads == [(_ENTRY.url, _ENTRY.sha256)]


def test_the_named_entry_is_recorded_not_loaded(downloads: list[tuple[str, str]]) -> None:
    with _loading._local_weights(_ENTRY.url) as source:
        model = nn.Linear(2, 2)
        before = model.weight.flatten().tolist()
        load_weight_entry(model, _ENTRY, name="linear")
        with pytest.raises(RuntimeError, match="OTHER/model.safetensors"):
            _loaded(_OTHER)

    assert [module for module, _ in source.targets] == [model]
    assert model.weight.flatten().tolist() == before
    assert downloads == []


def test_nesting_and_errors_restore_the_outer_source(downloads: list[tuple[str, str]]) -> None:
    with _loading._local_weights(_ENTRY.url) as outer:
        with pytest.raises(KeyError):
            with _loading._local_weights(_ENTRY.url) as inner:
                _loaded()
                raise KeyError("boom")
        _loaded()
    assert _loaded() == 1.0
    assert (len(outer.targets), len(inner.targets), len(downloads)) == (1, 1, 1)


def test_one_thread_does_not_redirect_another(downloads: list[tuple[str, str]]) -> None:
    redirected = threading.Barrier(2, timeout=30)
    seen: dict[str, int] = {}

    def inside() -> None:
        with _loading._local_weights(_ENTRY.url) as source:
            redirected.wait()
            _loaded()
            redirected.wait()
            seen["recorded"] = len(source.targets)

    def outside() -> None:
        redirected.wait()
        seen["downloaded"] = int(_loaded())
        redirected.wait()

    threads = [threading.Thread(target=inside), threading.Thread(target=outside)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert seen == {"recorded": 1, "downloaded": 1}
