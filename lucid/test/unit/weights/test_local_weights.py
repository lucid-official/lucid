"""``load_weight_entry`` served from a local file, and unchanged without one (LCD-1243)."""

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


def test_the_named_entry_reads_the_file(tmp_path: Path, downloads: list[tuple[str, str]]) -> None:
    local = _file(tmp_path / "local.safetensors", 2.0)

    with _loading._local_weights(_ENTRY.url, local) as source:
        assert _loaded() == 2.0
        with pytest.raises(RuntimeError, match="OTHER/model.safetensors"):
            _loaded(_OTHER)

    assert source.used
    assert downloads == []


def test_nesting_and_errors_restore_the_outer_source(
    tmp_path: Path, downloads: list[tuple[str, str]]
) -> None:
    outer = _file(tmp_path / "outer.safetensors", 2.0)
    inner = _file(tmp_path / "inner.safetensors", 3.0)

    with _loading._local_weights(_ENTRY.url, outer):
        with pytest.raises(KeyError):
            with _loading._local_weights(_ENTRY.url, inner):
                assert _loaded() == 3.0
                raise KeyError("boom")
        assert _loaded() == 2.0
    assert _loaded() == 1.0
    assert len(downloads) == 1


def test_one_thread_does_not_redirect_another(
    tmp_path: Path, downloads: list[tuple[str, str]]
) -> None:
    local = _file(tmp_path / "local.safetensors", 2.0)
    redirected = threading.Barrier(2, timeout=30)
    seen: dict[str, float] = {}

    def inside() -> None:
        with _loading._local_weights(_ENTRY.url, local):
            redirected.wait()
            seen["inside"] = _loaded()
            redirected.wait()

    def outside() -> None:
        redirected.wait()
        seen["outside"] = _loaded()
        redirected.wait()

    threads = [threading.Thread(target=inside), threading.Thread(target=outside)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert seen == {"inside": 2.0, "outside": 1.0}
