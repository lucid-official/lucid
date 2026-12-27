"""A registered name takes an override that turns a part of the model off (LCD-1292).

The published weights were made with every part, so a config that removes one
(``aux_logits=False``, ``with_agent=False``) must leave that part's weights out, as
``pretrained=`` and a hub folder do.  A mismatch the config did not ask for is still
refused.  Nothing here touches the network: the published files are saved from a model
built here.
"""

import json
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.weights._loading as _loading
from lucid.models import (
    AutoModelForImageClassification,
    PretrainedModel,
    create_model,
    register_model,
)
from lucid.models._checkpoint import load_state_dict_checked, replaced_config
from lucid.models._registry import _REGISTRY
from lucid.models.generative.diamond import DIAMONDConfig, DIAMONDModel
from lucid.models.vision.googlenet import GoogLeNetForImageClassification

_DIAMOND: str = "diamond_probe_published"
_TINY_DIAMOND = DIAMONDConfig(
    num_actions=3,
    unet_channels=(8, 8),
    unet_layers=(1, 1),
    cond_dim=16,
    reward_channels=(8, 8),
    reward_layers=(1, 1),
    reward_cond_dim=8,
    reward_lstm_dim=8,
    actor_channels=(8, 8),
    actor_layers=(1, 1),
    actor_lstm_dim=8,
    upsampler_channels=(8, 8),
    upsampler_layers=(1, 1),
    upsampling_factor=2,
)


@pytest.fixture(scope="module")
def googlenet_weights(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("googlenet") / "model.safetensors"
    lucid.manual_seed(0)
    lucid.save_safetensors(create_model("googlenet_cls").state_dict(), str(path))
    return path


@pytest.fixture
def googlenet_published(monkeypatch: pytest.MonkeyPatch, googlenet_weights: Path) -> Path:
    monkeypatch.setattr(_loading, "download", lambda *_a, **_k: googlenet_weights)
    return googlenet_weights


@dataclass(frozen=True)
class _Source:
    """One published checkpoint, reachable by registry name, hub folder and local folder."""

    name: str
    cls: type[PretrainedModel]
    factory: str
    build: dict[str, object]
    tag: str
    stated: dict[str, object]  # the hub file's record of the config
    override: dict[str, object]
    gone: tuple[str, ...]


_SOURCES = [
    _Source(
        "googlenet_cls",
        GoogLeNetForImageClassification,
        "googlenet",
        {},
        "IMAGENET1K_V1",
        {"num_classes": 1000},
        {"aux_logits": False},
        ("aux1.", "aux2."),
    ),
    _Source(
        "diamond",
        DIAMONDModel,
        "diamond",
        {"num_actions": 4},
        "Breakout",
        {"num_actions": 4},
        {"with_agent": False},
        ("reward_end.", "actor_critic."),
    ),
]


@pytest.fixture(scope="module", params=_SOURCES, ids=lambda s: s.name)
def source(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[_Source, dict[str, Path]]]:
    case: _Source = request.param
    root = tmp_path_factory.mktemp(case.name)
    lucid.manual_seed(0)
    model = create_model(case.name, **case.build)
    hub, local = root / "hub", root / "local"
    model.save_pretrained(str(local), safe_serialization=True)
    hub.mkdir()
    document = {
        "library_name": "lucid",
        "architecture": case.factory,
        "model_type": case.factory,
        "config": case.stated,
        "weights": {"tag": case.tag, "sha256": ""},
    }
    (hub / "config.json").write_text(json.dumps(document))
    lucid.save_safetensors(model.state_dict(), str(hub / "model.safetensors"))
    yield case, {"hub": hub, "local": local}


@pytest.mark.parametrize("path", ["name", "hub", "local"])
def test_a_part_turned_off_takes_no_weights_from_any_source(
    source: tuple[_Source, dict[str, Path]], path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    case, folders = source
    weights = folders["hub"] / "model.safetensors"
    monkeypatch.setattr(_loading, "download", lambda *_a, **_k: weights)
    where = case.name if path == "name" else str(folders[path])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is reported as unused or fresh
        model = case.cls.from_pretrained(where, **case.override)
    published = lucid.load_safetensors(str(weights))
    own = model.state_dict()
    assert set(own) == {k for k in published if not k.startswith(case.gone)}
    assert set(own) < set(published)
    assert all(bool((own[k] == published[k]).all().item()) for k in own)
    if path != "local":  # what ``pretrained=`` sets for the tag holds beside the override
        tagged = create_model(case.name, pretrained=True).config
        assert model.config == replaced_config(tagged, **case.override)


def test_the_auto_class_takes_the_override_too(googlenet_published: Path) -> None:
    model = AutoModelForImageClassification.from_pretrained("googlenet_cls", aux_logits=False)
    assert not any(k.startswith("aux") for k in model.state_dict())


def test_a_replaced_head_is_still_refused(googlenet_published: Path) -> None:
    with pytest.raises(RuntimeError, match="differ in shape"):
        GoogLeNetForImageClassification.from_pretrained(
            "googlenet_cls", aux_logits=False, num_classes=10
        )


@pytest.fixture
def diamond_published() -> Iterator[PretrainedModel]:
    """A tiny DIAMOND registered as a factory that publishes its own weights."""
    lucid.manual_seed(0)
    published = DIAMONDModel(_TINY_DIAMOND)

    @register_model(
        task="base", family="diamond", model_type="diamond", model_class=DIAMONDModel
    )
    def diamond_probe_published(
        pretrained: bool = False, **overrides: object
    ) -> PretrainedModel:
        fields = {**_TINY_DIAMOND.__dict__, **overrides}
        model = DIAMONDModel(DIAMONDConfig(**fields))  # type: ignore[arg-type]
        if pretrained:
            model.load_state_dict(published.state_dict())
        return model

    try:
        yield published
    finally:
        _REGISTRY.pop(_DIAMOND, None)


@pytest.mark.parametrize(
    "overrides, gone",
    [
        ({"upsampler_channels": None, "upsampler_layers": None}, ("upsampler.",)),
    ],
    ids=["upsampler"],
)
def test_a_part_left_unbuilt_takes_no_weights(
    diamond_published: PretrainedModel,
    overrides: dict[str, object],
    gone: tuple[str, ...],
) -> None:
    model = DIAMONDModel.from_pretrained(_DIAMOND, **overrides)
    published = diamond_published.state_dict()
    own = model.state_dict()
    assert set(own) == {k for k in published if not k.startswith(gone)}
    assert set(own) < set(published)
    assert all(bool((own[k] == published[k]).all().item()) for k in own)


class _Head(nn.Module):
    def __init__(self, aux: str) -> None:
        super().__init__()
        self.body = nn.Linear(2, 2)
        if aux == "built":
            self.aux: nn.Module | None = nn.Linear(2, 2)
        elif aux == "identity":
            self.aux = nn.Identity()
        elif aux == "none":
            self.aux = None
        else:
            self.renamed = nn.Linear(2, 2)


@pytest.mark.parametrize("aux", ["identity", "none"])
def test_only_a_declared_absence_is_left_out(aux: str) -> None:
    published = _Head("built")
    model = _Head(aux)
    load_state_dict_checked(
        model,
        published.state_dict(),
        strict=True,
        ignore_mismatched_sizes=False,
        source="probe",
        published=published,
    )
    assert bool((model.body.weight == published.body.weight).all().item())


def test_a_renamed_layer_is_not_taken_for_an_absent_one() -> None:
    published = _Head("built")
    with pytest.raises(RuntimeError, match="not in the checkpoint.*renamed.*match nothing.*aux"):
        load_state_dict_checked(
            _Head("renamed"),
            published.state_dict(),
            strict=True,
            ignore_mismatched_sizes=False,
            source="probe",
            published=published,
        )
