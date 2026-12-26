"""A checkpoint of another family is refused by naming both ``model_type``s (LCD-1277)."""

import dataclasses
import json
from pathlib import Path
from typing import ClassVar

import pytest

from lucid.models import AutoModel, AutoModelForImageClassification, create_model
from lucid.models._base import ModelConfig
from lucid.models._config_file import require_known_fields
from lucid.models._registry import _REGISTRY
from lucid.models.text.bert import BERTConfig
from lucid.models.vision.lenet import LeNetConfig, LeNetForImageClassification
from lucid.models.vision.resnet import ResNetConfig, ResNetForImageClassification
from lucid.models.vision.vit import ViTConfig, ViTForImageClassification


def _families() -> dict[str, type[ModelConfig]]:
    """One config class per registered ``model_type``."""
    found = {
        entry.model_type: entry.model_class.config_class
        for entry in _REGISTRY.values()
        if entry.model_class is not None and entry.model_class.config_class is not None
    }
    return dict(sorted(found.items()))


_FAMILIES = _families()


@pytest.mark.parametrize("saved", list(_FAMILIES))
def test_every_other_family_refuses_the_document(saved: str) -> None:
    document = _FAMILIES[saved]().to_dict()
    for other, config_class in _FAMILIES.items():
        if other == saved:
            require_known_fields(document, config_class, Path("config.json"))
            continue
        with pytest.raises(TypeError) as refused:
            require_known_fields(document, config_class, Path("config.json"))
        assert repr(saved) in str(refused.value)
        assert repr(other) in str(refused.value)


@pytest.fixture
def lenet_dir(tmp_path: Path) -> Path:
    create_model("lenet_5_cls").save_pretrained(str(tmp_path))
    return tmp_path


@pytest.mark.parametrize("target", [ResNetForImageClassification, ViTForImageClassification])
def test_from_pretrained_names_both_model_types(
    lenet_dir: Path, target: type[ResNetForImageClassification]
) -> None:
    with pytest.raises(TypeError) as refused:
        target.from_pretrained(str(lenet_dir))
    assert "'lenet'" in str(refused.value)
    assert repr(target.config_class.model_type) in str(refused.value)


@pytest.mark.parametrize("config_class", [ResNetConfig, ViTConfig, BERTConfig])
def test_a_config_file_of_another_family_is_refused(
    lenet_dir: Path, config_class: type[ModelConfig]
) -> None:
    with pytest.raises(TypeError, match="'lenet'"):
        config_class.load(str(lenet_dir / "config.json"))


def test_auto_classes_and_the_own_family_still_load(lenet_dir: Path) -> None:
    assert type(AutoModelForImageClassification.from_pretrained(str(lenet_dir))) is (
        LeNetForImageClassification
    )
    with pytest.warns(UserWarning, match="classifier"):
        AutoModel.from_pretrained(str(lenet_dir))
    LeNetForImageClassification.from_pretrained(str(lenet_dir))


def test_a_folder_without_model_type_still_loads(lenet_dir: Path) -> None:
    config_file = lenet_dir / "config.json"
    document = json.loads(config_file.read_text())
    del document["model_type"]
    config_file.write_text(json.dumps(document))
    LeNetForImageClassification.from_pretrained(str(lenet_dir))


@dataclasses.dataclass(frozen=True)
class _ExtendedLeNetConfig(LeNetConfig):
    model_type: ClassVar[str] = "lcd1277_extended_lenet"


class _ExtendedLeNet(LeNetForImageClassification):
    config_class: ClassVar[type[LeNetConfig]] = _ExtendedLeNetConfig


def test_a_config_that_extends_a_family_reads_its_folders_both_ways(
    lenet_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    _ExtendedLeNet.from_pretrained(str(lenet_dir))
    extended = tmp_path_factory.mktemp("extended")
    _ExtendedLeNet(_ExtendedLeNetConfig()).save_pretrained(str(extended))
    LeNetForImageClassification.from_pretrained(str(extended))


@pytest.mark.parametrize(("name", "former"), [("mobilenet", "mobilenet_v1"), ("yolo", "yolo_v1")])
def test_a_config_saved_under_a_former_name_still_loads(
    name: str, former: str, tmp_path: Path
) -> None:
    """3.9.0 renamed two families; ``AutoModel`` never knew the old names, the classes did."""
    config, path = _FAMILIES[name](), tmp_path / "config.json"
    path.write_text(json.dumps({**config.to_dict(), "model_type": former}))
    assert type(config).load(path) == config
    with pytest.raises(TypeError, match=former):
        LeNetConfig.load(path)
