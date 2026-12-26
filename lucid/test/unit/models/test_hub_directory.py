"""A folder downloaded from the hub loads as ``pretrained=`` loads it (LCD-1243).

Its ``config.json`` nests the model's fields under ``"config"``, a layout nothing read: every
field fell back to the class default.  It is read as the factory that publishes its weight tag,
with the folder's weights; the nested values only cross-check.  The dictionaries below are
hosted files cut down to what the reader looks at; nothing here touches the network.
"""

import json
import warnings
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest

import lucid
import lucid.weights._loading as _loading
from lucid.models import (
    AutoConfig,
    AutoModel,
    AutoModelForImageClassification,
    AutoModelForObjectDetection,
    AutoModelForWorldModeling,
    ModelConfig,
    PretrainedModel,
    create_model,
)
from lucid.models.text.bert import BERTForMaskedLM
from lucid.models.vision.resnet import ResNet, ResNetConfig, ResNetForImageClassification

_RESNET_18: dict[str, object] = {
    "library_name": "lucid",
    "architecture": "resnet_18",
    "model_type": "resnet",
    "task": "image-classification",
    "config": {
        "num_classes": 1000,
        "in_channels": 3,
        "block_type": "basic",
        "layers": [2, 2, 2, 2],
        "hidden_sizes": [64, 128, 256, 512],
        "zero_init_residual": False,
    },
    "weights": {
        "tag": "IMAGENET1K_V1",
        "sha256": "bb7eab3083c24be6364e32f1d37844a00c5e500fa48a83a91f750a7621d152cb",
    },
    "id2label": {"0": "tench"},
}

#: The hosted tag is spelt as the game is; the four actions are Breakout's, not the default 18.
_BREAKOUT: dict[str, object] = {
    "library_name": "lucid",
    "architecture": "diamond",
    "model_type": "diamond",
    "task": "world-modeling",
    "config": {"num_actions": 4, "cond_dim": 256, "unet_channels": [64, 64, 64, 64]},
    "weights": {
        "tag": "Breakout",
        "sha256": "aea58ec7ff53cd9aceb4f1758fbf8280952ac15f9c200c6494bdde8c2256e141",
    },
}

#: The file has no ``drop_path_rate``, which the factory sets and the class does not.
_CVT_13: dict[str, object] = {
    "library_name": "lucid",
    "architecture": "cvt_13",
    "model_type": "cvt",
    "task": "image-classification",
    "config": {"num_classes": 1000, "variant": "cvt_13", "dims": [64, 192, 384]},
    "weights": {
        "tag": "IN1K",
        "sha256": "a5e4d23f06c6c910cdb24fc0c350a106856d72ef1cd678863a1c6b380d9fe663",
    },
}

#: The file states six encoder layers; the published checkpoint has none.
_MASKFORMER: dict[str, object] = {
    "library_name": "lucid",
    "architecture": "maskformer_resnet50",
    "model_type": "maskformer",
    "task": "semantic-segmentation",
    "config": {"num_classes": 150, "backbone_block": "bottleneck", "num_encoder_layers": 6},
    "weights": {
        "tag": "ADE20K",
        "sha256": "31f13cd088b9acf2871fc44421fbce7ff2252e9e0670c55c8b2ee58eb7f888e2",
    },
}

#: The name the file uses is no factory's; its digest is what finds one.
_MOBILENET_V1: dict[str, object] = {
    "library_name": "lucid",
    "architecture": "mobilenet_v1",
    "model_type": "mobilenet_v1",
    "task": "image-classification",
    "config": {"num_classes": 1000, "width_mult": 1.0},
    "weights": {
        "tag": "RA4_E3600_R224_IN1K",
        "sha256": "967fd814112842854b83875655502eacb87ed18dd808566eb84e686c058096aa",
    },
}

#: The factory loads this one with both auxiliary heads and switches the input transform on.
_GOOGLENET: dict[str, object] = {
    "library_name": "lucid",
    "architecture": "googlenet",
    "model_type": "googlenet",
    "task": "image-classification",
    "config": {"num_classes": 1000},
    "weights": {"tag": "IMAGENET1K_V1", "sha256": ""},
}

type Loader = Callable[..., PretrainedModel]

_LOADERS: dict[str, Loader] = {
    "PretrainedModel": ResNetForImageClassification.from_pretrained,
    "AutoModel": AutoModelForImageClassification.from_pretrained,
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("a hub folder was loaded from the network")

    monkeypatch.setattr(_loading, "download", refuse)


def _write(directory: Path, document: Mapping[str, object]) -> Path:
    directory.mkdir(exist_ok=True)
    (directory / "config.json").write_text(json.dumps(document))
    return directory


def _changed(document: Mapping[str, object], **fields: object) -> dict[str, object]:
    config = document["config"]
    assert isinstance(config, dict)
    return {**document, "config": {**config, **fields}}


def _equal(model: lucid.nn.Module, state: Mapping[str, lucid.Tensor]) -> bool:
    own = model.state_dict()
    return own.keys() == state.keys() and all(
        bool((own[key] == state[key]).all().item()) for key in own
    )


@pytest.fixture(scope="module")
def resnet_state() -> dict[str, lucid.Tensor]:
    lucid.manual_seed(0)
    return dict(create_model("resnet_18_cls").state_dict())


@pytest.fixture
def resnet_dir(tmp_path: Path, resnet_state: dict[str, lucid.Tensor]) -> Path:
    directory = _write(tmp_path / "resnet", _RESNET_18)
    lucid.save_safetensors(resnet_state, str(directory / "model.safetensors"))
    return directory


@pytest.mark.parametrize("load", _LOADERS.values(), ids=_LOADERS)
def test_both_entry_points_load_the_folder(
    load: Loader, resnet_dir: Path, resnet_state: dict[str, lucid.Tensor]
) -> None:
    model = load(str(resnet_dir))

    assert isinstance(model, ResNetForImageClassification)
    assert model.config == create_model("resnet_18_cls").config
    assert model.name_or_path == str(resnet_dir)
    assert _equal(model, resnet_state)


def test_the_config_readers_give_the_factory_config(resnet_dir: Path) -> None:
    expected = create_model("resnet_18_cls").config

    assert AutoConfig.from_pretrained(str(resnet_dir)) == expected
    assert ResNetConfig.load(str(resnet_dir / "config.json")) == expected
    assert ModelConfig.load(str(resnet_dir / "config.json")) == expected


@pytest.mark.parametrize("load", _LOADERS.values(), ids=_LOADERS)
def test_overrides_apply_to_the_factory_config(
    load: Loader, resnet_dir: Path, resnet_state: dict[str, lucid.Tensor]
) -> None:
    with pytest.raises(RuntimeError, match="differ in shape"):
        load(str(resnet_dir), num_classes=10)
    with pytest.warns(UserWarning, match="classifier.weight"):
        model = load(str(resnet_dir), num_classes=10, ignore_mismatched_sizes=True)
    with pytest.raises(TypeError):
        load(str(resnet_dir), not_a_field=1)

    assert model.config.num_classes == 10
    state = model.state_dict()
    kept = [key for key in resnet_state if not key.startswith("classifier.")]
    assert all(bool((state[key] == resnet_state[key]).all().item()) for key in kept)


@pytest.mark.parametrize(
    "load", [ResNet.from_pretrained, AutoModel.from_pretrained], ids=["class", "auto"]
)
def test_the_backbone_takes_a_classifier_folder(
    load: Loader, resnet_dir: Path, resnet_state: dict[str, lucid.Tensor]
) -> None:
    with pytest.warns(UserWarning, match="were not used: 'classifier.weight'"):
        model = load(str(resnet_dir))

    assert type(model) is ResNet
    state = model.state_dict()
    assert all(bool((state[key] == resnet_state[key]).all().item()) for key in state)


def test_another_task_or_family_is_refused(resnet_dir: Path) -> None:
    with pytest.raises(ValueError, match="'image-classification'.*matching Auto class"):
        AutoModelForObjectDetection.from_pretrained(str(resnet_dir))
    with pytest.raises(TypeError, match="BERTForMaskedLM cannot take"):
        BERTForMaskedLM.from_pretrained(str(resnet_dir))


def test_a_value_that_would_resize_a_weight_is_refused(resnet_dir: Path) -> None:
    _write(resnet_dir, _changed(_RESNET_18, num_classes=10))
    with pytest.raises(ValueError, match=r"num_classes.*classifier\.weight"):
        ResNetForImageClassification.from_pretrained(str(resnet_dir))


def test_a_value_that_resizes_nothing_is_ignored_with_one_warning(resnet_dir: Path) -> None:
    _write(resnet_dir, _changed(_RESNET_18, dropout=0.5, a_field_since_removed=1))

    with pytest.warns(UserWarning, match=r"dropout is 0\.5 in the file, 0\.0 is used") as caught:
        config = AutoConfig.from_pretrained(str(resnet_dir))

    assert config == create_model("resnet_18_cls").config
    assert len(caught) == 1 and "keyword argument" in str(caught[0].message)


@pytest.mark.parametrize(
    "bad",
    [
        {"dropout": 5.0},
        {"layers": None},
        {"layers": "x"},
        {"layers": [2, 2]},
        {"in_channels": 0},
        {"block_type": "bogus"},
    ],
    ids=str,
)
def test_an_unbuildable_value_is_named_and_hides_no_resize(
    bad: dict[str, object], resnet_dir: Path
) -> None:
    (field,) = bad
    _write(resnet_dir, _changed(_RESNET_18, **bad))
    with pytest.warns(UserWarning, match=f"No model can be built with the file's {field}"):
        AutoConfig.from_pretrained(str(resnet_dir))

    _write(resnet_dir, _changed(_RESNET_18, num_classes=10, **bad))
    with pytest.raises(ValueError, match=r"num_classes.*classifier\.weight"):
        AutoConfig.from_pretrained(str(resnet_dir))


def test_fields_that_are_only_absent_say_nothing(resnet_dir: Path) -> None:
    _write(resnet_dir, {**_RESNET_18, "config": {"num_classes": 1000}})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        AutoConfig.from_pretrained(str(resnet_dir))


def _head_of_ten(directory: Path, state: Mapping[str, lucid.Tensor]) -> dict[str, lucid.Tensor]:
    ten = {
        **state,
        "classifier.weight": lucid.full((10, 512), 0.5),
        "classifier.bias": lucid.full((10,), 0.25),
    }
    lucid.save_safetensors(ten, str(directory / "model.safetensors"))
    return ten


@pytest.mark.parametrize("load", _LOADERS.values(), ids=_LOADERS)
def test_a_replaced_head_loads_at_its_size(
    load: Loader, resnet_dir: Path, resnet_state: dict[str, lucid.Tensor]
) -> None:
    ten = _head_of_ten(resnet_dir, resnet_state)

    model = load(str(resnet_dir), num_classes=10)

    assert _equal(model, ten)
    with pytest.raises(RuntimeError, match="differ in shape"):
        load(str(resnet_dir))
    with pytest.warns(UserWarning, match="classifier.weight"):
        kept = load(str(resnet_dir), ignore_mismatched_sizes=True)
    assert kept.config.num_classes == 1000


@pytest.mark.parametrize("load", _LOADERS.values(), ids=_LOADERS)
def test_strict_false_applies_to_a_hub_folder(
    load: Loader, resnet_dir: Path, resnet_state: dict[str, lucid.Tensor]
) -> None:
    changed = {k: v for k, v in resnet_state.items() if k != "classifier.bias"}
    changed["extra.weight"] = lucid.zeros(1)
    lucid.save_safetensors(changed, str(resnet_dir / "model.safetensors"))

    with pytest.raises(RuntimeError, match="extra.weight"):
        load(str(resnet_dir))
    model = load(str(resnet_dir), strict=False)

    state = model.state_dict()
    assert bool((state["classifier.weight"] == resnet_state["classifier.weight"]).all().item())


def test_an_empty_directory_of_a_model_name_says_it_shadows_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "resnet_18").mkdir()
    monkeypatch.chdir(tmp_path)
    for load in (ResNetForImageClassification.from_pretrained, AutoConfig.from_pretrained):
        with pytest.raises(FileNotFoundError, match="shadows the registered model 'resnet_18'"):
            load("resnet_18")


@pytest.mark.parametrize(
    ("document", "field", "value"),
    [(_CVT_13, "drop_path_rate", 0.1), (_MASKFORMER, "num_encoder_layers", 0)],
    ids=["field-the-file-lacks", "value-the-factory-corrected"],
)
def test_the_factory_value_holds(
    document: dict[str, object], field: str, value: object, tmp_path: Path
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the six-layer file also says what it differs in
        config = AutoConfig.from_pretrained(str(_write(tmp_path, document)))

    assert getattr(config, field) == value


def test_the_digest_finds_a_factory_the_name_does_not(tmp_path: Path) -> None:
    config = AutoConfig.from_pretrained(str(_write(tmp_path, _MOBILENET_V1)))

    assert config == create_model("mobilenet_cls").config


def test_a_checkpoint_kept_in_a_submodule(tmp_path: Path) -> None:
    lucid.manual_seed(0)
    agent = create_model("diamond", num_actions=4)
    lucid.save_safetensors(agent.state_dict(), str(tmp_path / "model.safetensors"))
    _write(tmp_path, _BREAKOUT)

    world = AutoModelForWorldModeling.from_pretrained(str(tmp_path))
    bare = AutoModel.from_pretrained(str(tmp_path))

    assert world.config.num_actions == 4
    assert _equal(world.diamond, agent.state_dict())
    assert type(bare) is type(agent)
    assert _equal(bare, agent.state_dict())


def test_an_override_can_turn_a_head_off(tmp_path: Path) -> None:
    lucid.manual_seed(0)
    full = create_model("googlenet_cls")
    lucid.save_safetensors(full.state_dict(), str(tmp_path / "model.safetensors"))
    _write(tmp_path, _GOOGLENET)

    model = AutoModelForImageClassification.from_pretrained(str(tmp_path), aux_logits=False)

    state = full.state_dict()
    assert model.config.transform_input and not model.config.aux_logits
    assert _equal(model, {k: v for k, v in state.items() if not k.startswith("aux")})


def test_an_unpublished_checkpoint_says_what_to_do(tmp_path: Path) -> None:
    document = {**_RESNET_18, "architecture": "resnet_20", "weights": {"tag": "X", "sha256": "0"}}
    with pytest.raises(ValueError, match="no registered factory.*pretrained="):
        AutoConfig.from_pretrained(str(_write(tmp_path, document)))


def test_a_hub_folder_needs_its_safetensors(tmp_path: Path) -> None:
    _write(tmp_path, _RESNET_18)
    (tmp_path / "weights.lucid").write_bytes(b"")
    with pytest.raises(ValueError, match="needs model.safetensors"):
        ResNetForImageClassification.from_pretrained(str(tmp_path))


_UNREADABLE: dict[str, object] = {"model_type": "resnet", "settings": {"layers": [2, 2, 2, 2]}}


@pytest.mark.parametrize(
    "load",
    [
        lambda path: ResNetForImageClassification.from_pretrained(path),
        lambda path: AutoModelForImageClassification.from_pretrained(path),
        lambda path: AutoConfig.from_pretrained(path),
        lambda path: ResNetConfig.load(f"{path}/config.json"),
    ],
    ids=["PretrainedModel", "AutoModel", "AutoConfig", "ModelConfig.load"],
)
def test_an_unreadable_layout_is_not_a_default_model(
    load: Callable[[str], object], tmp_path: Path
) -> None:
    _write(tmp_path, _UNREADABLE)
    (tmp_path / "model.safetensors").write_bytes(b"")
    with pytest.raises(ValueError, match="config.json holds none of the fields.*settings"):
        load(str(tmp_path))


def test_from_dict_does_not_take_a_hub_document() -> None:
    with pytest.raises(ValueError, match=r"ResNetConfig\.load"):
        ResNetConfig.from_dict(dict(_RESNET_18))


def test_a_saved_file_is_never_read_as_a_hub_file(tmp_path: Path) -> None:
    document = {
        **ResNetConfig(num_classes=7).to_dict(),
        "architectures": ["ResNetForImageClassification"],
        "architecture": "resnet_18",
        "config": {},
    }
    _write(tmp_path, document)
    with pytest.warns(UserWarning, match="unrecognised"):
        assert ResNetConfig.load(str(tmp_path / "config.json")).num_classes == 7
