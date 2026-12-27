"""Every zoo config refuses a float or a ``bool`` in an integer field (LCD-1277).

The check is the one :class:`~lucid.models.ModelConfig` runs on construction, so
this sweeps every config class rather than naming fields: a config added later
is held to it without anyone listing it.
"""

import dataclasses
import json
import pickle
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, get_args, get_origin, get_type_hints

import numpy as np
import pytest

import lucid
import lucid.models  # noqa: F401  (imports every family, so every config subclass exists)
from lucid.models import create_model
from lucid.models._base import ModelConfig
from lucid.models._utils._config_types import check_field_types
from lucid.models.vision.crossvit import CrossViTConfig
from lucid.models.vision.cspnet import CSPNetConfig
from lucid.models.vision.resnet import ResNetConfig
from lucid.models.vision.vit import ViTConfig

if TYPE_CHECKING:
    from decimal import Decimal


def _config_classes() -> list[type[ModelConfig]]:
    found: dict[str, type[ModelConfig]] = {}
    queue: list[type[ModelConfig]] = [ModelConfig]
    while queue:
        for sub in queue.pop().__subclasses__():
            queue.append(sub)
            if sub.__module__.startswith("lucid.models.") and dataclasses.is_dataclass(sub):
                found[sub.__qualname__] = sub
    return [found[name] for name in sorted(found)]


def _atoms(annotation: object) -> set[object]:
    inner = get_args(annotation)
    return set().union(*(_atoms(a) for a in inner)) if inner else {annotation}


@pytest.mark.parametrize("config_class", _config_classes(), ids=lambda c: c.__name__)
def test_no_integer_field_takes_a_float_or_a_bool(config_class: type[ModelConfig]) -> None:
    hints = get_type_hints(config_class)
    for field in dataclasses.fields(config_class):
        atoms = _atoms(hints[field.name])
        if not field.init or int not in atoms or not atoms <= {int, type(None), Ellipsis}:
            continue
        for value in (8.5, 8.0, True, (8.5,), (True,), ((8.5,),)):
            with pytest.raises(TypeError, match=rf"{field.name}(\[0\])* must be an integer"):
                config_class(**{field.name: value})


def test_positional_arguments_and_replace_are_checked_too() -> None:
    order = [f.name for f in dataclasses.fields(ResNetConfig) if f.init]
    defaults = [getattr(ResNetConfig(), name) for name in order[: order.index("in_channels")]]
    with pytest.raises(TypeError, match="in_channels must be an integer, got 3.5"):
        ResNetConfig(*defaults, 3.5)
    with pytest.raises(TypeError, match=r"hidden_sizes\[0\]"):
        dataclasses.replace(ResNetConfig(), hidden_sizes=(8.5, 16, 32, 64))


def test_lists_and_integer_like_values_are_still_taken() -> None:
    class Index:
        def __index__(self) -> int:
            return 3

    check_field_types(ResNetConfig, (), {"layers": [1, 1, 1, 1], "in_channels": Index()})
    assert ViTConfig(image_size=32, patch_size=16).image_size == 32
    config = ResNetConfig(num_classes=3)
    assert pickle.loads(pickle.dumps(config)) == config


def test_a_class_that_is_no_dataclass_is_left_alone() -> None:
    check_field_types(object, (), {"anything": 8.5})


@dataclasses.dataclass(frozen=True)
class _TypeCheckingNames(ModelConfig):
    note: Decimal | None = None
    notes: tuple[Decimal, ...] = ()
    width: int = 8


@dataclasses.dataclass(frozen=True)
class _WithInitVar(ModelConfig):
    scale: dataclasses.InitVar[float] = 1.0
    width: int = 8


@dataclasses.dataclass(frozen=True, init=False)
class _OwnInit(ModelConfig):
    width: int = 8

    def __init__(self, scale: float, width: int = 8) -> None:
        object.__setattr__(self, "width", width)


def test_a_name_imported_for_type_checking_alone_is_allowed() -> None:
    assert _TypeCheckingNames(width=3).width == 3
    with pytest.raises(TypeError, match="width must be an integer"):
        _TypeCheckingNames(width=3.5)  # type: ignore[arg-type]


@pytest.mark.parametrize("config_class", [_WithInitVar, _OwnInit])
def test_positions_are_those_of_the_constructor(config_class: type[ModelConfig]) -> None:
    assert config_class(2.5, 3).width == 3  # type: ignore[call-arg, attr-defined]
    with pytest.raises(TypeError, match="width must be an integer, got 3.5"):
        config_class(2.5, 3.5)  # type: ignore[call-arg]


def test_another_librarys_numbers_are_read_as_what_they_are() -> None:
    assert ViTConfig(image_size=np.int64(32), patch_size=16).image_size == 32  # type: ignore[arg-type]
    for value in (np.bool_(True), np.float32(8.0)):
        with pytest.raises(TypeError, match="patch_size must be an integer"):
            ViTConfig(patch_size=value)


def _is_tuple_only(annotation: object) -> bool:
    members = get_args(annotation) if get_origin(annotation) is UnionType else (annotation,)
    kept = [m for m in members if m is not type(None)]
    return bool(kept) and all(get_origin(m) is tuple for m in kept)


@pytest.mark.parametrize("config_class", _config_classes(), ids=lambda c: c.__name__)
def test_no_tuple_field_takes_a_single_value(config_class: type[ModelConfig]) -> None:
    hints = get_type_hints(config_class)
    for field in dataclasses.fields(config_class):
        if not field.init or not _is_tuple_only(hints[field.name]):
            continue
        for value in (12, "12"):
            with pytest.raises(TypeError, match=rf"{field.name} must be a sequence"):
                config_class(**{field.name: value})


def test_a_bare_string_is_not_read_as_a_tuple_of_characters() -> None:
    with pytest.raises(TypeError, match="block_type must be a sequence, got 'dark'"):
        CSPNetConfig(block_type="dark")  # type: ignore[arg-type]


def test_a_nested_tuple_field_names_the_entry() -> None:
    with pytest.raises(TypeError, match=r"depths\[1\] must be a sequence, got 2"):
        CrossViTConfig(depths=((1, 1, 0), 2))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [lucid.tensor(2.7), lucid.tensor(2.0), lucid.tensor(True), np.array(2.7), np.array(True), 2j],
    ids=["float", "whole-float", "bool", "array", "bool-array", "complex"],
)
def test_a_tensor_or_other_number_is_no_integer(value: object) -> None:
    with pytest.raises(TypeError, match="num_classes must be an integer"):
        ResNetConfig(num_classes=value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"layers\[0\] must be an integer"):
        ResNetConfig(layers=(value, 1, 1, 1))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [lucid.tensor(3), lucid.tensor(3, dtype=lucid.int8), np.array(3), np.int64(3)],
    ids=["tensor", "int8", "array", "numpy"],
)
def test_an_integer_tensor_or_array_is_taken_as_before(value: object) -> None:
    assert ResNetConfig(num_classes=value).num_classes == 3  # type: ignore[arg-type]
    assert ResNetConfig(layers=(value, 1, 1, 1)).layers[0] == 3  # type: ignore[arg-type]
    assert ResNetConfig(layers=[value, 1, 1, 1]).layers[0] == 3  # type: ignore[arg-type]


def test_a_1d_integer_tensor_is_taken_for_a_tuple_field() -> None:
    config = ResNetConfig(layers=lucid.tensor([3, 4, 6, 3]))  # type: ignore[arg-type]
    assert [int(n) for n in config.layers] == [3, 4, 6, 3]


def test_reset_classifier_reads_a_0d_integer_tensor() -> None:
    model = create_model(
        "resnet_18_cls",
        layers=(1, 1, 1, 1),
        hidden_sizes=(8, 16, 32, 64),
        stem_channels=8,
    )
    model.reset_classifier(lucid.tensor(3))
    assert model.config.num_classes == 3 and type(model.config.num_classes) is int


@pytest.mark.parametrize("config_class", _config_classes(), ids=lambda c: c.__name__)
def test_a_string_in_an_integer_field_names_the_field(
    config_class: type[ModelConfig],
) -> None:
    hints = get_type_hints(config_class)
    for field in dataclasses.fields(config_class):
        atoms = _atoms(hints[field.name])
        if not field.init or int not in atoms or not atoms <= {int, type(None), Ellipsis}:
            continue
        kind = "(an integer|a sequence)"  # a field may take one or several
        with pytest.raises(TypeError, match=rf"{field.name} must be {kind}, got '3'"):
            config_class(**{field.name: "3"})
        with pytest.raises(TypeError, match=rf"{field.name}\[0\] must be an integer"):
            config_class(**{field.name: ("3",)})


@pytest.mark.parametrize(
    "value",
    [lucid.tensor(3), np.int64(3), np.array(3, dtype=np.int32)],
    ids=["tensor", "numpy-scalar", "numpy-0d"],
)
def test_to_dict_writes_plain_integers(value: object) -> None:
    config = ResNetConfig(num_classes=value, layers=[value, 1, 1, 1])  # type: ignore[arg-type]
    written = config.to_dict()
    assert type(written["num_classes"]) is int and written["num_classes"] == 3
    assert [type(n) for n in written["layers"]] == [int] * 4  # type: ignore[attr-defined]
    assert json.loads(json.dumps(written))["layers"] == [3, 1, 1, 1]


@pytest.mark.parametrize(
    "value",
    [lucid.tensor([3, 1, 1, 1]), np.array([3, 1, 1, 1])],
    ids=["tensor", "numpy"],
)
def test_to_dict_writes_a_1d_integer_array_as_a_list(value: object) -> None:
    written = ResNetConfig(layers=value).to_dict()["layers"]  # type: ignore[arg-type]
    assert [type(n) for n in written] == [int] * 4  # type: ignore[attr-defined]
    assert list(written) == [3, 1, 1, 1]  # type: ignore[call-overload]


def test_a_model_built_from_tensor_sizes_saves_and_loads(tmp_path: Path) -> None:
    model = create_model(
        "resnet_18_cls",
        num_classes=lucid.tensor(3),
        layers=(1, 1, 1, 1),
        hidden_sizes=(8, 16, 32, 64),
    )
    model.save_pretrained(str(tmp_path))
    loaded = type(model).from_pretrained(str(tmp_path))
    assert loaded.config.num_classes == 3 and type(loaded.config.num_classes) is int
