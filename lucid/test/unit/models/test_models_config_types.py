"""Every zoo config refuses a float or a ``bool`` in an integer field (LCD-1277).

The check is the one :class:`~lucid.models.ModelConfig` runs on construction, so
this sweeps every config class rather than naming fields: a config added later
is held to it without anyone listing it.
"""

import dataclasses
import pickle
from typing import TYPE_CHECKING, get_args, get_type_hints

import numpy as np
import pytest

import lucid.models  # noqa: F401  (imports every family, so every config subclass exists)
from lucid.models._base import ModelConfig
from lucid.models._utils._config_types import check_integer_fields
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

    check_integer_fields(ResNetConfig, (), {"layers": [1, 1, 1, 1], "in_channels": Index()})
    assert ViTConfig(image_size=32, patch_size=16).image_size == 32
    config = ResNetConfig(num_classes=3)
    assert pickle.loads(pickle.dumps(config)) == config


def test_a_class_that_is_no_dataclass_is_left_alone() -> None:
    check_integer_fields(object, (), {"anything": 8.5})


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
