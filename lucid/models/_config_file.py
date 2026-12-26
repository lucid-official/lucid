"""The two layouts of ``config.json``, and the one reader of both.

``save_pretrained`` writes the config's fields at the top level, beside ``model_type`` and
``architectures``.  A folder from the ``lucid-dl`` hub nests them under ``"config"``, beside
``architecture`` (a factory's name), ``weights`` (the checkpoint's tag and digest) and labels
and preprocessing.

A hub folder is read as **the factory that publishes its weight tag**: the config is the one
that factory builds for the tag, not the nested values, which are a record written when the
weights were uploaded and may lack a field added since or state one the factory has corrected.
They are used only as a cross-check: a value that would resize a weight means the folder is not
what it says and is refused; any other difference is ignored, and the factory's value holds.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from lucid.nn._shadow import shadow_alloc
from lucid.weights._loading import _local_weights
from lucid.weights._registry import weights_for

if TYPE_CHECKING:
    from lucid.models._base import ModelConfig, PretrainedModel
    from lucid.models._registry import _RegistryEntry
    from lucid.weights._base import WeightsEnum

#: What the hub folder of a registered checkpoint is asked for when nothing names it.
_ADVICE: Final = "Build the model with its factory and pretrained= instead."


def read_document(config_file: Path) -> dict[str, object]:
    """The JSON object ``config_file`` holds.

    Raises
    ------
    FileNotFoundError
        If there is no such file.
    TypeError
        If it holds something other than a JSON object.
    """
    if not config_file.exists():
        raise FileNotFoundError(f"config.json not found in {config_file.parent}")
    with open(config_file, encoding="utf-8") as f:
        document = json.load(f)
    if not isinstance(document, dict):
        raise TypeError(f"{config_file} did not contain a JSON object")
    return document


def is_hub_document(document: Mapping[str, object]) -> bool:
    """Whether ``document`` has the hub's nested layout.

    A file ``save_pretrained`` wrote carries ``architectures``, so one whose config has
    fields of these names is not taken for it.
    """
    return (
        "architectures" not in document
        and isinstance(document.get("config"), Mapping)
        and isinstance(document.get("architecture"), str)
        and isinstance(document.get("model_type"), str)
    )


def require_known_fields(
    values: Mapping[str, object], config_cls: type[ModelConfig], config_file: Path
) -> None:
    """Refuse ``values`` that hold none of ``config_cls``'s fields.

    A config built from them would be the class's defaults: another model than the one the
    file describes, built without an error.

    Parameters
    ----------
    values : Mapping[str, object]
        The keys the file holds where the fields should be.
    config_cls : type[ModelConfig]
        The config they are meant for.
    config_file : pathlib.Path
        Where they were read, for the message.

    Raises
    ------
    ValueError
        Naming the file and the keys it holds.
    """
    if not is_dataclass(config_cls):
        return
    known = {f.name for f in fields(config_cls) if f.init}
    if known and known.isdisjoint(values):
        raise ValueError(
            f"{config_file} holds none of the fields of {config_cls.__name__}; "
            f"found {sorted(values)}"
        )


@dataclass(frozen=True)
class _Published:
    """A registered factory that loads the checkpoint a hub folder holds."""

    name: str
    entry: _RegistryEntry
    weights: WeightsEnum


def _candidates(document: Mapping[str, object], config_file: Path) -> list[_Published]:
    """The factories that publish the folder's checkpoint.

    By the file's ``sha256`` first, which names the checkpoint whatever the file calls the
    architecture (``"CLIP"``); failing that by ``architecture`` (with or without ``_cls``),
    ``model_type`` and the tag.
    """
    from lucid.models._registry import _REGISTRY

    stated = document.get("weights")
    if not isinstance(stated, Mapping):
        raise TypeError(f"{config_file} has no 'weights' block naming a checkpoint. {_ADVICE}")
    architecture = str(document["architecture"])
    model_type = document["model_type"]
    sha256, tag = stated.get("sha256"), str(stated.get("tag"))
    registered = [
        _Published(name, entry, member)
        for name, entry in _REGISTRY.items()
        if (enum := weights_for(name)) is not None
        for member in enum
    ]
    found = [p for p in registered if p.weights.sha256 == sha256]
    if not found:
        found = [
            p
            for p in registered
            if p.name in (architecture, f"{architecture}_cls")
            and p.entry.model_type == model_type
            and p.weights.name.casefold() == tag.casefold()
        ]
    if not found:
        raise ValueError(
            f"{config_file}: no registered factory publishes tag {tag!r} of "
            f"{architecture!r} (model_type {model_type!r}). {_ADVICE}"
        )
    # The factory the file names goes first.
    return sorted(found, key=lambda p: p.name not in (architecture, f"{architecture}_cls"))


def _for_task(found: list[_Published], config_file: Path, task: str) -> list[_Published]:
    """The candidates registered for the task an Auto class requires."""
    fit = [p for p in found if p.entry.task == task]
    if not fit:
        tasks = sorted({p.entry.task for p in found})
        raise ValueError(
            f"{config_file} holds {found[0].name!r}, registered for task "
            f"{', '.join(map(repr, tasks))}, not {task!r} -- use the matching Auto class"
        )
    return fit


def _for_class(
    found: list[_Published], config_file: Path, model_class: type[PretrainedModel]
) -> list[_Published]:
    """The candidates that build ``model_class``, else those of its family.

    Another head of the family is built as published, for the caller to transfer.
    """
    classes = [(p, p.entry.model_class) for p in found if p.entry.model_class is not None]
    exact = [p for p, cls in classes if cls is model_class]
    fit = exact or [p for p, cls in classes if issubclass(cls, model_class)]
    if fit:
        return fit
    wanted = model_class.config_class
    fit = [
        p
        for p, cls in classes
        if wanted is None or (cls.config_class is not None and issubclass(cls.config_class, wanted))
    ]
    if not fit:
        raise TypeError(
            f"{config_file} holds {found[0].name!r} (model_type "
            f"{found[0].entry.model_type!r}), which {model_class.__name__} cannot take"
        )
    return fit


def _run(published: _Published, weights_file: Path | None) -> PretrainedModel:
    """The factory's own ``pretrained=`` path, reading ``weights_file`` for the download.

    With no file, builds the model without storage and loads nothing.
    """
    # A factory with one tag may take only a bool.
    # The registry's protocol declares ``pretrained: bool``; a factory with tags takes a name.
    factory: Callable[..., PretrainedModel] = published.entry.factory
    pretrained = published.weights.name if len(type(published.weights)) > 1 else True
    with _local_weights(published.weights.url, weights_file) as source:
        if weights_file is None:
            with shadow_alloc():
                model = factory(pretrained=pretrained)
        else:
            model = factory(pretrained=pretrained)
    if not source.used:
        raise RuntimeError(f"{published.name} did not load the checkpoint it publishes")
    return model


def _tuples(value: object) -> object:
    """``value`` with JSON's lists as the tuples a config holds."""
    return tuple(map(_tuples, value)) if isinstance(value, (list, tuple)) else value


def _sizes(model: PretrainedModel) -> dict[str, tuple[int, ...]]:
    """The shape of every parameter and buffer, read without touching a value."""
    held = [*model.named_parameters(), *model.named_buffers()]
    return {name: tuple(tensor.shape) for name, tensor in held}


def _cross_check(model: PretrainedModel, stated: Mapping[str, object], config_file: Path) -> None:
    """Refuse a nested config whose values would resize one of ``model``'s weights."""
    from lucid.models._checkpoint import replaced_config

    config = model.config
    require_known_fields(stated, type(config), config_file)
    if not is_dataclass(config):
        return
    differing = {
        f.name: _tuples(stated[f.name])
        for f in fields(config)
        if f.init
        and f.name in stated
        and _tuples(stated[f.name]) != _tuples(getattr(config, f.name))
    }
    if not differing:
        return
    try:
        claimed_config = replaced_config(config, **differing)
        with shadow_alloc():
            claimed = _sizes(type(model)(claimed_config))
    except (TypeError, ValueError):
        return  # the stated values do not make a model: the factory's config stands
    resized = [name for name, shape in _sizes(model).items() if claimed.get(name, shape) != shape]
    if resized:
        raise ValueError(
            f"{config_file}: its config ({', '.join(sorted(differing))}) does not describe "
            f"the checkpoint it names; weights that would differ in size: "
            f"{', '.join(resized[:5])}"
        )


def load_hub(
    document: Mapping[str, object],
    config_file: Path,
    weights_file: Path | None,
    *,
    task: str | None = None,
    model_class: type[PretrainedModel] | None = None,
) -> PretrainedModel:
    """The model a hub folder holds, as its factory builds it for the folder's tag.

    Parameters
    ----------
    document : Mapping[str, object]
        The nested ``config.json``.
    config_file : pathlib.Path
        Where it was read, for messages.
    weights_file : pathlib.Path or None
        The folder's ``model.safetensors``.  ``None`` builds the model without storage, for
        its config alone.
    task : str or None, keyword-only
        The task an Auto class requires.
    model_class : type[PretrainedModel] or None, keyword-only
        The class ``from_pretrained`` was called on, to choose among the factories.

    Returns
    -------
    PretrainedModel
        The factory's model.  It need not be ``model_class``, for another head of the family.

    Raises
    ------
    ValueError
        If no factory publishes the checkpoint, none suits ``task``, or the file's config
        disagrees with it about a weight's size.
    TypeError
        If ``model_class`` is of another family.
    """
    if weights_file is not None and weights_file.suffix != ".safetensors":
        raise ValueError(f"{config_file} is a hub config: it needs model.safetensors beside it")
    fit = _candidates(document, config_file)
    if task is not None:
        fit = _for_task(fit, config_file, task)
    elif model_class is not None:
        fit = _for_class(fit, config_file, model_class)
    refusals: list[ValueError] = []
    for published in fit:
        try:
            model = _run(published, weights_file)
        except ValueError as refusal:  # a factory refuses a tag of its sibling's
            refusals.append(refusal)
            continue
        stated = document["config"]
        if isinstance(stated, Mapping):
            _cross_check(model, stated, config_file)
        return model
    raise refusals[0]
