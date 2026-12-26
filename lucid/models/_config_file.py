"""The two layouts of ``config.json``, and the one reader of both.

``save_pretrained`` writes the config's fields at the top level, beside ``model_type`` and
``architectures``.  A folder from the ``lucid-dl`` hub nests them under ``"config"``, beside
``architecture`` (a factory's name), ``weights`` (the checkpoint's tag and digest) and labels
and preprocessing.

A hub folder is read as **the factory that publishes its weight tag**: the config is the one
that factory builds for the tag, not the nested values, which are a record written when the
weights were uploaded and may lack a field added since or state one the factory has corrected.
They are used only as a cross-check: a value that would resize a weight means the folder is not
what it says and is refused; any other difference is ignored with one ``UserWarning``, and the
factory's value holds.
"""

import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import lucid.nn as nn
from lucid.nn._shadow import shadow_alloc
from lucid.weights._loading import _local_weights
from lucid.weights._registry import weights_for

if TYPE_CHECKING:
    from lucid.nn import Module
    from lucid.models._base import ModelConfig, PretrainedModel
    from lucid.models._registry import _RegistryEntry
    from lucid._tensor.tensor import Tensor
    from lucid.weights._base import WeightsEnum

#: What the hub folder of a registered checkpoint is asked for when nothing names it.
_ADVICE: Final = "Build the model with its factory and pretrained= instead."


def missing_config(directory: Path) -> FileNotFoundError:
    """The error for a directory without ``config.json``.

    A directory wins over a registered name, so one that happens to be spelt like a model is
    said to shadow it.

    Parameters
    ----------
    directory : pathlib.Path
        The directory that was taken for a checkpoint.

    Returns
    -------
    FileNotFoundError
        To raise.
    """
    from lucid.models._registry import is_model

    message = f"config.json not found in {directory}"
    if is_model(str(directory)):
        message += f"; this directory shadows the registered model {str(directory)!r}"
    return FileNotFoundError(message)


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
        raise missing_config(config_file.parent)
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


def _family_types(config_cls: type[ModelConfig]) -> set[str]:
    """The ``model_type`` of ``config_cls``, of the configs it extends and of those extending it.

    With the names they had in earlier releases.
    """
    related: list[type] = list(config_cls.__mro__)
    queue: list[type] = [config_cls]
    while queue:
        found = queue.pop().__subclasses__()
        related += found
        queue += found
    names = {getattr(c, "model_type", "base") for c in related}
    return names.union(*(getattr(c, "_former_model_types", ()) for c in related)) - {"base"}


def require_known_fields(
    values: Mapping[str, object], config_cls: type[ModelConfig], config_file: Path
) -> None:
    """Refuse ``values`` of another family, or holding none of ``config_cls``'s fields.

    A file that names a ``model_type`` is read only by that family's configs (or one
    that extends them); one without the key is judged by its fields alone.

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
    TypeError
        Naming both ``model_type``s, when the file is another family's.
    ValueError
        Naming the file and the keys it holds.
    """
    if not is_dataclass(config_cls):
        return
    saved, own = values.get("model_type"), _family_types(config_cls)
    if isinstance(saved, str) and own and saved not in own:
        raise TypeError(
            f"{config_file} holds a model_type {saved!r} checkpoint; {config_cls.__name__} "
            f"reads model_type {getattr(config_cls, 'model_type', 'base')!r}"
        )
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


def published_tasks(document: Mapping[str, object], config_file: Path) -> set[str]:
    """The tasks the factories publishing a hub folder's checkpoint are registered for."""
    return {p.entry.task for p in _candidates(document, config_file)}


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
            f"{found[0].entry.model_type!r}), which {model_class.__name__} cannot take: "
            f"it reads model_type {getattr(wanted, 'model_type', None)!r}"
        )
    return fit


def _run(
    published: _Published, *, shadow: bool
) -> tuple[PretrainedModel, list[tuple[Module, Mapping[str, str]]]]:
    """The factory's own ``pretrained=`` path, with the load recorded rather than done.

    Returns the model and the modules its checkpoint belongs in.  ``shadow`` builds the
    model without storage.
    """
    # The registry's protocol declares ``pretrained: bool``; a factory with tags takes a name.
    factory: Callable[..., PretrainedModel] = published.entry.factory
    pretrained = published.weights.name if len(type(published.weights)) > 1 else True
    with _local_weights(published.weights.url) as source:
        if shadow:
            with shadow_alloc():
                model = factory(pretrained=pretrained)
        else:
            model = factory(pretrained=pretrained)
    if not source.targets:
        raise RuntimeError(f"{published.name} did not load the checkpoint it publishes")
    return model, source.targets


def _tuples(value: object) -> object:
    """``value`` with JSON's lists as the tuples a config holds."""
    return tuple(map(_tuples, value)) if isinstance(value, (list, tuple)) else value


def _sizes(model: PretrainedModel) -> dict[str, tuple[int, ...]]:
    """The shape of every parameter and buffer, read without touching a value."""
    held = [*model.named_parameters(), *model.named_buffers()]
    return {name: tuple(tensor.shape) for name, tensor in held}


def _resized(model: PretrainedModel, changes: Mapping[str, object]) -> list[str] | None:
    """The weights of ``model`` that ``changes`` to its config would make another size.

    ``None`` when the changed config makes no model.
    """
    from lucid.models._checkpoint import replaced_config

    try:
        config = replaced_config(model.config, **changes)
        with shadow_alloc():
            claimed = _sizes(type(model)(config))
    except (TypeError, ValueError, LookupError, ArithmeticError, RuntimeError):
        return None
    return [name for name, shape in _sizes(model).items() if claimed.get(name, shape) != shape]


def _trials(
    model: PretrainedModel, differing: Mapping[str, object]
) -> tuple[list[tuple[Sequence[str], list[str]]], list[str]]:
    """Try each differing field alone and together, so a bad value cannot hide another.

    Returns the ``(fields, resized weights)`` that resize, and the fields that make no model.
    """
    alone = {name: _resized(model, {name: value}) for name, value in differing.items()}
    resizing: list[tuple[Sequence[str], list[str]]] = [
        ((name,), sizes) for name, sizes in alone.items() if sizes
    ]
    together = _resized(model, differing)
    unbuildable: list[str] = []
    if together is None:
        unbuildable = [name for name, sizes in alone.items() if sizes is None]
        buildable = {k: v for k, v in differing.items() if k not in unbuildable}
        together = _resized(model, buildable) if buildable else None
    if together:
        resizing.append((tuple(differing), together))
    return resizing, unbuildable


def _cross_check(model: PretrainedModel, stated: Mapping[str, object], config_file: Path) -> None:
    """Refuse a nested config that would resize a weight; warn of what else it says."""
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
    resizing, unbuildable = _trials(model, differing)
    if resizing:
        named, resized = resizing[0]
        raise ValueError(
            f"{config_file}: its config ({', '.join(named)}) does not describe the "
            f"checkpoint it names; weights that would differ in size: "
            f"{', '.join(resized[:5])}"
        )
    values = "; ".join(
        f"{name} is {value!r} in the file, {getattr(config, name)!r} is used"
        for name, value in differing.items()
    )
    broken = (
        f" No model can be built with the file's {', '.join(unbuildable)}." if unbuildable else ""
    )
    warnings.warn(
        f"{config_file} disagrees with the factory of its checkpoint: {values}.{broken} "
        "Pass a value as a keyword argument to override.",
        UserWarning,
        stacklevel=2,
    )


def load_hub(
    document: Mapping[str, object],
    config_file: Path,
    *,
    task: str | None = None,
    model_class: type[PretrainedModel] | None = None,
) -> tuple[_Published, PretrainedModel, list[tuple[Module, Mapping[str, str]]]]:
    """Find the factory of a hub folder and build its model without storage.

    Parameters
    ----------
    document : Mapping[str, object]
        The nested ``config.json``.
    config_file : pathlib.Path
        Where it was read, for messages.
    task : str or None, keyword-only
        The task an Auto class requires.
    model_class : type[PretrainedModel] or None, keyword-only
        The class ``from_pretrained`` was called on, to choose among the factories.

    Returns
    -------
    tuple
        The factory chosen, its model (which need not be a ``model_class``, for another head
        of the family) and the modules of that model the checkpoint belongs in.

    Raises
    ------
    ValueError
        If no factory publishes the checkpoint, none suits ``task``, or the file's config
        disagrees with it about a weight's size.
    TypeError
        If ``model_class`` is of another family.
    """
    fit = _candidates(document, config_file)
    if task is not None:
        fit = _for_task(fit, config_file, task)
    elif model_class is not None:
        fit = _for_class(fit, config_file, model_class)
    refusals: list[ValueError] = []
    for published in fit:
        try:
            model, targets = _run(published, shadow=True)
        except ValueError as refusal:  # a factory refuses a tag of its sibling's
            refusals.append(refusal)
            continue
        stated = document["config"]
        if isinstance(stated, Mapping):
            _cross_check(model, stated, config_file)
        return published, model, targets
    raise refusals[0]


def _without_removed(
    state: Mapping[str, Tensor], factory_module: Module, destination: Module
) -> dict[str, Tensor]:
    """``state`` less the weights of the parts the caller's config turned off.

    A config can replace a head with ``nn.Identity`` (GoogLeNet's ``aux_logits=False``), where
    ``pretrained=`` loads and then drops it.
    """
    held = [name for name, _ in factory_module.named_parameters()]
    gone = tuple(
        f"{name}."
        for name, module in destination.named_modules()
        if isinstance(module, nn.Identity) and any(k.startswith(f"{name}.") for k in held)
    )
    return {key: value for key, value in state.items() if not key.startswith(gone)}


def fill_hub(
    published: _Published,
    shadow: PretrainedModel,
    targets: list[tuple[Module, Mapping[str, str]]],
    state_dict: Mapping[str, Tensor],
    other: PretrainedModel | None,
    *,
    strict: bool,
    ignore_mismatched_sizes: bool,
    source: str,
) -> PretrainedModel:
    """Load a hub folder's weights as its factory would, or into the model ``other``.

    Parameters
    ----------
    published : _Published
        The factory :func:`load_hub` chose.
    shadow : PretrainedModel
        Its model without storage, and ``targets`` its modules that take the checkpoint.
    targets : list of (Module, Mapping[str, str])
        Those modules, each with the key renames of its weight entry.
    state_dict : Mapping[str, Tensor]
        The folder's weights.
    other : PretrainedModel or None
        A model the caller built (overrides, another head) to load in place of the
        factory's.  ``None`` runs the factory for real.
    strict : bool, keyword-only
        Whether missing and unexpected keys are errors.
    ignore_mismatched_sizes : bool, keyword-only
        Keep a mismatched weight's fresh initialisation instead of failing.
    source : str, keyword-only
        The folder, for messages.

    Returns
    -------
    PretrainedModel
        ``other``, or the factory's model, loaded.
    """
    from lucid.models._checkpoint import load_state_dict_checked

    model = other
    if model is None:
        model, targets = _run(published, shadow=False)
    for module, renames in targets:
        state = {renames.get(key, key): value for key, value in state_dict.items()}
        destination = module
        if other is not None:
            prefix = next(n for n, held in shadow.named_modules() if held is module)
            if isinstance(other, type(shadow)):
                destination = other.get_submodule(prefix)
                state = _without_removed(state, module, destination)
            else:
                destination = other
                if prefix:
                    state = {f"{prefix}.{key}": value for key, value in state.items()}
        load_state_dict_checked(
            destination,
            state,
            strict=strict,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            source=source,
            architectures=[type(shadow).__name__] if other is not None else None,
        )
    return model
