"""Reading a saved checkpoint into a model, and saying so briefly when it does not fit.

:meth:`PretrainedModel.from_pretrained` and the ``AutoModelFor*`` classes load the
same directory layout and the same registered names, so they share one reader and one
loader here.  The loader is the one place that decides what a mismatch is -- a weight
of another shape, a key the checkpoint lacks, a key the model has no place for -- and
the one place that words it: a count and the first few names, so a checkpoint of the
wrong class reads as a sentence rather than as hundreds of lines.
"""

import contextlib
import json
import os
import stat
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, override

import lucid
import lucid.nn as nn
from lucid.nn._shadow import shadow_alloc
from lucid._tensor.tensor import Tensor
from lucid.models._config_file import (
    fill_hub,
    is_hub_document,
    load_hub,
    missing_config,
    published_tasks,
    read_document,
    require_known_fields,
)

if TYPE_CHECKING:
    from lucid.models._base import ModelConfig, PretrainedModel
    from lucid.models._registry import ModelFactory

#: How many names a message gives before it says "and N more".
_SHOWN: Final = 5

#: A weight whose checkpoint shape and model shape differ: ``(key, checkpoint, model)``.
type _ShapeMismatch = tuple[str, tuple[int, ...], tuple[int, ...]]


def replaced_config(config: ModelConfig, **changes: object) -> ModelConfig:
    """``config`` with ``changes`` applied, which re-runs the config's own validation.

    The one place a frozen config is edited from outside its class: a checkpoint's
    keyword overrides, a resized vocabulary, a swapped head.

    Parameters
    ----------
    config : ModelConfig
        A dataclass config instance.
    **changes : object
        Field replacements.  An unknown field raises ``TypeError``, as a config
        constructor does.

    Returns
    -------
    ModelConfig
        A new config of the same class.
    """
    if not is_dataclass(config) or isinstance(config, type):
        raise TypeError(f"{type(config).__name__} must be a dataclass instance")
    return replace(config, **changes)


def _staged_beside(path: str) -> tuple[str, str]:
    """``path`` through its links, and an unused name beside it to write first."""
    real = os.path.realpath(path)
    head, tail = os.path.split(real)
    return real, os.path.join(head, f".{tail}.{os.urandom(8).hex()}.tmp")


def save_directory(
    directory: str,
    document: Mapping[str, object],
    write_weights: Callable[[str], None],
    *,
    safetensors: bool,
) -> None:
    """Write ``config.json`` and one weights file into ``directory``.

    Both are written in full under new names first.  The weights are then moved into place,
    the other format's weights file is removed, and the config is moved into place, so a
    failure at any step leaves the old model whole or the new weights -- never old weights
    once new ones are installed.  A link stays a link (its target is replaced) and an
    existing file keeps its permission bits.

    Parameters
    ----------
    directory : str
        Destination, which exists.
    document : Mapping[str, object]
        The JSON object for ``config.json``.
    write_weights : Callable[[str], None]
        Writes the weights to the path it is given.
    safetensors : bool, keyword-only
        Which of ``model.safetensors`` and ``weights.lucid`` is written.
    """
    names = ("weights.lucid", "model.safetensors")
    named = os.path.join(directory, names[safetensors])
    stale = os.path.join(directory, names[not safetensors])
    weights, weights_staged = _staged_beside(named)
    if weights == os.path.realpath(stale):
        weights = named  # a link to the file removed below: written in the link's own place
    config, config_staged = _staged_beside(os.path.join(directory, "config.json"))
    staged = ((weights, weights_staged), (config, config_staged))
    try:
        write_weights(weights_staged)
        with open(config_staged, "w", encoding="utf-8") as f:
            json.dump(document, f, indent=2, sort_keys=True)
        for real, new in staged:
            if os.path.exists(real):
                os.chmod(new, stat.S_IMODE(os.stat(real).st_mode))
        existed = os.path.exists(weights)
        os.replace(weights_staged, weights)
        try:
            with contextlib.suppress(FileNotFoundError):
                os.remove(stale)
        except OSError:
            # A SafeTensors file that stays would be read instead of the new weights.
            if not safetensors and not existed:
                os.remove(weights)
            raise
        os.replace(config_staged, config)
    finally:
        for _, new in staged:
            with contextlib.suppress(FileNotFoundError):
                os.remove(new)


def unknown_source(name_or_path: str) -> ValueError:
    """The error for a string that is neither a registered name nor an existing directory.

    Shared by every ``from_pretrained``: each looks for a directory first, then for a
    registered name, so this is what is left.

    Parameters
    ----------
    name_or_path : str
        What the caller passed.

    Returns
    -------
    ValueError
        To raise.  A string written as a path is reported as a missing directory; any other
        as an unknown model, with the nearest registered names.
    """
    from lucid.models._registry import _REGISTRY, _unknown_model_message

    if name_or_path.startswith("~"):
        return ValueError(
            f"{name_or_path!r} is not an existing directory ('~' is not expanded; "
            "pass os.path.expanduser(path))"
        )
    if os.sep in name_or_path or name_or_path.startswith("."):
        return ValueError(f"{name_or_path!r} is not an existing directory")
    message = _unknown_model_message(name_or_path, list(_REGISTRY))
    return ValueError(f"{message} It is not an existing directory either.")


@dataclass(frozen=True)
class Checkpoint:
    """A checkpoint directory: its ``config.json`` read, its weights file located.

    Written by ``save_pretrained`` or downloaded from the hub; see
    :mod:`lucid.models._config_file` for the two layouts of ``config.json``.

    Parameters
    ----------
    path : pathlib.Path
        The directory.
    config_file : pathlib.Path
        Its ``config.json``.
    weights_file : pathlib.Path
        ``model.safetensors`` if the directory has one, else ``weights.lucid``.
    document : dict[str, object]
        The JSON object ``config.json`` holds: in a saved directory, the config's fields
        beside ``model_type`` and ``architectures``.
    """

    path: Path
    config_file: Path
    weights_file: Path
    document: dict[str, object]

    @classmethod
    def open(cls, path: Path) -> Checkpoint:
        """Locate and read the directory at ``path``.

        Raises
        ------
        FileNotFoundError
            If ``config.json`` is absent, or neither weights file is.
        TypeError
            If ``config.json`` is not a JSON object.
        """
        config_file = path / "config.json"
        if not config_file.exists():
            raise missing_config(path)
        for name in ("model.safetensors", "weights.lucid"):
            if (path / name).exists():
                weights_file = path / name
                break
        else:
            raise FileNotFoundError(
                f"No weights file found in {path}. "
                f"Expected 'model.safetensors' or 'weights.lucid'."
            )
        return cls(path, config_file, weights_file, read_document(config_file))

    @property
    def architectures(self) -> list[str] | None:
        """The class names ``config.json`` lists under ``architectures``, or ``None`` without the key."""
        architectures = self.document.get("architectures")
        if architectures is None:
            return None
        if not isinstance(architectures, list) or not all(
            isinstance(a, str) for a in architectures
        ):
            raise TypeError(f"{self.config_file}: 'architectures' must be a list of class names")
        return architectures

    def load_into[M: PretrainedModel](
        self,
        model_cls: type[M],
        overrides: Mapping[str, object],
        *,
        strict: bool,
        ignore_mismatched_sizes: bool,
    ) -> M:
        """Build ``model_cls`` from the saved config and load the saved weights into it.

        Parameters
        ----------
        model_cls : type[PretrainedModel]
            The class to build.
        overrides : Mapping[str, object]
            Fields of the saved config to change first; an unknown one raises ``TypeError``.
        strict : bool
            Whether missing and unexpected keys are errors.
        ignore_mismatched_sizes : bool
            Keep a mismatched weight's fresh initialisation instead of failing.

        Returns
        -------
        PretrainedModel
            An instance of ``model_cls``, with ``name_or_path`` set to the directory.
        """
        if is_hub_document(self.document):
            loaded = self._load_hub(
                model_cls,
                None,
                overrides,
                strict=strict,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
            )
            assert isinstance(loaded, model_cls)  # the class it was asked to build
            return loaded
        if model_cls.config_class is None:
            raise TypeError(f"{model_cls.__name__} must set config_class before loading")
        require_known_fields(self.document, model_cls.config_class, self.config_file)
        saved = model_cls.config_class.from_dict(self.document)
        model = model_cls(replaced_config(saved, **overrides))
        published: PretrainedModel | None = None
        if overrides:
            with shadow_alloc():
                published = model_cls(saved)
        state = lucid.load(str(self.weights_file), weights_only=True)
        if not isinstance(state, dict):
            raise TypeError(
                f"Weights file did not contain a state_dict, got {type(state).__name__}"
            )
        load_state_dict_checked(
            model,
            state,
            strict=strict,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            source=str(self.path),
            architectures=self.architectures,
            published=published,
        )
        model.name_or_path = str(self.path)
        return model

    def load_for_task(
        self,
        task: str,
        overrides: Mapping[str, object],
        *,
        strict: bool,
        ignore_mismatched_sizes: bool,
    ) -> PretrainedModel:
        """The model of a hub directory whose factory is registered for ``task``.

        The counterpart of :meth:`load_into` for an Auto class, which knows a task and not a
        class.

        Parameters
        ----------
        task : str
            The task the factory must be registered for.
        overrides : Mapping[str, object]
            Fields of the factory's config to change.
        strict : bool
            Whether missing and unexpected keys are errors, when there are overrides.
        ignore_mismatched_sizes : bool
            Keep a mismatched weight's fresh initialisation instead of failing.

        Returns
        -------
        PretrainedModel
            The model, with ``name_or_path`` set to the directory.
        """
        # A hub folder published for a task only still holds its family's backbone.
        backbone: type[PretrainedModel] | None = None
        if task == "base":
            tasks = published_tasks(self.document, self.config_file)
            if task not in tasks:
                backbone = Family.of(str(self.document["model_type"])).backbone
        return self._load_hub(
            backbone,
            None if backbone is not None else task,
            overrides,
            strict=strict,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
        )

    def _load_hub(
        self,
        model_cls: type[PretrainedModel] | None,
        task: str | None,
        overrides: Mapping[str, object],
        *,
        strict: bool,
        ignore_mismatched_sizes: bool,
    ) -> PretrainedModel:
        """Build a hub directory's model as published, with what the caller asked for."""
        if self.weights_file.suffix != ".safetensors":
            raise ValueError(
                f"{self.config_file} is a hub config: it needs model.safetensors beside it"
            )
        published, shadow, targets = load_hub(
            self.document, self.config_file, task=task, model_class=model_cls
        )
        other: PretrainedModel | None = None
        if overrides or (model_cls is not None and not isinstance(shadow, model_cls)):
            target = type(shadow)
            if model_cls is not None and not isinstance(shadow, model_cls):
                target = model_cls
            other = target(replaced_config(shadow.config, **overrides))
        state = lucid.load(str(self.weights_file), weights_only=True)
        if not isinstance(state, dict):
            raise TypeError(
                f"Weights file did not contain a state_dict, got {type(state).__name__}"
            )
        model = fill_hub(
            published,
            shadow,
            targets,
            state,
            other,
            strict=strict,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
            source=str(self.path),
        )
        model.name_or_path = str(self.path)
        return model


def _listed(names: Sequence[str]) -> str:
    """The first few ``names`` and how many more there were."""
    shown = ", ".join(names[:_SHOWN])
    left_out = len(names) - _SHOWN
    return f"{shown}, and {left_out} more" if left_out > 0 else shown


@dataclass(frozen=True)
class Family:
    """The registered classes of one ``model_type``: its backbone and its task classes.

    Parameters
    ----------
    backbone : type[PretrainedModel] or None
        The class registered for task ``"base"``; ``None`` for a family without one.
    tasks : tuple of type[PretrainedModel]
        The classes registered for any other task.
    """

    backbone: type[PretrainedModel] | None
    tasks: tuple[type[PretrainedModel], ...]

    @classmethod
    def of(cls, model_type: str) -> Family:
        """What the registry holds for ``model_type``."""
        from lucid.models._registry import _REGISTRY

        held = [
            (entry.task, entry.model_class)
            for entry in _REGISTRY.values()
            if entry.model_type == model_type and entry.model_class is not None
        ]
        return cls(
            next((found for task, found in held if task == "base"), None),
            tuple(dict.fromkeys(found for task, found in held if task != "base")),
        )

    def saved_task(self, architectures: Sequence[str] | None) -> type[PretrainedModel] | None:
        """The family's task class ``architectures`` names, or ``None``."""
        named = architectures or ()
        return next((task for task in self.tasks if task.__name__ in named), None)


class _Alignment:
    """A checkpoint's weights under the names the destination model gives them.

    The one place that maps a backbone's names and a task model's onto each other,
    through ``base_model_prefix``.  This class is the case that needs no mapping: the
    checkpoint is of the model's own kind, and no weight of it belongs to a head.

    Parameters
    ----------
    state : Mapping[str, Tensor]
        The weights to offer the model, under the model's names.
    saved_as : Mapping[str, str], optional
        Model name to checkpoint name, where the two differ.
    left_out : sequence of str, optional
        Checkpoint names of weights the model is not offered.
    """

    def __init__(
        self,
        state: Mapping[str, Tensor],
        *,
        saved_as: Mapping[str, str] | None = None,
        left_out: Sequence[str] = (),
    ) -> None:
        self.state = state
        self.saved_as = saved_as or {}
        self.left_out = tuple(left_out)

    def rename(self, aliases: Mapping[str, str], own: Mapping[str, Tensor]) -> None:
        """Offer each weight under the model's name for a layer it calls differently.

        ``aliases`` maps a checkpoint prefix onto the model's, as the model
        declares in ``_checkpoint_aliases``.  A name the model has as it is stays, and so
        does one whose new name the checkpoint already holds: that weight is unused, and
        never overwrites the other.
        """
        state: dict[str, Tensor] = {}
        saved_as: dict[str, str] = {}
        for key, value in self.state.items():
            name = key
            for old, new in aliases.items():
                renamed = new + key.removeprefix(old)
                if key.startswith(old) and key not in own and renamed not in self.state:
                    name = renamed
            state[name] = value
            saved_as[name] = self.saved_as.get(key, key)
        self.state, self.saved_as = state, saved_as

    def head_missing(self, missing: Sequence[str]) -> frozenset[str]:
        """The ``missing`` names that belong to a head the checkpoint never had."""
        del missing  # none here: only a backbone's checkpoint lacks a head
        return frozenset()

    def head_unused(self, unused: Sequence[str]) -> frozenset[str]:
        """The ``unused`` names that belong to a head the model does not have."""
        del unused  # none here: only a task model's checkpoint carries one
        return frozenset()

    @staticmethod
    def of(
        model: nn.Module, state_dict: Mapping[str, Tensor], architectures: Sequence[str] | None
    ) -> _Alignment:
        """Read which of backbone and task model the checkpoint and ``model`` are.

        A task model that holds its backbone under ``base_model_prefix`` is told apart
        from it by the keys.  A family whose task classes build the backbone's weights
        in place (``ResNetForImageClassification``) names them alike, so there the
        ``architectures`` of the checkpoint decide.
        """
        from lucid.models._base import ModelConfig

        config = getattr(model, "config", None)
        if isinstance(config, ModelConfig):
            family = Family.of(config.model_type)
            backbone = family.backbone
            if backbone is not None:
                # Task classes first: one may subclass the backbone it extends.
                if isinstance(model, family.tasks):
                    return _BackboneCheckpoint.read(
                        model, config, state_dict, backbone, architectures
                    )
                if isinstance(model, backbone):
                    saved = family.saved_task(architectures)
                    return _TaskCheckpoint.read(model, config, state_dict, saved)
        return _Alignment(state_dict)


def _fit_better(own: Mapping[str, Tensor], mapped: Iterable[str], as_is: Iterable[str]) -> bool:
    """Whether more names are the model's ``mapped`` than as they are.

    A count, not a test for the prefix: a backbone may itself have a child spelt
    like it (``transformer.encoder``).
    """
    return sum(name in own for name in mapped) > sum(name in own for name in as_is)


class _BackboneCheckpoint(_Alignment):
    """A backbone's checkpoint going into a task model: the head may be absent."""

    def __init__(
        self,
        state: Mapping[str, Tensor],
        *,
        backbone_has: Callable[[], Callable[[str], bool]],
        saved_as: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(state, saved_as=saved_as)
        self._backbone_has = backbone_has

    @classmethod
    def read(
        cls,
        model: nn.Module,
        config: ModelConfig,
        state_dict: Mapping[str, Tensor],
        backbone: type[PretrainedModel],
        architectures: Sequence[str] | None,
    ) -> _Alignment:
        """The alignment of ``state_dict`` with the task model ``model``."""
        prefix = backbone.base_model_prefix
        if prefix and isinstance(getattr(model, prefix, None), nn.Module):
            inside = f"{prefix}."
            added = {inside + key: key for key in state_dict}
            if not _fit_better(model.state_dict(), added, state_dict):
                return _Alignment(state_dict)
            return cls(
                {name: state_dict[key] for name, key in added.items()},
                saved_as=added,
                backbone_has=lambda: lambda name: name.startswith(inside),
            )
        if backbone.__name__ in (architectures or ()):
            return cls(state_dict, backbone_has=lambda: _names(backbone, config).__contains__)
        return _Alignment(state_dict)

    @override
    def head_missing(self, missing: Sequence[str]) -> frozenset[str]:
        if not missing:
            return frozenset()
        in_backbone = self._backbone_has()  # may build the backbone: asked once
        return frozenset(name for name in missing if not in_backbone(name))


class _TaskCheckpoint(_Alignment):
    """A task model's checkpoint going into its backbone: the head may be left unused."""

    def __init__(
        self,
        state: Mapping[str, Tensor],
        *,
        head_has: Callable[[], Callable[[str], bool]],
        saved_as: Mapping[str, str] | None = None,
        left_out: Sequence[str] = (),
    ) -> None:
        super().__init__(state, saved_as=saved_as, left_out=left_out)
        self._head_has = head_has

    @classmethod
    def read(
        cls,
        model: nn.Module,
        config: ModelConfig,
        state_dict: Mapping[str, Tensor],
        saved: type[PretrainedModel] | None,
    ) -> _Alignment:
        """The alignment of ``state_dict`` with the backbone ``model``.

        ``saved`` is the task class the checkpoint names, if it names one.
        """
        prefix = getattr(model, "base_model_prefix", "")
        inside = f"{prefix}."
        stripped = {key.removeprefix(inside): key for key in state_dict if key.startswith(inside)}
        if prefix and _fit_better(model.state_dict(), stripped, state_dict):
            outside = tuple(key for key in state_dict if not key.startswith(inside))

            def head() -> Callable[[str], bool]:
                # Without the class that saved it, every name beside the backbone counts.
                named = outside if saved is None else _names(saved, config)
                return frozenset(k for k in named if not k.startswith(inside)).__contains__

            return cls(
                {name: state_dict[key] for name, key in stripped.items()},
                saved_as=stripped,
                left_out=outside,
                head_has=head,
            )
        if saved is not None:
            return cls(state_dict, head_has=lambda: _names(saved, config).__contains__)
        return _Alignment(state_dict)

    @override
    def head_unused(self, unused: Sequence[str]) -> frozenset[str]:
        if not unused:
            return frozenset()
        is_head = self._head_has()  # may build the task class: asked once
        return frozenset(name for name in unused if is_head(name))


def _names(model_cls: type[PretrainedModel], config: ModelConfig) -> frozenset[str]:
    """The state-dict names ``model_cls`` has at ``config``, built without storage."""
    with shadow_alloc():
        return frozenset(model_cls(config).state_dict())


def _unfilled(model: nn.Module, missing: Sequence[str], loaded: set[str]) -> list[str]:
    """``missing`` less the names of a weight that was loaded under another (a tied one)."""
    held = dict(model.named_parameters(remove_duplicate=False))
    filled = {id(held[name]) for name in loaded if name in held}
    return [name for name in missing if name not in held or id(held[name]) not in filled]


def _one_per_tied_weight(
    model: nn.Module, state: Mapping[str, Tensor]
) -> tuple[dict[str, Tensor], dict[str, str]]:
    """``state`` with one key for each weight ``model`` shares, and the keys taken out.

    The first of the model's names for a shared weight wins: the trunk is registered
    before the head, so a table tied to a head takes the input embedding's saved value.
    The second result maps each key left out to the one that won over it.
    """
    kept = dict(state)
    first: dict[int, str] = {}
    out: dict[str, str] = {}
    for name, weight in model.state_dict(keep_vars=True).items():
        if name in kept:
            winner = first.setdefault(id(weight), name)
            if winner != name:
                out[name] = winner
    for name in out:
        del kept[name]
    return kept, out


def _skipped(mismatched: Sequence[_ShapeMismatch], tied: Mapping[str, str]) -> set[str]:
    """The mismatched keys, and each key that stood aside for one of them."""
    keys = {key for key, _, _ in mismatched}
    return keys | {lost for lost, won in tied.items() if won in keys}


def _same_value(a: Tensor, b: Tensor) -> bool:
    return a.shape == b.shape and bool((a == b).all().item())


def _report_tied(
    model: nn.Module,
    source: str,
    aligned: _Alignment,
    dropped: Mapping[str, str],
) -> None:
    """One warning for saved values that differ from the tied weight's kept one."""
    notes = [
        f"{aligned.saved_as.get(lost, lost)!r} (shares its weight with "
        f"{aligned.saved_as.get(won, won)!r})"
        for lost, won in dropped.items()
        if not _same_value(aligned.state[lost], aligned.state[won])
    ]
    if notes:
        warnings.warn(
            f"{type(model).__name__} ties weights that {source} saved apart; the value of "
            f"the first is kept and these are not used: {_listed(notes)}.",
            UserWarning,
            stacklevel=3,
        )


def _shape_mismatches(
    own: Mapping[str, Tensor], state_dict: Mapping[str, Tensor]
) -> list[_ShapeMismatch]:
    """The keys both hold whose shapes differ.

    A 0-d weight takes a ``(1,)`` checkpoint value as its scalar, which is how
    checkpoints from before 0-d tensors stored it; the loader accepts that, so
    this does not call it a mismatch.
    """
    found: list[_ShapeMismatch] = []
    for key, source in state_dict.items():
        target = own.get(key)
        if target is None or not isinstance(source, Tensor):
            continue
        theirs, ours = tuple(source.shape), tuple(target.shape)
        if theirs != ours and not (ours == () and theirs == (1,)):
            found.append((key, theirs, ours))
    return found


def _incompatibility(
    model: nn.Module,
    source: str,
    architectures: Sequence[str] | None,
    *,
    sizes: Sequence[_ShapeMismatch],
    missing: Sequence[str],
    unexpected: Sequence[str],
) -> str:
    """One sentence per kind of mismatch: its count and the first few names."""
    name = type(model).__name__
    parts: list[str] = []
    if sizes:
        shown = [f"{k!r} (checkpoint {a}, model {b})" for k, a, b in sizes]
        parts.append(
            f"{len(sizes)} weight(s) differ in shape from the checkpoint: {_listed(shown)}"
        )
    if missing:
        parts.append(
            f"{len(missing)} weight(s) of the model are not in the checkpoint: "
            f"{_listed([repr(k) for k in missing])}"
        )
    if unexpected:
        parts.append(
            f"{len(unexpected)} checkpoint weight(s) match nothing in the model: "
            f"{_listed([repr(k) for k in unexpected])}"
        )
    saved = (
        f" The checkpoint was saved from {', '.join(architectures)}, not {name}."
        if architectures and name not in architectures
        else ""
    )
    hint = (
        " Pass ignore_mismatched_sizes=True to keep a mismatched weight's fresh initialisation."
        if sizes
        else ""
    )
    return f"Error(s) loading {name} from {source}: " + "; ".join(parts) + "." + saved + hint


def _without_removed(
    state: Mapping[str, Tensor], published: nn.Module | None, model: nn.Module
) -> Mapping[str, Tensor]:
    """``state`` less the weights of the parts ``model``'s config turned off.

    A part is turned off when ``published`` has a module there and ``model`` declares the
    same attribute as ``nn.Identity`` (GoogLeNet's ``aux_logits=False``) or ``None``
    (DIAMOND's ``with_agent=False``).  A name ``model`` does not declare at all is a
    renamed or missing layer, and stays for the loader to refuse.  Without ``published``
    there is nothing to compare, and ``state`` is returned as it is.
    """
    if published is None:
        return state
    declared = dict(model.named_modules())
    gone: list[str] = []
    for name, module in published.named_modules():
        parent, _, leaf = name.rpartition(".")
        if not name or parent not in declared or next(module.parameters(), None) is None:
            continue
        # ``...`` stands for an attribute that is not there, which is not a ``None``.
        held = getattr(declared[parent], leaf, declared[parent]._modules.get(leaf, ...))
        if held is None or isinstance(held, nn.Identity):
            gone.append(f"{name}.")
    return {key: value for key, value in state.items() if not key.startswith(tuple(gone))}


def load_state_dict_checked(
    model: nn.Module,
    state_dict: Mapping[str, Tensor],
    *,
    strict: bool,
    ignore_mismatched_sizes: bool,
    source: str,
    architectures: Sequence[str] | None = None,
    published: nn.Module | None = None,
) -> None:
    """Load ``state_dict`` into ``model``, refusing in one short message what does not fit.

    A weight whose shape differs from the model's is an error naming the count and
    the first few, unless ``ignore_mismatched_sizes``: then it is left at the
    initialisation the model was built with and reported in a warning, and is not
    counted as missing.  With ``strict``, a key the model has and the checkpoint
    lacks, or the reverse, is an error too; without it they are tolerated and named in
    one warning.

    Where the model ties two saved weights, the one it registers first (the input
    embedding) gives the value; a warning names the other if it differs.

    A backbone's checkpoint loads into a task model of its family, and the reverse:
    names are mapped through ``base_model_prefix``, and through the model's
    ``_checkpoint_aliases`` where the two call one layer by two names.  Between the two, ``strict``
    lets the head be absent (task model) or unused (backbone), with the warning;
    every weight of the backbone must still match.  A checkpoint none of whose names
    is the model's is an error whatever ``strict`` says.

    Parameters
    ----------
    model : Module
        Destination; a mismatch found before loading leaves it untouched.
    state_dict : Mapping[str, Tensor]
        The checkpoint's weights.
    strict : bool
        Whether missing and unexpected keys are errors.
    ignore_mismatched_sizes : bool
        Keep a mismatched weight's fresh initialisation instead of failing.
    source : str
        Where the checkpoint came from (a directory, a registered name), for the messages.
    architectures : sequence of str or None, optional
        The class names the checkpoint's ``config.json`` lists, which a message
        names when none of them is ``model``'s class.
    published : Module or None, optional
        The model ``state_dict`` was published for, of ``model``'s class, built at
        the config of those weights.  Weights of a part ``model``'s config turned off
        are left out.

    Raises
    ------
    RuntimeError
        On a mismatch it may not ignore, or when nothing matched.
    """
    aligned = _Alignment.of(model, state_dict, architectures)
    own = model.state_dict()
    aligned.rename(getattr(model, "_checkpoint_aliases", {}), own)
    aligned.state = _without_removed(aligned.state, published, model)
    state, tied = _one_per_tied_weight(model, aligned.state)
    mismatched = _shape_mismatches(own, state)
    if mismatched and not ignore_mismatched_sizes:
        raise RuntimeError(
            _incompatibility(
                model, source, architectures, sizes=mismatched, missing=[], unexpected=[]
            )
        )
    skipped = _skipped(mismatched, tied)
    if skipped:
        warnings.warn(
            f"Some weights of {type(model).__name__} were not loaded from {source} because "
            f"their shapes differ, and keep their fresh initialisation: "
            f"{_listed([f'{k!r} (checkpoint {a}, model {b})' for k, a, b in mismatched])}.",
            UserWarning,
            stacklevel=3,
        )
    _report_tied(model, source, aligned, tied)
    kept = {key: value for key, value in state.items() if key not in skipped}
    result = model.load_state_dict(kept, strict=False)
    taken = set(kept) - set(result.unexpected_keys)
    missing = _unfilled(model, [k for k in result.missing_keys if k not in skipped], taken)
    unused = [aligned.saved_as.get(k, k) for k in result.unexpected_keys]
    unused += aligned.left_out
    if strict:
        _refuse_left(model, source, architectures, aligned, missing, unused)
    if own and not taken and not skipped:
        raise _nothing_matched(model, source, state_dict)
    _report_left(model, source, missing, unused)


def _refuse_left(
    model: nn.Module,
    source: str,
    architectures: Sequence[str] | None,
    aligned: _Alignment,
    missing: Sequence[str],
    unused: Sequence[str],
) -> None:
    """Raise for what ``strict`` does not let stay: anything but a head."""
    head_missing = aligned.head_missing(missing)
    head_unused = aligned.head_unused(unused)
    refused_missing = [key for key in missing if key not in head_missing]
    refused_unused = [key for key in unused if key not in head_unused]
    if refused_missing or refused_unused:
        raise RuntimeError(
            _incompatibility(
                model,
                source,
                architectures,
                sizes=[],
                missing=refused_missing,
                unexpected=refused_unused,
            )
        )


def _nothing_matched(
    model: nn.Module, source: str, state_dict: Mapping[str, Tensor]
) -> RuntimeError:
    """The error for a checkpoint none of whose names is the model's."""
    return RuntimeError(
        f"Error(s) loading {type(model).__name__} from {source}: none of the "
        f"checkpoint's {len(state_dict)} weight(s) matches a weight of the model "
        f"({_listed([repr(k) for k in state_dict])})."
    )


def _report_left(
    model: nn.Module, source: str, missing: Sequence[str], unused: Sequence[str]
) -> None:
    """One warning naming the weights a load left fresh and those it did not use."""
    notes: list[str] = []
    if missing:
        notes.append(
            f"{len(missing)} weight(s) are newly initialised because the checkpoint does "
            f"not have them: {_listed([repr(k) for k in missing])}"
        )
    if unused:
        notes.append(
            f"{len(unused)} checkpoint weight(s) were not used: "
            f"{_listed([repr(k) for k in unused])}"
        )
    if notes:
        warnings.warn(
            f"Loading {type(model).__name__} from {source}: " + "; ".join(notes) + ".",
            UserWarning,
            stacklevel=4,
        )


def _refuse_non_fields(name: str, overrides: Mapping[str, object]) -> None:
    """Raise for a keyword that is no config field, before any weight is fetched.

    A factory also takes keywords of its own (``weights=``), which would download.
    """
    from lucid.models._registry import _REGISTRY, _normalize

    model_class = _REGISTRY[_normalize(name)].model_class
    config_class = None if model_class is None else model_class.config_class
    if config_class is None or not is_dataclass(config_class):
        return
    known = {field.name for field in fields(config_class) if field.init}
    unknown = [key for key in overrides if key not in known]
    if unknown:
        raise TypeError(
            f"from_pretrained({name!r}) takes config fields as keywords, and "
            f"{', '.join(map(repr, unknown))} is not a field of {config_class.__name__}."
        )


def load_registered(
    factory: ModelFactory,
    name: str,
    overrides: Mapping[str, object],
    *,
    strict: bool,
    ignore_mismatched_sizes: bool,
) -> PretrainedModel:
    """The model a registered factory builds with its published weights.

    With no ``overrides`` the factory loads its own weights.  With some, the
    model is built at the published weights' config with the overrides applied, so
    a setting that those weights need and the factory's default does not have
    (``transform_input``) holds beside them.  It takes whatever the weights can
    give it: each one whose shape survived the override, and none of a part the
    override turned off.  A transfer head (``num_classes=10``) is the
    ``ignore_mismatched_sizes`` case: every other weight loads and the head keeps
    its fresh initialisation.

    Parameters
    ----------
    factory : ModelFactory
        The registered factory.
    name : str
        Its registered name, for messages.
    overrides : Mapping[str, object]
        Config fields to change; anything else raises ``TypeError`` before any
        weight is fetched.
    strict : bool
        Whether missing and unexpected keys are errors, when there are overrides.
    ignore_mismatched_sizes : bool
        Keep a mismatched weight's fresh initialisation instead of failing, when
        there are overrides.

    Returns
    -------
    PretrainedModel
        The model.
    """
    if not overrides:
        return factory(pretrained=True)
    _refuse_non_fields(name, overrides)
    model = factory(pretrained=False, **overrides)  # refuses a bad field before any download
    published = factory(pretrained=True)
    config = replaced_config(published.config, **overrides)
    if config != model.config:
        model = type(published)(config)
    load_state_dict_checked(
        model,
        published.state_dict(),
        strict=strict,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
        source=repr(name),
        published=published,
    )
    return model
