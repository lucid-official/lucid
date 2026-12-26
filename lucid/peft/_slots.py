"""What stands in for a base module, and how to find those stand-ins.

A tuner layer (``lora.Linear``) and a ``modules_to_save`` copy both sit in
the tree where a base module was, hold one set of parameters per adapter
and answer the same questions.  ``_AdapterSlot`` is that set of questions,
so the generic code — the tuner's switching, deleting, freezing and
unloading, the state-dict helpers — walks slots without knowing their
classes.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import ClassVar, Final, NamedTuple, Protocol, runtime_checkable

import lucid.nn as nn
from lucid.nn.parameter import Parameter


def _as_names(adapter_names: str | Sequence[str]) -> list[str]:
    """One adapter name, or several, as a list."""
    return [adapter_names] if isinstance(adapter_names, str) else list(adapter_names)


class _SlotState(NamedTuple):
    """What a slot's forward pass branches on: whether adapters take part, which, and which are folded in."""

    enabled: bool
    active: list[str]
    merged: list[str]


def _set_training(slot: nn.Module, adapter_names: list[str], training: bool) -> None:
    """Put the modules ``slot`` keeps for ``adapter_names`` in training or eval mode.

    Those are the entries of its per-adapter ``ModuleDict``\\ s (factors, dropout, a trained
    copy); the slot and the module it stands on keep their own mode.
    """
    for table in slot.children():
        if isinstance(table, nn.ModuleDict):
            for name in adapter_names:
                if name in table:
                    table[name].train(training)


@runtime_checkable
class _AdapterSlot(Protocol):
    """A module standing in for a base module, holding a set of parameters per adapter.

    What the tuner needs of each: switch it, list what trains, map its
    keys to the file's, drop an adapter from it, and put the base back.
    """

    def get_base_layer(self) -> nn.Module:
        """The module this one stands in for."""
        ...

    def enable_adapters(self, enabled: bool) -> None:
        """Take part (``True``) or let the base module run alone (``False``)."""
        ...

    def set_adapter(self, adapter_names: str | list[str], inference_mode: bool = False) -> None:
        """Make ``adapter_names`` the active ones and train exactly those, unless ``inference_mode``."""
        ...

    def delete_adapter(self, adapter_name: str) -> None:
        """Drop ``adapter_name``'s parameters; nothing happens if the slot has none."""
        ...

    def set_requires_grad(
        self, adapter_names: str | Sequence[str], requires_grad: bool = True
    ) -> None:
        """Set ``requires_grad`` on the parameters of the named adapters this slot holds."""
        ...

    def _activate(self, adapter_names: str | list[str]) -> None:
        """Make ``adapter_names`` the active ones, leaving every ``requires_grad`` as it is."""
        ...

    def _check_activation(self, adapter_names: list[str]) -> None:
        """Raise ``ValueError`` if ``adapter_names`` cannot all be active in this slot."""
        ...

    def _unwrap(self, keep_trained: bool) -> nn.Module:
        """What goes back in this slot's place: the trained result, or the base as it was."""
        ...

    def _adapter_names(self) -> list[str]:
        """The adapters this slot holds parameters for."""
        ...

    def _state(self) -> _SlotState:
        """Whether the slot's adapters are on, the ones in use, and the ones merged into the base."""
        ...

    def _adapter_parameters(self, adapter_name: str) -> list[Parameter]:
        """The parameters that train for ``adapter_name``."""
        ...

    def _adapter_keys(self, adapter_name: str) -> dict[str, str]:
        """Own state-dict key → the adapter file's key, for ``adapter_name``'s tensors."""
        ...


@runtime_checkable
class _OfAMethod(Protocol):
    """A slot that belongs to one method: its class carries that method's table of layer classes.

    Every layer of a method answers with the same table, so two such slots belong to the same
    method exactly when the tables are one object.  A ``modules_to_save`` copy belongs to none.
    """

    _layer_types: ClassVar[Mapping[type[nn.Module], object]]


#: What a slot calls the module it stands on.
_BASE: Final = "base_layer"


def _file_path(model: nn.Module, path: str) -> str:
    """Where the slot at ``path`` — or the user's module a slot stands on — is filed in an adapter file, as a path in ``model``.

    An adapter file is laid out as a model of the adapter's own method alone: ``lin0.lora_A.weight``.
    When another method's layer stands between that layer and the user's module the layer sits
    one ``base_layer`` down (``lin0.base_layer``), and the file path takes those steps off, so an
    adapter saved from a stack has the layout of a single-method file and a single-method file
    loads into a stack.  A step is taken only from one method's layer to a layer of another: the
    wrappers one method nests around one module (a ``ParamWrapper`` per parameter) are named
    in the file, ``base_layer`` and all.  The user's module under the stack is filed one
    ``base_layer`` beneath where the layer on it is filed (``lin0.base_layer``, where its bias is).

    Parameters
    ----------
    model : nn.Module
        The module ``path`` is relative to.
    path : str
        The dotted path of a slot in ``model``, or of the module a slot stands on.

    Returns
    -------
    str
        ``path`` without the trailing ``.base_layer`` steps that cross from one method's layer
        to another's; ``path`` itself for a slot nothing stands beneath.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.peft import LoHaConfig
    >>> from lucid.peft._slots import _file_path
    >>> from lucid.peft.tuners import loha, lora
    >>> net = nn.Sequential(nn.Linear(4, 4))
    >>> below = lora.Linear(net[0], "a", r=2)
    >>> net[0] = loha.Linear(below, "b", LoHaConfig(target_modules=["0"]), r=2, alpha=4)
    >>> _file_path(net, "0.base_layer"), _file_path(net, "0")
    ('0', '0')
    >>> _file_path(net, "0.base_layer.base_layer")
    '0.base_layer'
    """
    while path.endswith(f".{_BASE}"):
        parent_path = path.removesuffix(f".{_BASE}")
        parent, child = model.get_submodule(parent_path), model.get_submodule(path)
        if not isinstance(parent, _OfAMethod):
            break
        if not isinstance(child, _OfAMethod):
            return f"{_file_path(model, parent_path)}.{_BASE}"
        if parent._layer_types is child._layer_types:
            break
        path = parent_path
    return path


def _file_name(model: nn.Module, name: str) -> str:
    """Where the parameter ``name`` of ``model`` is filed in an adapter file: its module's ``_file_path`` and its own name.

    What a method trains beside its adapter (the biases ``bias`` picks) keeps its name in a
    single-method file; under a stack its module is filed beneath the layer the file's method
    would have there, and the name follows it.
    """
    owner, _, leaf = name.rpartition(".")
    return f"{_file_path(model, owner)}.{leaf}" if owner else name


def _adapter_slots(model: nn.Module) -> list[tuple[str, _AdapterSlot]]:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, _AdapterSlot)]


def _outermost_slots(model: nn.Module) -> list[tuple[str, _AdapterSlot]]:
    """The slots no other slot contains: what stands in the tree for a base module.

    A slot can hold another (one wrapper per targeted parameter of a module,
    nested); putting the base back means replacing the outer one, which
    answers for the ones inside it.
    """
    return [(name, m) for name, m in _outside_slots(model) if isinstance(m, _AdapterSlot)]


def _outside_slots(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    """``model.named_modules()`` without the insides of the adapter slots.

    A slot is yielded, its children (``q.base_layer``, ``q.lora_A.default``,
    a ``modules_to_save`` copy) are not: they are the adapter's own, and
    selecting a module for an adapter must not reach into one.
    """
    inside: str | None = None
    for name, module in model.named_modules():
        if inside is not None:
            if name.startswith(inside):
                continue
            inside = None
        yield name, module
        if name and isinstance(module, _AdapterSlot):
            inside = f"{name}."
