"""The generic half of a tuner: put a method's layers into a model, freeze the rest, take them out.

A method's tuner is a ``_BaseTuner`` subclass registered by ``peft_type=``;
it supplies its layer family, how a layer is built for a target and what
else trains, and inherits the rest — planning an injection, applying it
atomically, switching, freezing, deleting, merging and unloading.

``_BaseTuner`` is generic in the config class its method takes.  A subclass
that parametrises it (``class LoraModel(_BaseTuner[LoraConfig], ...)``) has
``_config_class`` derived from the argument; one that does not names
``_config_class`` itself, and sees the base's ``_TargetedConfig`` in its hooks.
"""

import re
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from functools import partial
from types import get_original_bases
from typing import ClassVar, Final, NamedTuple, TypeIs, get_args, get_origin, override

import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.peft._config import PeftConfig, PeftType, _TargetedConfig
from lucid.peft._modules_to_save import ModulesToSaveWrapper
from lucid.peft._refusals import NO_STATE_DICT_MATCHING, refuse_build_options, refuse_value
from lucid.peft._slots import (
    _adapter_slots,
    _AdapterSlot,
    _as_names,
    _outermost_slots,
    _outside_slots,
    _set_training,
)
from lucid.peft._target_defaults import DEFAULT_LORA_TARGET_MODULES, DEFAULT_LORA_TARGET_PARAMETERS
from lucid.peft._targeting import _excluded, _parameter_paths, _shared_outside
from lucid.peft.tuners._host import _AdapterHost, _TakeBack
from lucid.peft.tuners._layer import _BaseTunerLayer, _check_adapter_name, _join, _tuner_layers
from lucid.peft.tuners._plan import (
    _Injected,
    _Placement,
    _Target,
    _merged_layers,
    _named,
    _not_found,
    _plan_modules_to_save,
    _put_back,
    _selected_modules,
    _set_submodule,
    _stored_config,
    _unmerged,
    _unplace,
    _values_of,
)

#: Where a model adapted in place keeps the ``requires_grad`` it had before its first adapter.
_FLAGS_KEY: Final = "_peft_requires_grad_before"
#: ``PeftType`` → the tuner of a method whose layers can share a module with another method's
#: (declared ``mixed=True``, each held to ``test_mixed_model_contract``): what ``MixedModel`` hosts.
_MIXED_TUNERS: dict[PeftType, type[_BaseTuner]] = {}


class _Construction(NamedTuple):
    """What constructing a tuner changed in its model, so a flow that fails after it can undo it."""

    adapter_name: str
    injected: _Injected
    #: Every parameter's ``requires_grad`` before the constructor, by name.
    requires_grad: dict[str, bool]
    #: The slots the model already held (an adopted model's), each with the adapters in use in it.
    active: list[tuple[_AdapterSlot, list[str]]]
    #: The attributes the constructor sets on the model (``peft_config`` and the flags), as they
    #: were; one the model lacked is absent again.
    attributes: dict[str, object]


class _BaseTuner[C: _TargetedConfig = _TargetedConfig](_AdapterHost, ABC):
    """Put a method's layers into a model, freeze the rest, take them out again.

    The generic half of a tuner.  Construction checks the first adapter,
    plans its injection, applies it and freezes; ``add_adapter`` does the
    same for each further one, which starts frozen and inactive until
    ``set_adapter`` names it.  A method supplies its layer family
    (``_layer_types``), how to build a layer for a target
    (``_create_new_module``) or add an adapter to one it already built
    (``_add_to_layer``), and may find raw parameters to adapt
    (``_plan_parameter_targets``), adjust the stored config
    (``_prepare_config``), check a new adapter against the others
    (``_check_new_adapter_config``) or add parameters that train
    (``_extra_trainable_names``).

    ``C`` is the config class the method takes.  Parametrising the base —
    ``class FooModel(_BaseTuner[FooConfig], peft_type=...)`` — types the
    ``config`` every hook receives and sets ``_config_class`` to ``FooConfig``;
    a subclass of the bare base keeps the default ``_TargetedConfig`` and names
    ``_config_class`` itself.

    ``mixed=True`` in the class statement declares that the method's layers can share a
    module with another method's (``MixedModel`` hosts them); the declaration is the
    method's claim and ``test_mixed_model_contract`` is what holds it to it.  A
    method adds its own conditions through ``_mixed_refusal`` and ``_mixed_layer_refusal``.
    """

    #: The method's layer classes by the module type each wraps — its
    #: family root's table (``LoraLayer._layer_types``).
    _layer_types: ClassVar[dict[type[nn.Module], type[_BaseTunerLayer]]]
    #: The config class this tuner takes, e.g. ``LoraConfig``.
    _config_class: ClassVar[type[_TargetedConfig]]
    #: What a config that names no ``target_modules`` adapts, by the model's ``model_type``.
    _default_targets: ClassVar[Mapping[str, frozenset[str]]] = DEFAULT_LORA_TARGET_MODULES
    #: The raw parameters it adapts instead, for a model type whose weights are not layers'.
    _default_parameters: ClassVar[Mapping[str, frozenset[str]]] = DEFAULT_LORA_TARGET_PARAMETERS
    #: Whether the method's update is a term added to its layer's output (LoRA, LoHa, LoKr, AdaLoRA,
    #: SHiRA), so it commutes with another such term in a stack and may be merged without the layers
    #: beneath it.  A method that rotates, scales or reads the weight leaves it ``False``.  It is the
    #: method's claim; one of its layers may take it back (``_layer_adds_to_output``).
    _adds_to_output: ClassVar[bool] = False

    @override
    def __init_subclass__(
        cls, *, peft_type: PeftType | None = None, mixed: bool = False, **kwargs: object
    ) -> None:
        derived = _parametrised_config(cls)
        if derived is not None:
            named = cls.__dict__.get("_config_class", derived)
            if named is not derived:
                raise TypeError(
                    f"{cls.__name__} is parametrised by {derived.__name__} but names "
                    f"_config_class = {named.__name__}; give one"
                )
            cls._config_class = derived
        super().__init_subclass__(peft_type=peft_type, **kwargs)
        if mixed:
            if peft_type is None:
                raise TypeError(f"{cls.__name__} declares mixed=True without a peft_type")
            _MIXED_TUNERS[peft_type] = cls

    def __init__(
        self,
        model: nn.Module,
        peft_config: PeftConfig,
        adapter_name: str,
        low_cpu_mem_usage: bool = False,
        state_dict: dict[str, Tensor] | None = None,
    ) -> None:
        """Adapt ``model`` in place with ``peft_config``, building the method's layers as ``adapter_name``.

        Parameters
        ----------
        model : nn.Module
            The model to adapt.
        peft_config : PeftConfig
            What to adapt and how: the config class of this tuner's method.
        adapter_name : str
            Name of the adapter, the key in every one of its tables.
        low_cpu_mem_usage : bool, default=False
            The reference's option to build the adapter on the meta device; ``True`` raises
            ``NotImplementedError``.
        state_dict : dict of str to Tensor, optional
            The reference's option to match targets against state-dict keys rather than the
            model's modules; anything but ``None`` raises ``NotImplementedError``.

        Raises
        ------
        TypeError
            ``model`` is not a module or ``peft_config`` is another method's config.
        ValueError
            The adapter cannot be applied; ``model`` is left as it was.
        NotImplementedError
            ``low_cpu_mem_usage`` or ``state_dict`` holds a value the library cannot honour.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(f"model must be an nn.Module, got {type(model).__name__}")
        if not self._accepts(peft_config):
            kind = type(self)._config_class
            raise TypeError(f"config must be a {kind.__name__}, got {type(peft_config).__name__}")
        adapter_name = _check_adapter_name(adapter_name)
        earlier = self._adopted_configs(model, adapter_name)
        # By name, which a deep copy or a pickle of the model keeps; a model
        # adapted before keeps what it had before the first adapter.
        trainable_now = {
            name: param.requires_grad
            for name, param in model.named_parameters(remove_duplicate=False)
        }
        flags = model.__dict__.get(_FLAGS_KEY) if earlier is not None else None
        if flags is None:
            flags = trainable_now
        super().__init__(model, peft_config, adapter_name, low_cpu_mem_usage, state_dict)
        self.model = model
        self.peft_config: dict[str, PeftConfig] = {} if earlier is None else earlier
        self.active_adapter: str | list[str] = adapter_name
        self.targeted_module_names: list[str] = []
        self.targeted_parameter_names: list[str] = []
        self._requires_grad_before = flags
        held = [(slot, slot._state().active) for _, slot in _adapter_slots(model)]
        injected = self._inject(adapter_name, peft_config)
        # Kept without ``overwritten``: those are base weights an initialisation rewrote, which
        # may be the whole model, and a flow that undoes a built tuner builds it with a staged
        # config that rewrites none.
        self._constructed = _Construction(
            adapter_name,
            injected._replace(overwritten=[]),
            trainable_now,
            held,
            {k: v for k in ("peft_config", _FLAGS_KEY) if (v := model.__dict__.get(k)) is not None},
        )
        try:
            if earlier is not None:
                # The newest adapter is the one in use; a merged earlier one would hide it.
                self.unmerge_adapter()
            # Where ``get_peft_model_state_dict`` finds the config of a model
            # adapted in place, as the reference's does.
            model.peft_config = self.peft_config
            model.__dict__[_FLAGS_KEY] = flags
            self._mark_only_adapters_as_trainable()
        except BaseException:
            # A constructor that raises leaves the model it was given as it found it.
            self._undo_construction()
            _put_back(injected.overwritten)
            raise

    @override
    def _undo_construction(self) -> None:
        """Take out the adapter the constructor added and put back what it changed, and nothing more.

        The adapters a model held before stay, in use as they were, and their ``requires_grad``
        is as it was; the model's ``peft_config`` is the object it had, or none.  An earlier
        adapter the constructor unmerged stays unmerged: the same function, not the same bits.
        """
        built = self._constructed
        self._rollback(built.adapter_name, built.injected)
        for slot, active in built.active:
            slot._activate(active)
        model = self.model
        for name, param in model.named_parameters(remove_duplicate=False):
            param.requires_grad_(built.requires_grad[name])
        for name in ("peft_config", _FLAGS_KEY):
            if name in built.attributes:
                model.__dict__[name] = built.attributes[name]
            else:
                model.__dict__.pop(name, None)

    @property
    @override
    def active_adapters(self) -> list[str]:
        """The adapters the forward pass applies, as a list."""
        return _as_names(self.active_adapter)

    def _accepts(self, config: object) -> TypeIs[C]:
        """Whether ``config`` is an instance of the config class this tuner takes.

        ``C`` is erased at run time, so ``_config_class`` stands in for it; this is the one
        place the two are tied, and the checks that narrow a ``PeftConfig`` to ``C`` go through it.
        """
        return isinstance(config, type(self)._config_class)

    @classmethod
    def _adopted_configs(cls, model: nn.Module, adapter_name: str) -> dict[str, PeftConfig] | None:
        """The configs of the adapters ``model`` holds, if it already holds some of this method; else ``None``.

        A model adapted before takes the new adapter beside the ones it
        has, as the reference does when ``get_peft_model`` is called on it
        again, with the same warning; the new tuner then answers for all of
        them.

        Raises
        ------
        ValueError
            The model holds another method's adapters, or one named
            ``adapter_name``.
        """
        slots = _adapter_slots(model)
        if not slots:
            return None
        for key, slot in slots:
            # A family's layers share one table, which tells a layer's method.
            if isinstance(slot, _BaseTunerLayer) and slot._layer_types is not cls._layer_types:
                raise ValueError(
                    "Cannot combine adapters with different peft types: the model already holds "
                    f"{type(slot).__name__} (at {key!r}), which is not a layer of "
                    f"{cls.__name__}."
                )
        held = _held_names(model)
        known: dict[str, PeftConfig] = dict(model.__dict__.get("peft_config", {}))
        if adapter_name in held | set(known):
            raise ValueError(
                f"Adapter with name '{adapter_name}' already exists; the model holds "
                f"{sorted(held | set(known))}.  Pass another adapter_name to add a new one."
            )
        warnings.warn(
            "You are trying to modify a model with PEFT for a second time. If you want to reload "
            "the model with a different config, make sure to call `.unload()` before.",
            stacklevel=6,
        )
        return known

    # ── a method's hooks ──────────────────────────────────────────────────

    @classmethod
    def _prepare_config(cls, config: C, model: nn.Module) -> C:
        """The config to store: a copy, its default targets and ``"all-linear"`` spelled out."""
        return _stored_config(
            config,
            model,
            default_targets=cls._default_targets,
            default_parameters=cls._default_parameters,
            adapts_parameters=cls._adapts_parameters,
            adapted_linear=cls._adapted_linear,
        )

    @classmethod
    def _adapted_linear(cls, module: nn.Module) -> nn.Module | None:
        """The linear module ``module`` wraps, if it is a tuner layer around one.

        Read off ``_root()``: a layer standing on another method's layer wraps the user's linear
        module through it, and ``"all-linear"`` must reach that module as it reaches any other.
        """
        if isinstance(module, _BaseTunerLayer):
            base = module._root()
            return base if isinstance(base, nn.Linear) else None
        return None

    def _check_new_adapter_config(self, config: PeftConfig) -> None:
        """Raise ``ValueError`` if ``config`` cannot be added beside the adapters already held."""

    def _refuse_second_biased(self, config: PeftConfig) -> None:
        """Raise ``ValueError`` if ``config`` and the adapters held would train the bias of more than one.

        The trainable biases follow one adapter, so two adapters that ask for ``bias`` other
        than ``"none"`` cannot both have them.
        """
        biased = [name for name, held in self.peft_config.items() if _trains_bias(held)]
        if _trains_bias(config):
            biased.append("<new>")
        if len(biased) > 1:
            raise ValueError(
                f"{type(self).__name__} supports only 1 adapter with bias. When using multiple "
                "adapters, set bias to 'none' for all adapters."
            )

    @classmethod
    def _mixed_refusal(cls, config: C, *, stacked: bool) -> str | None:
        """Why ``config`` cannot be added to a mixed model, or ``None`` when it can.

        ``stacked`` says the adapter would land in a layer that stands on another method's.
        A method whose adapter reads or rewrites the base weight, or the data it is built from,
        gives the reason here; the default has none.  The text is the ``ValueError`` message
        ``MixedModel`` raises before it touches the model.
        """
        del config, stacked  # the default can always be mixed
        return None

    @classmethod
    def _layer_adds_to_output(cls, layer: _BaseTunerLayer) -> bool:
        """Whether ``layer``, one of this method's, adds a term to its output that does not depend on the weight beneath it.

        The class's declaration (``_adds_to_output``) unless the layer holds an adapter whose
        update reads the weight (LoRA's DoRA): its output then changes with whatever is folded
        beneath it, so it does not commute with a term merged on its own.
        """
        del layer  # the declaration is the method's, whatever the layer holds
        return cls._adds_to_output

    @classmethod
    def _mixed_layer_refusal(cls, layer: type[_BaseTunerLayer]) -> str | None:
        """Why the layer class ``layer`` of this method cannot be put in a mixed model, or ``None``."""
        del layer  # the default takes every layer class
        return None

    @classmethod
    @abstractmethod
    def _create_new_module(cls, config: C, adapter_name: str, target: _Target) -> nn.Module:
        """The layer that takes ``target``'s place."""

    @classmethod
    @abstractmethod
    def _add_to_layer(cls, config: C, adapter_name: str, target: _Target) -> None:
        """Give the layer ``target`` already is one more adapter."""

    @classmethod
    @abstractmethod
    @override
    def _extra_trainable_names(cls, model: nn.Module, config: PeftConfig) -> list[str]:
        """Parameters beyond the adapters' that train, by name under ``model`` (LoRA's biases)."""

    @classmethod
    @override
    def _require_adapter_state(cls, model: nn.Module, adapter_name: str) -> None:
        if not _tuner_layers(model):
            raise RuntimeError(
                f"adapter {adapter_name!r} has been merged or unloaded: the model holds no "
                f"{cls._config_class._peft_type} layer left to save or load"
            )

    @classmethod
    def _adapts_parameters(cls, config: C) -> bool:
        """Whether ``config`` names raw parameters to adapt.

        Then a config naming no ``target_modules`` adapts no module, rather
        than the model type's default ones.
        """
        del config  # the default adapts modules only
        return False

    @classmethod
    def _plan_parameter_targets(
        cls, model: nn.Module, config: C, claimed: set[str]
    ) -> list[_Target]:
        """The raw parameters ``config`` adapts, as targets that carry a ``parameter``.

        None by default: a method that adapts parameters finds them here.
        ``claimed`` holds the names of the modules already planned as
        modules — a module cannot be both.
        """
        del model, config, claimed  # the default has no parameter targets
        return []

    # ── injecting an adapter ──────────────────────────────────────────────

    @classmethod
    def _rewrites_base(cls, config: C) -> bool:
        """Whether building an adapter from ``config`` writes into the base weights (LoRA's PiSSA, OLoRA).

        Those writes happen as the layers are built, ahead of the tree being touched, so
        an injection that fails afterwards has to put the values back (``_Injected``).
        """
        del config  # the default leaves the base as it is
        return False

    def _inject(self, adapter_name: str, config: C) -> _Injected:
        """Plan, then apply, ``config`` as adapter ``adapter_name``; the model is as it was on failure.

        Every adapter enters a model here, so this is where its start meets the base weights: a
        layer that is merged holds the sum of the weights and the adapters folded into them, and
        an adapter that is derived from a weight (a factorisation, a norm, an identity) must read
        the weights as they were.  The merged layers on the modules the adapter reaches are held
        unmerged while it is built and folded again after, the same adapters in the same order
        (``_unmerged``).
        """
        model = self.model
        stored = self._prepare_config(config, model)
        self._check_new_adapter_config(stored)
        targets = self._plan_targets(model, stored)
        saved = _plan_modules_to_save(model, stored)
        # After planning, so a layer that refuses the config says why in its own words.
        if self._rewrites_base(stored):
            self._refuse_beside_others(adapter_name)
        _warn_unused_patterns(stored, [target.full_name for target in targets])
        # The caller's config: the stored one may hold exclusions the defaults added.
        _warn_unused_exclusions(model, config)
        _warn_unmatched_targets(config, targets)
        merged = _merged_layers(model, (target.key for target in targets))
        with _unmerged([layer for _, layer in merged]):
            return self._build(adapter_name, stored, targets, saved)

    def _build(
        self, adapter_name: str, stored: C, targets: list[_Target], saved: list[str]
    ) -> _Injected:
        """Build the planned adapter into the tree, undoing it all if any step fails."""
        model = self.model
        # Everything new to the tree is built before the first change to it; an
        # initialisation that rewrites the base weights is the one thing built
        # in place, so its targets' values are kept.
        rewrites = self._rewrites_base(stored)
        if rewrites:
            self._refuse_shared_weights(targets)
        kept = _values_of(t.module for t in targets) if rewrites else []
        try:
            placements = self._new_slots(stored, adapter_name, targets, saved)
        except BaseException:
            _put_back(kept)
            raise
        injected = _Injected(
            placements, kept, (len(self.targeted_module_names), len(self.targeted_parameter_names))
        )
        self.peft_config[adapter_name] = stored
        try:
            self._attach_adapter(stored, adapter_name, targets, saved, placements)
            # A slot new to the tree began with its one adapter active.
            for _, slot in _adapter_slots(model):
                slot._activate(self.active_adapter)
            # The one place an adapter's dtype is settled, whatever its layer allocated: a
            # method cannot leave half precision on a half-precision base by accident.
            for _, layer in _tuner_layers(model):
                layer._widen_adapter(adapter_name)
                _set_training(layer, [adapter_name], not stored.inference_mode)
        except BaseException:
            self._rollback(adapter_name, injected)
            raise
        for target in targets:
            names = (
                self.targeted_module_names
                if target.parameter is None
                else self.targeted_parameter_names
            )
            if target.full_name not in names:
                names.append(target.full_name)
        return injected

    def _refuse_beside_others(self, adapter_name: str) -> None:
        """Refuse to rewrite base weights in a model that holds adapters, whose outputs would change."""
        held = sorted(_held_names(self.model) | set(self.peft_config))
        if held:
            raise ValueError(
                f"cannot add adapter {adapter_name!r}: it cannot start an adapter beside another "
                f"one, since its initialisation rewrites the base weights that {held} and the "
                "base model compute with; make it the first adapter, on a model that holds none, "
                "or give it another init_lora_weights"
            )

    def _refuse_shared_weights(self, targets: list[_Target]) -> None:
        """Refuse to rewrite a weight another module uses: the change would reach that one too."""
        paths = _parameter_paths(self.model)
        for target in targets:
            base = (
                target.module.get_base_layer()
                if isinstance(target.module, _BaseTunerLayer)
                else target.module
            )
            weight = getattr(base, "weight", None)
            if weight is None:
                continue
            others = [p for p in paths[id(weight)] if not p.startswith(f"{target.key}.")]
            if others:
                raise ValueError(
                    f"this initialisation rewrites the weight of {target.key!r}, which "
                    f"{', '.join(map(repr, others))} shares, and would change that module too; "
                    "untie the two first, or use another init_lora_weights"
                )

    def _new_slots(
        self, config: C, adapter_name: str, targets: list[_Target], saved: list[str]
    ) -> list[_Placement]:
        """The slots the adapter adds to the tree, built and not yet placed.

        One per module: where several parameters of a module are adapted
        the later layers wrap the earlier ones, and the outermost is placed.
        """
        outermost: dict[str, _Placement] = {}
        for target in targets:
            if target.layer is None:
                continue
            earlier = outermost.get(target.key)
            below = target if earlier is None else target._replace(module=earlier.slot)
            original = target.module if earlier is None else earlier.original
            slot = self._create_new_module(config, adapter_name, below)
            outermost[target.key] = _Placement(target.key, slot, original)
        placements = list(outermost.values())
        for key in saved:
            held = self.model.get_submodule(key)
            if not isinstance(held, ModulesToSaveWrapper):
                placements.append(_Placement(key, ModulesToSaveWrapper(held, adapter_name), held))
        return placements

    def _attach_adapter(
        self,
        config: C,
        adapter_name: str,
        targets: list[_Target],
        saved: list[str],
        placements: list[_Placement],
    ) -> None:
        """Give the adapter to the slots that exist, then put the new slots in the tree."""
        for target in targets:
            if target.layer is None:
                self._add_to_layer(config, adapter_name, target)
        for key in saved:
            wrapper = self.model.get_submodule(key)
            if isinstance(wrapper, ModulesToSaveWrapper):
                wrapper.update(adapter_name)
        for placement in placements:
            _set_submodule(self.model, placement.key, placement.slot)

    def _rollback(self, adapter_name: str, injected: _Injected) -> None:
        """Take ``injected`` back out: the adapter out of the tree, the base weights and the targeted names as they were."""
        self._withdraw(adapter_name, injected.placements)
        _put_back(injected.overwritten)
        modules, parameters = injected.targeted
        del self.targeted_module_names[modules:]
        del self.targeted_parameter_names[parameters:]

    def _withdraw(self, adapter_name: str, placements: list[_Placement]) -> None:
        """Undo a failed ``_inject``: the adapter out of every slot, the new slots out of the tree."""
        model = self.model
        for _, slot in _adapter_slots(model):
            slot.delete_adapter(adapter_name)
        _unplace(model, placements)
        self.peft_config.pop(adapter_name, None)

    @classmethod
    def _plan_targets(cls, model: nn.Module, config: C) -> list[_Target]:
        targets = [cls._target_for(key, module) for key, module in _selected_modules(model, config)]
        targets += cls._plan_parameter_targets(model, config, {t.key for t in targets})
        if not targets:
            raise _not_found(config)
        return targets

    @classmethod
    def _target_for(cls, key: str, module: nn.Module) -> _Target:
        if isinstance(module, tuple(cls._layer_types.values())):
            return _Target(key, module, None)
        return _Target(key, module, cls._target_layer(key, module))

    @classmethod
    def _target_layer(cls, key: str, module: nn.Module) -> type[_BaseTunerLayer]:
        for kind in type(module).__mro__:
            layer = cls._layer_types.get(kind)
            if layer is not None:
                return layer
        supported = ", ".join(f"nn.{k.__name__}" for k in cls._layer_types)
        raise ValueError(
            f"Target module {key} ({type(module).__name__}) is not supported. "
            f"Currently, only {supported} is supported."
        )

    @override
    def add_adapter(self, adapter_name: str, config: PeftConfig) -> None:
        """Add an adapter beside the ones the model holds.

        The new adapter starts frozen and inactive: the forward pass keeps
        applying the adapters it applied, and every parameter keeps the
        ``requires_grad`` it had.  ``set_adapter`` switches to it.  A
        module an earlier adapter already wraps takes the new one beside
        it; any other target is wrapped.  The model is left as it was if
        the adapter cannot be added.

        Layers that hold merged adapters stay merged, bit for bit, and the
        adapter starts from the weights as they were before the merge, as it
        would on the unmerged model.  An initialisation that writes the base
        weights (PiSSA, OLoRA, LoRA-GA, Astra) is refused here: it would change
        what the adapters held compute, so it can only be the first adapter.

        Parameters
        ----------
        adapter_name : str
            Name of the new adapter; unique among the model's adapters.
        config : PeftConfig
            What to adapt and how — the config class of this tuner's method.

        Raises
        ------
        ValueError
            The name is taken or malformed, the config is another
            method's, no module matches it, it cannot sit beside the
            adapters held (two adapters training biases), or its
            initialisation writes the base weights.
        TypeError
            ``config`` is not an adapter config.
        """
        self._add_adapter(adapter_name, config)

    @override
    def _add_adapter(self, adapter_name: str, config: PeftConfig) -> _TakeBack:
        adapter_name = self._admit(adapter_name, config)
        assert self._accepts(config)  # _admit checked the class
        injected = self._inject(adapter_name, config)
        self.set_requires_grad(adapter_name, False)
        return partial(self._rollback, adapter_name, injected)

    def inject_adapter(
        self,
        model: nn.Module,
        adapter_name: str,
        autocast_adapter_dtype: bool = True,
        low_cpu_mem_usage: bool = False,
        state_dict: dict[str, Tensor] | None = None,
    ) -> None:
        """Build the layers of adapter ``adapter_name`` into ``model``, from the config ``peft_config`` holds for it.

        The reference's spelling of what ``add_adapter`` does: the config is not an argument but
        is read from ``peft_config[adapter_name]``, which the caller has set.  The adapter is added
        as ``add_adapter`` adds it (one path): beside the adapters held, frozen and inactive, with
        merged layers left merged and the new adapter built from the weights as they were; a
        failure leaves the model as it was and ``peft_config[adapter_name]`` as the caller set it.
        On success ``peft_config[adapter_name]`` is the stored config (its default targets
        spelled out), not the object the caller set.

        Parameters
        ----------
        model : nn.Module
            The model to adapt; this tuner's own ``model``.
        adapter_name : str
            Name of the adapter, with its config in ``peft_config`` and no layer of it in the model yet.
        autocast_adapter_dtype : bool, default=True
            The reference's option to keep a half-precision base's adapter in its own dtype;
            ``False`` raises ``NotImplementedError``.
        low_cpu_mem_usage : bool, default=False
            The reference's option to build the adapter on the meta device; ``True`` raises
            ``NotImplementedError``.
        state_dict : dict of str to Tensor, optional
            The reference's option to match targets against state-dict keys rather than the
            model's modules; anything but ``None`` raises ``NotImplementedError``.

        Raises
        ------
        ValueError
            ``model`` is not this tuner's model, ``peft_config`` has no entry for
            ``adapter_name``, the model already holds an adapter of that name, or the adapter
            cannot be applied (as in ``add_adapter``).
        TypeError
            The config set is not a config of this tuner's method.
        NotImplementedError
            ``autocast_adapter_dtype``, ``low_cpu_mem_usage`` or ``state_dict`` holds a value the
            library cannot honour.

        Examples
        --------
        >>> import lucid.nn as nn
        >>> from lucid.peft import LoraConfig, LoraModel
        >>> net = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
        >>> tuner = LoraModel(net, LoraConfig(r=2, target_modules=["0"]), "default")
        >>> tuner.peft_config["two"] = LoraConfig(r=2, target_modules=["1"])
        >>> tuner.inject_adapter(net, "two")
        >>> sorted(tuner.targeted_module_names), tuner.active_adapters
        (['0', '1'], ['default'])
        """
        where = f"{type(self).__name__}.inject_adapter"
        refuse_build_options(
            where,
            autocast_adapter_dtype=autocast_adapter_dtype,
            low_cpu_mem_usage=low_cpu_mem_usage,
        )
        refuse_value(where, "state_dict", state_dict, None, NO_STATE_DICT_MATCHING)
        if model is not self.model:
            raise ValueError(f"{where} adapts the model this tuner holds, not another module")
        adapter_name = _check_adapter_name(adapter_name)
        if adapter_name in _held_names(self.model):
            raise ValueError(f"Adapter with name '{adapter_name}' already exists in the model.")
        # ``_add_adapter`` takes the config as an argument and finds its name free.
        staged = self.peft_config.pop(adapter_name, None)
        if staged is None:
            raise ValueError(
                f"{where} builds {adapter_name!r} from peft_config[{adapter_name!r}], which is "
                f"not set; the tuner holds {sorted(self.peft_config)}"
            )
        try:
            self._add_adapter(adapter_name, staged)
        except BaseException:
            self.peft_config[adapter_name] = staged
            raise

    # ── switching, freezing, deleting ─────────────────────────────────────

    def _check_weighted_sources(
        self, adapters: list[str], weights: list[float], adapter_name: str
    ) -> str:
        """The name of an adapter to be combined from ``adapters``, once the sources are checked.

        The rules every ``add_weighted_adapter`` shares: a free, well-formed name; sources that
        exist, one weight each; and no ``modules_to_save`` module trained by two sources (two
        copies of one module cannot be averaged).
        """
        adapter_name = _check_adapter_name(adapter_name)
        if adapter_name in self.peft_config:
            raise ValueError(f"Adapter with name '{adapter_name}' already exists.")
        if not adapters:
            raise ValueError(f"Found no adapter matching the names in {adapters}")
        for name in adapters:
            if name not in self.peft_config:
                raise ValueError(f"Adapter {name} does not exist")
        if len(weights) != len(adapters):
            raise ValueError(
                f"add_weighted_adapter needs one weight per adapter, got {len(weights)} "
                f"weights for {len(adapters)} adapters"
            )
        for key, wrapper in _named(self.model, ModulesToSaveWrapper):
            holders = [name for name in adapters if name in wrapper.modules_to_save]
            if len(holders) > 1:
                raise ValueError(
                    "Cannot add weighted adapters if they target the same module with "
                    f"modules_to_save, but {key!r} is trained by {holders}."
                )
        return adapter_name

    def _add_combined_adapter(
        self, adapter_name: str, config: PeftConfig, fill: Callable[[], None]
    ) -> None:
        """Add ``adapter_name``, then ``fill`` it from other adapters; taken back out if ``fill`` fails.

        A half-filled adapter must not stay behind under a name that looks complete.
        """
        with self._adding(adapter_name, config):
            fill()

    @override
    def set_adapter(self, adapter_name: str | list[str], inference_mode: bool = False) -> None:
        """Apply the named adapter(s) in the forward pass, and train exactly those.

        Every other adapter is frozen; the activated ones train unless
        ``inference_mode``.  A merged layer is unmerged first.  Layers that
        hold none of the named adapters run their base alone.  The
        parameters ``bias`` makes trainable follow the adapter that asked
        for them.

        Parameters
        ----------
        adapter_name : str or list of str
            The adapter, or adapters, to apply.
        inference_mode : bool, default=False
            Freeze the activated adapters too.

        Raises
        ------
        ValueError
            A name is not one of the model's adapters, or two named
            adapters train the same ``modules_to_save`` module.
        """
        names = _as_names(adapter_name)
        self._require_known(names)
        slots = _adapter_slots(self.model)
        for _, slot in slots:
            slot._check_activation(names)
        for _, slot in slots:
            slot.set_adapter(adapter_name, inference_mode)
        self.active_adapter = adapter_name if isinstance(adapter_name, str) else [*adapter_name]
        params = dict(self.model.named_parameters())
        for held, config in self.peft_config.items():
            on = held in names and not inference_mode
            for extra in self._extra_trainable_names(self.model, config):
                params[extra].requires_grad_(on)

    @override
    def set_requires_grad(
        self, adapter_names: str | Sequence[str], requires_grad: bool = True
    ) -> None:
        """Enable or disable gradients on the parameters of the named adapter(s).

        Raises
        ------
        ValueError
            A name is not one of the model's adapters.
        """
        names = _as_names(adapter_names)
        self._require_known(names)
        for _, slot in _adapter_slots(self.model):
            slot.set_requires_grad(names, requires_grad)

    @override
    def delete_adapter(self, adapter_name: str) -> None:
        """Remove an adapter: its parameters, its config, its ``modules_to_save`` copies.

        If it was active, the adapters still active stay so; when none
        remain the first of the others (by name) takes over, with a
        warning, and trains.  Deleting the last adapter leaves the layers
        in the model, applying nothing; ``unload()`` removes them.

        Raises
        ------
        ValueError
            The adapter does not exist, or it is merged — unmerge first.
        """
        if adapter_name not in self.peft_config:
            raise ValueError(f"Adapter {adapter_name} does not exist")
        merged = {name for _, layer in _tuner_layers(self.model) for name in layer.merged_adapters}
        if adapter_name in merged:
            raise ValueError(
                f"Cannot delete adapter(s) [{adapter_name!r}] while they are merged. "
                "Please unmerge them first."
            )
        del self.peft_config[adapter_name]
        for _, slot in _adapter_slots(self.model):
            slot.delete_adapter(adapter_name)
        active = self.active_adapters
        if adapter_name not in active:
            return
        remaining = [name for name in active if name != adapter_name]
        if not remaining and self.peft_config:
            successor = sorted(self.peft_config)[0]
            warnings.warn(
                f"Adapter {adapter_name} was active which is now deleted. "
                f"Setting active adapter to {successor}.",
                stacklevel=3,
            )
            remaining = [successor]
        self.set_adapter(remaining[0] if len(remaining) == 1 else remaining)

    def _mark_only_adapters_as_trainable(self) -> None:
        model = self.model
        trainable: set[int] = set()
        params = dict(model.named_parameters())
        for name in self.active_adapters:
            config = self.peft_config[name]
            if config.inference_mode:
                continue
            for _, slot in _adapter_slots(model):
                trainable.update(id(p) for p in slot._adapter_parameters(name))
            trainable.update(id(params[n]) for n in self._extra_trainable_names(model, config))
        for param in model.parameters():
            param.requires_grad_(id(param) in trainable)

    @override
    def _mixed_batch(
        self, adapter_names: Sequence[str], num_beams: int = 1
    ) -> AbstractContextManager[None]:
        """A context in which each batch row goes through the adapter ``adapter_names`` names for it.

        Only a method that can answer it implements this (LoRA).

        Raises
        ------
        NotImplementedError
            This method cannot route the rows of a batch to different adapters.
        """
        del adapter_names, num_beams
        raise NotImplementedError(
            f"{type(self).__name__} cannot send the rows of a batch through different adapters"
        )

    @override
    def forward(self, *args: object, **kwargs: object) -> object:
        """Call the adapted model; its adapter layers do their work inside the call."""
        return self.model(*args, **kwargs)

    # ── merging and unloading ─────────────────────────────────────────────

    def _mergeable_layers(self) -> list[tuple[str, _BaseTunerLayer]]:
        """The tuner layers, after refusing any whose base weight another module shares."""
        layers = _tuner_layers(self.model)
        paths = _parameter_paths(self.model)
        for key, layer in layers:
            for leaf, param in layer._merge_targets().items():
                own = _join(key, leaf)
                others = [path for path in paths[id(param)] if path != own]
                if others:
                    raise RuntimeError(
                        f"cannot merge into {own}: the same Parameter is also "
                        f"{', '.join(others)}, which merging would change too — keep this "
                        "adapter unmerged, or untie the weight first"
                    )
        return layers

    def _merge_order(
        self, layers: list[tuple[str, _BaseTunerLayer]]
    ) -> list[tuple[str, _BaseTunerLayer]]:
        """``layers`` in the order they are merged: the tree's, outermost first, unless a tuner says otherwise.

        One method's layers do not stand on each other, so none is merged before another.  A
        tuner whose layers stack (``MixedModel``) puts each module's layers lowest first: a
        layer's update is computed from the weight the layers beneath it have left.
        """
        return layers

    def merge_adapter(
        self, adapter_names: list[str] | None = None, safe_merge: bool = False
    ) -> None:
        r"""Fold adapter updates into their base weights, keeping the adapter layers.

        A merged model runs at the base model's cost; ``unmerge_adapter``
        takes the updates out again.  Every refusal is made before any
        weight is written: nothing is merged if a layer's base weight is
        shared with another module (a tied LM head — merging would change
        that module too) or if the adapter is disabled.

        Merging some of the active adapters leaves the others applying: a merged
        layer runs its folded weights and then the active adapters it has not
        folded, so the model computes what it did unmerged.  The reference runs a
        merged layer's base alone, which drops the others; Lucid departs from that
        on purpose (LCD-971).  Merging an adapter that is not active adds it: the
        layers then run the weights with it folded in and the active adapters they
        have not folded (the base with that adapter alone, in the reference).  A
        method whose adapters do not compute the same function once split refuses
        it: those that apply in order (OFT, BOFT, HRA, RoAd's ``road_2`` and
        ``road_4``, MiSS / Bone's ``bat``) take only the first of the active
        adapters, in their order; a LoRA layer refuses to fold some adapters while
        a DoRA one stays unmerged; LN tuning, which runs one adapter's copy at a
        time, refuses to fold an active adapter while another is active.

        Parameters
        ----------
        adapter_names : list of str, optional
            Adapters to merge; the active ones by default.  A layer holding
            only some of them merges those.
        safe_merge : bool, default=False
            Check every merged weight for NaN / inf before writing any.

        Raises
        ------
        RuntimeError
            A base weight is shared with another module, or the adapter is
            disabled (inside ``disable_adapter()``).
        ValueError
            A name is not one of the model's adapters, ``safe_merge`` found a
            non-finite merged weight, or a layer's method cannot go on applying
            the active adapters that stay unmerged.

        Examples
        --------
        >>> import lucid
        >>> import lucid.nn as nn
        >>> from lucid.peft import LoraConfig, get_peft_model
        >>> config = LoraConfig(r=2, target_modules=["0"], init_lora_weights=False)
        >>> peft = get_peft_model(nn.Sequential(nn.Linear(4, 4)), config)
        >>> peft.add_adapter("two", config)
        >>> peft.base_model.set_adapter(["default", "two"])
        >>> x = lucid.randn(3, 4)
        >>> both = peft(x)
        >>> peft.base_model.merge_adapter(adapter_names=["default"])
        >>> peft.base_model.model[0].merged_adapters
        ['default']
        >>> bool(lucid.allclose(peft(x), both, atol=1e-5))   # "two" still applies
        True
        """
        self._merge(adapter_names, safe_merge, keeps_layers=True)

    def _merge(
        self, adapter_names: list[str] | None, safe_merge: bool, *, keeps_layers: bool
    ) -> None:
        """Fold ``adapter_names`` into the layers' base weights: ``merge_adapter``, and the first half of ``merge_and_unload``.

        ``keeps_layers`` says the layers stay, so what is merged must leave them computing the
        function they did (``_check_partial_merge``).  ``merge_and_unload`` drops them: the
        weights alone are what the names ask for, whatever is not named.
        """
        names = self.active_adapters if adapter_names is None else list(adapter_names)
        self._require_known(names)
        pending = []
        for _, layer in self._merge_order(self._mergeable_layers()):
            held = [name for name in names if name in layer._adapter_names()]
            adapters = layer._pending_merges(held)
            if keeps_layers:
                layer._check_partial_merge(adapters)
            pending.append((layer, held, adapters))
        if safe_merge:
            for layer, _, adapters in pending:
                for adapter in adapters:
                    layer._check_finite_merge(adapter)
        for layer, held, _ in pending:
            if held:
                layer.merge(adapter_names=held)

    def unmerge_adapter(self) -> None:
        """Take every merged adapter update back out of its base weight."""
        for _, layer in _tuner_layers(self.model):
            if layer.merged:
                layer.unmerge()

    def _unload(self, keep_trained: bool) -> nn.Module:
        model = self.model
        for key, slot in _outermost_slots(model):
            _set_submodule(model, key, slot._unwrap(keep_trained))
        for name, param in model.named_parameters(remove_duplicate=False):
            before = self._requires_grad_before.get(name)
            if before is not None:
                param.requires_grad_(before)
        if "peft_config" in model.__dict__:
            del model.peft_config
        model.__dict__.pop(_FLAGS_KEY, None)
        return model

    @override
    def merge_and_unload(
        self,
        progressbar: bool = False,
        safe_merge: bool = False,
        adapter_names: list[str] | None = None,
    ) -> nn.Module:
        r"""Merge the adapters into the base weights and return the plain model.

        Each adapter layer is replaced by its merged base module — the base
        model's own module, holding its own ``Parameter`` objects — and each
        ``modules_to_save`` entry by the trained copy of the adapter named (the
        active one by default; the original when it has none).  Adapters not merged are
        dropped with their layers.  Every base parameter gets back the
        ``requires_grad`` it had before injection.

        Parameters
        ----------
        progressbar : bool, default=False
            Accepted for the reference's signature; there is no progress bar.
        safe_merge : bool, default=False
            Check every merged weight for NaN / inf before writing any.
        adapter_names : list of str, optional
            Adapters to merge; the active ones by default.

        Returns
        -------
        nn.Module
            The model, merged, with no adapter layer left in it.

        Raises
        ------
        RuntimeError
            A base weight is shared with another module, or a
            ``modules_to_save`` module shared one (its trained copy would
            break the tie).
        ValueError
            Two of ``adapter_names`` train the same ``modules_to_save`` module.
        """
        del progressbar  # the reference's signature; nothing to report progress on
        self._refuse_untying()
        # ``adapter_names`` also says whose trained copy each ``modules_to_save`` module keeps.
        saved = (
            []
            if adapter_names is None
            else [s for _, s in _adapter_slots(self.model) if isinstance(s, ModulesToSaveWrapper)]
        )
        for wrapper in saved:  # two of them holding copies is refused before anything is merged
            wrapper._check_activation(adapter_names or [])
        self._merge(adapter_names, safe_merge, keeps_layers=False)
        for wrapper in saved:
            wrapper._activate(adapter_names or [])
        return self._unload(keep_trained=True)

    def _refuse_untying(self) -> None:
        """Refuse to swap in a trained copy of a module whose weight another module shares.

        The copy trained apart from the tie, so the merged model would hold
        two different tensors under names the base model ties into one —
        and a loader that re-ties them (the zoo's ``from_pretrained``)
        keeps whichever it reads last.
        """
        paths = _parameter_paths(self.model)
        for key, wrapper in _named(self.model, ModulesToSaveWrapper):
            tied = _shared_outside(paths, key, wrapper.original_module)
            if tied:
                raise RuntimeError(
                    f"cannot merge_and_unload: modules_to_save {key!r} was trained apart from "
                    f"{', '.join(tied)}, which it shares a weight with; the merged model would "
                    "hold two tensors where the base ties one.  Keep the adapter "
                    "(save_pretrained / PeftModel.from_pretrained), or untie the weight before "
                    "injecting"
                )

    @override
    def unload(self) -> nn.Module:
        """Remove every adapter without merging and return the original model.

        Every adapter layer is replaced by the module it wrapped (a merged
        one is unmerged first), every ``modules_to_save`` entry by its
        original module, and every base parameter gets back the
        ``requires_grad`` it had before injection.
        """
        return self._unload(keep_trained=False)

    @override
    def enable_adapter_layers(self) -> None:
        """Apply the adapter again after ``disable_adapter_layers``."""
        for _, slot in _adapter_slots(self.model):
            slot.enable_adapters(True)

    @override
    def disable_adapter_layers(self) -> None:
        """Run the base model alone: adapter updates off, original ``modules_to_save``."""
        for _, slot in _adapter_slots(self.model):
            slot.enable_adapters(False)

    def supports_lora_conversion(self, adapter_name: str = "default") -> bool:
        """Whether every adapted layer in this tuner supports conversion to LoRA."""
        return all(
            module.supports_lora_conversion(adapter_name)
            for module in self.modules()
            if isinstance(module, _BaseTunerLayer)
        )


def _warn_unused_patterns(config: PeftConfig, names: list[str]) -> None:
    """Warn, as the reference does, of ``rank_pattern`` / ``alpha_pattern`` keys that reach nothing."""
    for field in ("rank_pattern", "alpha_pattern"):
        patterns: Mapping[str, object] = getattr(config, field, None) or {}
        unused = sorted(
            key for key in patterns if not any(re.match(rf"(.*\.)?({key})$", n) for n in names)
        )
        if unused:
            warnings.warn(
                f"The following {field} keys did not match any targeted module or parameter and "
                f"were ignored: {unused}.",
                RuntimeWarning,
                stacklevel=4,
            )


def _warn_unused_exclusions(model: nn.Module, config: _TargetedConfig) -> None:
    """Warn, as the reference does, of an ``exclude_modules`` that left no module of ``model`` out.

    Its condition is for the field as a whole: a module kept out by ``modules_to_save`` counts
    as an exclusion, and one unused entry beside a used one says nothing.
    """
    excluded = config.exclude_modules
    if not excluded or any(_excluded(config, key) for key, _ in _outside_slots(model) if key):
        return
    unused = excluded if isinstance(excluded, str) else sorted(excluded)
    warnings.warn(
        f"No module was excluded: exclude_modules={unused!r} matched no module of the model.",
        stacklevel=4,
    )


def _warn_unmatched_targets(config: _TargetedConfig, targets: list[_Target]) -> None:
    """Warn, as the reference does, when only parameters were adapted and ``target_modules`` matched none."""
    wanted = config.target_modules
    if wanted and all(target.parameter is not None for target in targets):
        unused = wanted if isinstance(wanted, str) else sorted(wanted)
        warnings.warn(
            f"target_modules={unused!r} were set but no module was matched.",
            RuntimeWarning,
            stacklevel=4,
        )


def _held_names(model: nn.Module) -> set[str]:
    """The names of the adapters the layers and slots of ``model`` hold."""
    return {name for _, slot in _adapter_slots(model) for name in slot._adapter_names()}


def _trains_bias(config: PeftConfig) -> bool:
    """Whether ``config`` asks for biases to train: a ``bias`` field other than ``"none"``."""
    return getattr(config, "bias", "none") != "none"


def _parametrised_config(tuner: type[_BaseTuner]) -> type[_TargetedConfig] | None:
    """The config class ``tuner`` names by parametrising ``_BaseTuner`` (or a subclass of it), if it does.

    A type variable is not a class: ``_ConfigTuner[C]`` passes its own ``C`` on and names
    nothing, so only the subclass that fills it in sets ``_config_class``.

    Raises
    ------
    TypeError
        The argument is a class that is not a ``_TargetedConfig``.
    """
    for base in get_original_bases(tuner):
        origin = get_origin(base)
        if not (isinstance(origin, type) and issubclass(origin, _BaseTuner)):
            continue
        for argument in get_args(base)[:1]:
            if not isinstance(argument, type):
                continue
            if not issubclass(argument, _TargetedConfig):
                raise TypeError(
                    f"{tuner.__name__} is parametrised by {argument.__name__}, "
                    "which is not a _TargetedConfig"
                )
            return argument
    return None
