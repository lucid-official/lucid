"""``LoraModel``: the LoRA half of a tuner — its layers, ranks, trainable biases and weighted adapters.

Everything that is not LoRA — planning, applying, freezing, switching,
merging, unloading — is ``_BaseTuner``'s, in ``lucid.peft.tuners._tuner``.
"""

import dataclasses
import functools
import operator
import warnings
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import ClassVar, Literal, TypedDict, override

import lucid
import lucid.nn as nn
from lucid.peft._config import PeftConfig, PeftType, _TargetedConfig
from lucid.peft._errors import NoMatchingPeftModuleError
from lucid.peft._adapter_file import _AdapterFile
from lucid.peft._modules_to_save import ModulesToSaveWrapper
from lucid.peft._slots import _AdapterSlot, _outside_slots
from lucid.peft._targeting import _pattern_value
from lucid.peft.tuners._layer import _BaseTunerLayer, _join, _tuner_layers
from lucid.peft.tuners._plan import _named, _Target
from lucid.peft.tuners._tuner import _BaseTuner
from lucid.peft.tuners.lora._config import LoraConfig
from lucid.peft.tuners.lora._inits import _Init
from lucid.peft.tuners.lora._layer import (
    _QUANTIZED_LINEAR_TYPES,
    Linear,
    LoraLayer,
    QuantizedLinear,
)
from lucid.peft.tuners.lora._mixed import _MixedBatch
from lucid.peft.tuners.lora._mutated_init import _SubtractsInit
from lucid.peft.tuners.lora._merging import _Combination, _CombinationType, _MergeOptions
from lucid.peft.tuners.lora._parameter import ParamWrapper
from lucid.peft.tuners.lora._subconfigs import ArrowConfig
from lucid.peft.tuners.lora._task_vectors import _SignElection


def _as_lora(config: PeftConfig) -> LoraConfig:
    # ``_BaseTuner`` has checked it against ``_config_class``.
    assert isinstance(config, LoraConfig)
    return config


def _wrapper_of(module: nn.Module, parameter: str) -> ParamWrapper | None:
    """The wrapper among ``module``'s nested ``ParamWrapper``\\ s that adapts ``parameter``."""
    while isinstance(module, ParamWrapper):
        if module.parameter_name == parameter:
            return module
        module = module.base_layer
    return None


def _parameter_targets(model: nn.Module, names: list[str], claimed: set[str]) -> list[_Target]:
    """A target for each raw parameter named by ``names``: its dotted name equals one or ends with ``"." + name``.

    The module that holds the parameter is the target's ``module`` — the
    wrapper already adapting it for an earlier adapter, or else the
    outermost of the wrappers adapting its other parameters, or else the
    module itself.  The top-level module's own parameters cannot be
    adapted (the wrapper would have to hold itself), and neither can a
    parameter of a module the config adapts as a module.
    """
    wanted = sorted(set(names))
    targets: list[_Target] = []
    for key, module in _outside_slots(model):
        if isinstance(module, _BaseTunerLayer):
            holder = module.get_base_layer()
        elif isinstance(module, _AdapterSlot):
            continue  # a modules_to_save copy trains whole
        else:
            holder = module
        for parameter, _ in holder.named_parameters(recurse=False):
            full = _join(key, parameter)
            if not any(full == name or full.endswith(f".{name}") for name in wanted):
                continue
            if not key:
                raise ValueError(
                    f"Targeting an nn.Parameter on the top-level module is not supported "
                    f"(parameter '{parameter}')."
                )
            if key in claimed or (
                isinstance(module, _BaseTunerLayer) and not isinstance(module, ParamWrapper)
            ):
                raise ValueError(
                    f"Trying to wrap the nn.Parameter {full!r} of {type(holder).__name__} "
                    f"{key!r}, which is also adapted as a module; target it either through "
                    "`target_modules` or through `target_parameters`, not both."
                )
            existing = _wrapper_of(module, parameter)
            targets.append(
                _Target(key, module, ParamWrapper, parameter)
                if existing is None
                else _Target(key, existing, None, parameter)
            )
    return targets


class _LayerArguments(TypedDict):
    """What a LoRA layer is told of an adapter: ``update_layer``'s hyper-parameters."""

    r: int
    lora_alpha: float
    lora_dropout: float
    init_lora_weights: bool | str
    use_rslora: bool
    use_dora: bool
    lora_bias: bool
    arrow_config: ArrowConfig | None


def _layer_arguments(config: LoraConfig, key: str) -> _LayerArguments:
    return _LayerArguments(
        r=_pattern_value(config.rank_pattern, key, config.r),
        lora_alpha=_pattern_value(config.alpha_pattern, key, config.lora_alpha),
        lora_dropout=config.lora_dropout,
        init_lora_weights=config.init_lora_weights,
        use_rslora=config.use_rslora,
        use_dora=config.use_dora,
        lora_bias=config.lora_bias,
        arrow_config=config.arrow_config,
    )


def _fill_bias(layer: Linear, target: str, adapters: list[str], weights: list[float]) -> None:
    """Make the bias of ``target`` the weighted sum of the scaled biases of ``adapters``."""
    bias = layer.lora_B[target].bias
    if bias is None:
        return
    total = lucid.zeros_like(bias)
    for name, weight in zip(adapters, weights, strict=True):
        source = layer.lora_B[name].bias if name in layer.lora_B else None
        if source is not None:
            total += weight * layer.scaling[name] * source.to(total.dtype)
    bias.copy_(total)


class LoraModel(_SubtractsInit, _BaseTuner, peft_type=PeftType.LORA, mixed=True):
    r"""A model with LoRA layers put into it, and the tools to take them out.

    Construction replaces each module ``config`` selects with a LoRA layer
    around it — :class:`~lucid.peft.tuners.lora.Linear`, ``Embedding``,
    ``Conv1d`` / ``Conv2d`` / ``Conv3d`` or ``MultiheadAttention``, by the
    module's type — each module holding a parameter ``target_parameters``
    names with a :class:`~lucid.peft.tuners.lora.ParamWrapper` for that
    parameter, and each ``modules_to_save`` entry with a frozen-original /
    trainable-copy pair, then freezes every other parameter.  The model is
    changed in place and kept as ``model``; a public name this wrapper
    lacks is read from it.  ``config`` itself is not changed:
    ``peft_config`` holds a copy, with ``"all-linear"`` spelled out as the
    names it chose.

    The model can hold any number of adapters, each under its own name:
    ``add_adapter`` puts another beside the first (frozen and inactive),
    ``set_adapter`` chooses which one — or which several — the forward pass
    applies, ``add_weighted_adapter`` makes one out of others and
    ``delete_adapter`` removes one.  ``active_adapter`` is the name, or the
    list of names, in use.

    Parameters
    ----------
    model : nn.Module
        The model to adapt.
    peft_config : LoraConfig
        What to adapt and how.
    adapter_name : str
        Name of the adapter, the key in every ``lora_A`` / ``lora_B``.
    low_cpu_mem_usage : bool, default=False
        Build the adapter on the meta device.  Not implemented: ``True`` raises
        ``NotImplementedError``.
    state_dict : dict of str to Tensor, optional
        The reference matches targets against these keys instead of the model's modules.
        Not implemented: anything but ``None`` raises ``NotImplementedError``.

    Raises
    ------
    ValueError
        No module matches ``target_modules`` (and no parameter
        ``target_parameters``), a match is a module type with no LoRA
        layer, ``modules_to_save`` matches nothing, or the model already
        holds adapters of another method or one named ``adapter_name``.

    Warns
    -----
    UserWarning
        The model already holds LoRA adapters: the new one is added beside
        them and becomes the one in use (the earlier ones are frozen), as
        ``get_peft_model`` does on a model it adapted before.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.peft import LoraConfig, LoraModel
    >>> net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    >>> lora = LoraModel(net, LoraConfig(r=2, target_modules=["0"]), "default")
    >>> lora.targeted_module_names
    ['0']
    >>> net[0].base_layer.weight.requires_grad, net[0].lora_A["default"].weight.requires_grad
    (False, True)
    >>> lora.add_adapter("other", LoraConfig(r=4, target_modules=["0"]))
    >>> lora.active_adapters, sorted(lora.peft_config)
    (['default'], ['default', 'other'])
    >>> lora.set_adapter("other")
    >>> lora.active_adapters, net[0].lora_A["default"].weight.requires_grad
    (['other'], False)
    >>> lora.unload() is net, type(net[0]) is nn.Linear
    (True, True)
    """

    _layer_types = LoraLayer._layer_types
    _config_class: ClassVar[type[_TargetedConfig]] = LoraConfig
    _adds_to_output = True

    @override
    @classmethod
    def _prepare_config(cls, config: _TargetedConfig, model: nn.Module) -> _TargetedConfig:
        stored = _as_lora(super()._prepare_config(config, model))
        if stored.fan_in_fan_out:
            warnings.warn(
                "fan_in_fan_out is set to True but the target module is `nn.Linear`. "
                "Setting fan_in_fan_out to False.",
                stacklevel=5,
            )
            stored.fan_in_fan_out = False
        return stored

    @override
    @classmethod
    def _target_layer(cls, key: str, module: nn.Module) -> type[_BaseTunerLayer]:
        if isinstance(module, _QUANTIZED_LINEAR_TYPES):
            return QuantizedLinear
        return super()._target_layer(key, module)

    @override
    @classmethod
    def _adapted_linear(cls, module: nn.Module) -> nn.Module | None:
        if isinstance(module, _BaseTunerLayer):
            base = module._root()
            return base if isinstance(base, (nn.Linear, *_QUANTIZED_LINEAR_TYPES)) else None
        return None

    @override
    def _check_new_adapter_config(self, config: PeftConfig) -> None:
        self._refuse_second_biased(config)

    @override
    @classmethod
    def _create_new_module(
        cls, config: _TargetedConfig, adapter_name: str, target: _Target
    ) -> nn.Module:
        layer = target.layer
        # Planning took it from ``LoraLayer``'s table, or made it ``ParamWrapper``.
        assert layer is not None and issubclass(layer, LoraLayer)
        lora_cfg = _as_lora(config)
        if lora_cfg.init_lora_weights == "lora_ga":
            target.module.__dict__["_peft_loraga_config"] = lora_cfg.lora_ga_config
        arguments = _layer_arguments(lora_cfg, target.full_name)
        if target.parameter is not None:
            return ParamWrapper(target.module, adapter_name, target.parameter, **arguments)
        return layer(target.module, adapter_name, **arguments)

    @override
    @classmethod
    def _add_to_layer(cls, config: _TargetedConfig, adapter_name: str, target: _Target) -> None:
        layer = target.module
        assert isinstance(layer, LoraLayer)
        lora_cfg = _as_lora(config)
        if lora_cfg.init_lora_weights == "lora_ga":
            layer.get_base_layer().__dict__["_peft_loraga_config"] = lora_cfg.lora_ga_config
        layer.update_layer(adapter_name, **_layer_arguments(lora_cfg, target.full_name))

    @override
    @classmethod
    def _rewrites_base(cls, config: _TargetedConfig) -> bool:
        return _Init.of(_as_lora(config).init_lora_weights).factorises

    @override
    @classmethod
    def _mixed_refusal(cls, config: _TargetedConfig, *, stacked: bool) -> str | None:
        """What a LoRA adapter may not do on a layer standing on another method's.

        DoRA reads the base weight and a factorising start (PiSSA, OLoRA, LoRA-GA) writes
        the residual back into it, so both need the user's module beneath the layer.  EVA fills
        the factors from the activations of the whole model afterwards, through the layer's
        shallow base, which in a stack is another method's layer.
        """
        lora_cfg = _as_lora(config)
        if not stacked:
            return None
        if lora_cfg.use_dora:
            return (
                "use_dora reads the base weight, so a DoRA layer must stand on the user's module: "
                "add the DoRA adapter before the other methods'"
            )
        init = _Init.of(lora_cfg.init_lora_weights)
        if init.factorises:
            return (
                f"init_lora_weights={init.value!r} factorises the base weight and writes the "
                "residual back into it, which would change the weight the layers beneath this "
                "one read; use True, False or 'gaussian'"
            )
        if init.value == "eva":
            return (
                "init_lora_weights='eva' is filled from the activations of the model afterwards "
                "by reading the layer's base, which in a stack is another method's layer; use "
                "True, False or 'gaussian'"
            )
        return None

    @override
    @classmethod
    def _layer_adds_to_output(cls, layer: _BaseTunerLayer) -> bool:
        """LoRA adds ``B A x`` to the output, but a DoRA adapter normalises by the weight it reads.

        A layer holding any DoRA adapter, active or not, is not additive.  The other options leave
        the update a function of its own factors: ``lora_bias`` adds a vector, ``use_rslora``
        changes the scale, ``rank_pattern`` / ``alpha_pattern`` the shapes.
        """
        dora = isinstance(layer, LoraLayer) and any(layer.use_dora.values())
        return cls._adds_to_output and not dora

    @override
    @classmethod
    def _mixed_layer_refusal(cls, layer: type[_BaseTunerLayer]) -> str | None:
        if issubclass(layer, QuantizedLinear):
            return (
                "a quantized base cannot be mixed: the adapter methods stacked on it fold into "
                "a weight it does not hold as a dense matrix"
            )
        return None

    @override
    @classmethod
    def _adapts_parameters(cls, config: _TargetedConfig) -> bool:
        return bool(_as_lora(config).target_parameters)

    @override
    @classmethod
    def _plan_parameter_targets(
        cls, model: nn.Module, config: _TargetedConfig, claimed: set[str]
    ) -> list[_Target]:
        names = _as_lora(config).target_parameters
        if not names:
            return []
        targets = _parameter_targets(model, names, claimed)
        if not targets and not claimed:
            raise NoMatchingPeftModuleError(
                f"Target parameters {names} not found in the base model. "
                "Please check the target parameters and try again."
            )
        if not targets:
            warnings.warn(
                f"target_parameters={names} were set but no parameter was matched.",
                RuntimeWarning,
                stacklevel=6,
            )
        return targets

    @override
    @classmethod
    def _converted_to_plain(
        cls, trained: _AdapterFile[PeftConfig], initial: _AdapterFile[PeftConfig]
    ) -> _AdapterFile[PeftConfig]:
        """The init strategy's plain-LoRA form of ``trained`` (PiSSA / OLoRA widen to rank ``2r``)."""
        config = _as_lora(trained.config)
        converted = _Init.of(config.init_lora_weights).to_plain(
            _AdapterFile(config, trained.state),
            _AdapterFile(_as_lora(initial.config), initial.state),
        )
        return _AdapterFile(converted.config, converted.state)

    @override
    @classmethod
    def _extra_trainable_names(cls, model: nn.Module, config: PeftConfig) -> list[str]:
        """The parameters ``bias`` makes trainable, by name under ``model``.

        ``"all"`` is every parameter named ``bias`` outside a module trained
        in full (that copy trains whole anyway, and its original stays
        frozen); ``"lora_only"`` the bias of each adapted layer.
        """
        bias = _as_lora(config).bias
        if bias == "lora_only":
            # A module whose parameters several nested layers adapt answers once.
            return list(
                dict.fromkeys(
                    _join(name, f"{layer._base_path()}.bias")
                    for name, layer in model.named_modules()
                    if isinstance(layer, LoraLayer) and layer.bias is not None
                )
            )
        if bias == "none":
            return []
        wrapped = tuple(f"{name}." for name, _ in _named(model, ModulesToSaveWrapper))
        return [
            name
            for name, _ in model.named_parameters()
            if name.rpartition(".")[2] == "bias" and not name.startswith(wrapped)
        ]

    @override
    def disable_adapter_layers(self) -> None:
        """Run the base model alone: LoRA updates off, original ``modules_to_save``.

        With ``bias`` other than ``"none"`` the trained biases are base
        parameters and stay as trained, so the output is not the base
        model's; a warning says so.
        """
        for name in self.active_adapters:
            bias = _as_lora(self.peft_config[name]).bias
            if bias != "none":
                warnings.warn(
                    f"Careful, disabling adapter layers with bias configured to be '{bias}' does "
                    "not produce the same output as the base model would without adaption.",
                    stacklevel=2,
                )
        super().disable_adapter_layers()

    @override
    def _mixed_batch(
        self, adapter_names: Sequence[str], num_beams: int = 1
    ) -> AbstractContextManager[None]:
        return _MixedBatch(self.model, adapter_names, list(self.peft_config), num_beams)

    # ── weighted adapters ─────────────────────────────────────────────────

    def _lora_config(self, adapter_name: str) -> LoraConfig:
        return _as_lora(self.peft_config[adapter_name])

    def _weighted_target_modules(self, adapters: list[str]) -> str | set[str]:
        """The ``target_modules`` of an adapter that covers every module of ``adapters``."""
        targets = [self._lora_config(name).target_modules for name in adapters]
        if len({type(t) for t in targets}) > 1:
            raise ValueError(
                "all adapter configs should follow the same target modules type. "
                "Combining adapters with `target_modules` type being a mix of list/set and "
                "string is not supported."
            )
        if all(isinstance(t, str) for t in targets):
            return "|".join(f"({t})" for t in targets)
        if all(isinstance(t, set) for t in targets):
            return functools.reduce(operator.or_, (t for t in targets if isinstance(t, set)))
        raise TypeError(f"Invalid type {type(targets[0])} found in target_modules")

    def _refuse_variants(self, adapters: list[str]) -> None:
        """Refuse the sources whose extra state, or routing, has no weighted sum.

        DoRA and adapted parameters are refused as the reference refuses them
        (``ValueError``); an Arrow router, which it does not check for, is
        ``NotImplementedError``.
        """
        for name in adapters:
            config = self._lora_config(name)
            refused = {
                "DoRA": config.use_dora,
                "targeting nn.Parameter": bool(config.target_parameters),
            }
            for what, found in refused.items():
                if found:
                    raise ValueError(
                        f"add_weighted_adapter does not support {what} (problematic adapter "
                        f"{name!r}); leave it out of the call, or merge it into the model with "
                        "merge_adapter"
                    )
            if config.arrow_config is not None:
                raise NotImplementedError(
                    f"add_weighted_adapter does not combine Arrow adapters: {name!r} is one"
                )

    def _check_weighted_adapters(self, adapters: list[str], majority_sign_method: str) -> None:
        _SignElection.named(majority_sign_method)  # refuses an unknown method
        self._refuse_variants(adapters)
        for key, layer in _tuner_layers(self.model):
            held = [name for name in adapters if name in layer._adapter_names()]
            if held and not isinstance(layer, Linear):
                raise NotImplementedError(
                    f"add_weighted_adapter combines nn.Linear adapters only; {held} also adapt "
                    f"{key!r}, a {type(layer).__name__}"
                )

    def _weighted_config(self, adapters: list[str], rank: int) -> LoraConfig:
        """The first source's config, widened to the union of the sources' modules, at ``rank``."""
        return dataclasses.replace(
            self._lora_config(adapters[0]),
            r=rank,
            lora_alpha=rank,
            # alpha = r only makes the scale 1 without rank stabilisation.
            use_rslora=False,
            # The new adapter needs a bias as soon as one source has one.
            lora_bias=any(self._lora_config(name).lora_bias for name in adapters),
            # Filled from the sources right after: nothing may touch the base weights first.
            init_lora_weights=True,
            target_modules=self._weighted_target_modules(adapters),
            alpha_pattern={},
            rank_pattern={},
        )

    def _fill_weighted_adapter(
        self, adapter_name: str, folding: _Combination, adapters: list[str], weights: list[float]
    ) -> None:
        with lucid.no_grad():
            for _, layer in _tuner_layers(self.model):
                if not isinstance(layer, Linear) or adapter_name not in layer.lora_A:
                    continue
                lora_a, lora_b = folding.weights_for(layer, adapters, weights)
                target_a = layer.lora_A[adapter_name].weight
                target_b = layer.lora_B[adapter_name].weight
                target_a.copy_(lora_a.to(target_a.dtype))
                target_b.copy_(lora_b.to(target_b.dtype))
                _fill_bias(layer, adapter_name, adapters, weights)

    def add_weighted_adapter(
        self,
        adapters: list[str],
        weights: list[float],
        adapter_name: str,
        combination_type: _CombinationType = "svd",
        svd_rank: int | None = None,
        svd_clamp: float | None = None,
        svd_full_matrices: bool = True,
        svd_driver: str | None = None,
        density: float | None = None,
        majority_sign_method: Literal["total", "frequency"] = "total",
    ) -> None:
        r"""Add an adapter that is a weighted combination of existing ones.

        The new adapter is frozen and inactive, like any added adapter, and
        has :math:`\alpha = r`, so its scale is 1 and the weights live in
        its matrices.  It targets the union of the sources' modules; a
        layer one source does not reach combines the sources it has.

        Parameters
        ----------
        adapters : list of str
            Names of the adapters to combine.
        weights : list of float
            One weight per adapter; negative weights subtract.
        adapter_name : str
            Name of the new adapter.
        combination_type : str, default="svd"
            ``"svd"``: the rank-``svd_rank`` truncation of
            :math:`\sum_i w_i s_i B_i A_i`.  ``"cat"``: that sum exactly,
            at the sum of the ranks.  ``"linear"``: ``A`` and ``B`` weighted
            apart (adding cross terms :math:`B_i A_j`); one rank.  With one
            adapter every type is ``"linear"``.  ``"ties"``, ``"dare_linear"``,
            ``"dare_ties"`` and ``"magnitude_prune"`` (which take a
            ``density``) merge ``A`` and ``B`` apart; their ``*_svd`` forms
            merge the updates and truncate like ``"svd"``.  TIES trims to the
            largest elements and elects a sign; DARE drops elements at random
            (``lucid.manual_seed`` repeats it) and rescales.
        svd_rank : int, optional
            Rank of an ``"svd"`` result; the largest source rank by default.
        svd_clamp : float, optional
            A quantile in ``[0, 1]``; ``"svd"`` factors are clamped to the
            symmetric range holding that share of their values.
        svd_full_matrices : bool, default=True
            Whether the SVD computes full ``U`` / ``Vh``.
        svd_driver : str, optional
            The SVD routine; ``lucid.linalg.svd`` accepts ``None`` only.
        density : float, optional
            The share of elements to keep, in ``[0, 1]``; required by the
            TIES, DARE and magnitude-prune types.
        majority_sign_method : {"total", "frequency"}, default="total"
            How TIES elects an element's sign: that of the sum, or the one
            most adapters have.

        Raises
        ------
        ValueError
            The name is taken, a source does not exist, the weights do not
            match the sources, they cannot be combined that way (the factor
            types need one rank; two train one ``modules_to_save`` module; one is
            DoRA or adapts parameters),
            ``combination_type`` is unknown, or a type that prunes got no
            ``density``.
        NotImplementedError
            A source is an Arrow router, or adapts a layer that is not ``nn.Linear``.

        Examples
        --------
        >>> import lucid.nn as nn
        >>> from lucid.peft import LoraConfig, LoraModel
        >>> net = nn.Sequential(nn.Linear(6, 5))
        >>> config = LoraConfig(r=2, target_modules=["0"], init_lora_weights=False)
        >>> lora = LoraModel(net, config, adapter_name="a")
        >>> lora.add_adapter("b", config)
        >>> lora.add_weighted_adapter(["a", "b"], [0.5, 0.5], "mix", combination_type="cat")
        >>> net[0].r["mix"]
        4
        """
        adapter_name = self._check_weighted_sources(adapters, weights, adapter_name)
        self._check_weighted_adapters(adapters, majority_sign_method)
        # A single adapter has nothing to combine: it is scaled.
        strategy = _Combination.named("linear" if len(adapters) == 1 else combination_type)
        # The tensors allocated for the new adapter must hold the largest rank any layer uses.
        configs = [self._lora_config(name) for name in adapters]
        rank = strategy.new_rank([max([c.r, *c.rank_pattern.values()]) for c in configs], svd_rank)
        folding = strategy(
            _MergeOptions(
                rank, svd_clamp, svd_full_matrices, svd_driver, density, majority_sign_method
            )
        )
        self._add_combined_adapter(
            adapter_name,
            self._weighted_config(adapters, rank),
            lambda: self._fill_weighted_adapter(adapter_name, folding, adapters, weights),
        )
