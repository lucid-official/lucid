"""Reading a saved adapter into a model: the files, the options and the check of its keys."""

import dataclasses
import os
import re
import warnings
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Final, Literal

import lucid.nn as nn
from lucid.nn._incompatible_keys import _IncompatibleKeys
from lucid._tensor.tensor import Tensor
from lucid.peft._adapted import _AdaptedModel
from lucid.peft._config import PeftConfig, _adapter_directory, _require_config
from lucid.peft._conventions import _file_layer_order, _in_current_convention
from lucid.peft._convert import AdapterFile, ConversionContext, ConvertMode, convert_adapter
from lucid.peft._heads import _reading_heads
from lucid.peft._refusals import (
    NO_HUB,
    NO_MISMATCH_SKIPPING,
    refuse_build_options,
    refuse_kwargs,
    refuse_value,
)
from lucid.peft._state_dict import _planned_load
from lucid.peft.tuners._host import _tuner_for
from lucid.peft.tuners._prompt._encoder import _LayerOrder
from lucid.peft.tuners._prompt._tuner import _PromptLearningTuner
from lucid.serialization import load_safetensors

_WEIGHTS_NAME: Final = "adapter_model.safetensors"
_PICKLE_WEIGHTS_NAME: Final = "adapter_model.bin"

type StrictAdapterCheck = Literal["warn", "error", "ignore"]


def _as_strict_adapter_check(value: object) -> StrictAdapterCheck:
    """``value`` if it is one of the three modes, else ``ValueError``."""
    if value == "warn" or value == "error" or value == "ignore":
        return value
    raise ValueError(
        f"strict_adapter_check must be one of 'warn', 'error' or 'ignore', got {value!r}."
    )


def _check_adapter_keys(
    missing: list[str], unexpected: list[str], adapter_name: str, mode: StrictAdapterCheck
) -> None:
    """Warn, raise or say nothing about adapter keys the checkpoint lacks or the model has no place for.

    Raises
    ------
    RuntimeError
        ``mode`` is ``"error"`` and either list is not empty.
    """
    if mode == "ignore" or not (missing or unexpected):
        return
    problems = []
    if missing:
        problems.append(f"missing adapter keys: {missing}")
    if unexpected:
        problems.append(f"unexpected adapter keys: {unexpected}")
    found = " and ".join(problems)
    if mode == "error":
        raise RuntimeError(
            f"Error(s) in loading adapter '{adapter_name}' state_dict: found {found}."
        )
    warnings.warn(f"Found {found} while loading the checkpoint.", stacklevel=5)


def _adapter_weights(directory: str, device: str | None = None) -> dict[str, Tensor]:
    path = os.path.join(directory, _WEIGHTS_NAME)
    if not os.path.isfile(path):
        if os.path.isfile(os.path.join(directory, _PICKLE_WEIGHTS_NAME)):
            raise NotImplementedError(
                f"{directory!r} holds {_PICKLE_WEIGHTS_NAME}, a pickle; lucid.peft reads "
                f"{_WEIGHTS_NAME} only — re-save the adapter with safe_serialization=True"
            )
        raise FileNotFoundError(f"no {_WEIGHTS_NAME} in {directory!r}")
    loaded = load_safetensors(path)
    weights = {key: value for key, value in loaded.items() if isinstance(value, Tensor)}
    if device is not None:
        weights = {key: value.to(device) for key, value in weights.items()}
    return weights


def _remapped(
    weights: dict[str, Tensor], key_mapping: Mapping[str, str] | None
) -> dict[str, Tensor]:
    """``weights`` with each key renamed by the first ``key_mapping`` pattern that matches it.

    As the reference does it: the ``base_model.model.`` (or ``base_model.``) prefix is set aside,
    the patterns are tried in order with ``re.sub`` on the rest of the key, and the prefix goes back.
    """
    if not key_mapping:
        return weights
    renamed: dict[str, Tensor] = {}
    for key, value in weights.items():
        prefix = next((p for p in ("base_model.model.", "base_model.") if key.startswith(p)), None)
        if prefix is None:
            raise ValueError(
                f"key_mapping needs adapter keys under 'base_model.'; got {key!r} (an adapter "
                "file of a method that keeps its tensors elsewhere cannot be remapped)"
            )
        rest = key.removeprefix(prefix)
        for pattern, replacement in key_mapping.items():
            changed, count = re.subn(pattern, replacement, rest)
            if count:
                rest = changed
                break
        renamed[prefix + rest] = value
    return renamed


def _converted(model: nn.Module, adapter: AdapterFile, convert: ConvertMode) -> AdapterFile:
    """``adapter`` in the layout of ``model``'s zoo family, if ``convert`` asks for it."""
    return convert_adapter(adapter, ConversionContext.of(model, adapter.config), convert)


@dataclasses.dataclass(frozen=True, slots=True)
class _ReadOptions:
    """How a wrapper reads an adapter from its directory, with the options the reference has and this library refuses.

    ``unsupported`` is what the reference's ``**kwargs`` hold beyond the named ones (its hub
    download); the three build options and ``ignore_mismatched_sizes`` are accepted at the
    default only.
    """

    key_mapping: Mapping[str, str] | None = None
    subfolder: str | None = None
    convert: ConvertMode = "auto"
    device: str | None = None
    autocast_adapter_dtype: bool = True
    ephemeral_gpu_offload: bool = False
    low_cpu_mem_usage: bool = False
    ignore_mismatched_sizes: object = False
    strict_adapter_check: StrictAdapterCheck = "warn"
    unsupported: Mapping[str, object] = dataclasses.field(default_factory=dict)

    def refuse(self, where: str) -> None:
        """Raise for an option this library cannot honour or a mode it does not know; ``where`` names the call."""
        _as_strict_adapter_check(self.strict_adapter_check)
        refuse_kwargs(where, self.unsupported, NO_HUB)
        refuse_build_options(
            where,
            autocast_adapter_dtype=self.autocast_adapter_dtype,
            low_cpu_mem_usage=self.low_cpu_mem_usage,
            ephemeral_gpu_offload=self.ephemeral_gpu_offload,
        )
        refuse_value(
            where,
            "ignore_mismatched_sizes",
            self.ignore_mismatched_sizes,
            False,
            NO_MISMATCH_SKIPPING,
        )


def _stored_config(directory: str, config: PeftConfig | None, is_trainable: bool) -> PeftConfig:
    """``config`` (the directory's, without one) as the adapter is loaded: for inference unless ``is_trainable``."""
    given = PeftConfig.from_pretrained(directory) if config is None else config
    return dataclasses.replace(_require_config("config", given), inference_mode=not is_trainable)


def _read_converted(
    model: nn.Module,
    directory: str,
    config: PeftConfig,
    adapter_name: str,
    is_trainable: bool,
    options: _ReadOptions,
) -> AdapterFile:
    """The adapter ``directory`` holds, for ``config``: renamed by ``key_mapping``, converted to ``model``'s layout."""
    _tuner_for(config)._check_loadable(config, is_trainable)
    read = _remapped(_adapter_weights(directory, options.device), options.key_mapping)
    read = _in_current_convention(read, directory, _WEIGHTS_NAME, adapter_name)
    return _converted(model, AdapterFile(config, read), options.convert)


def _load_checked(
    wrapper: nn.Module,
    weights: Mapping[str, Tensor],
    adapter_name: str,
    strict_adapter_check: StrictAdapterCheck,
) -> _IncompatibleKeys:
    """Copy ``weights`` into ``wrapper``, reporting the keys that do not match as ``strict_adapter_check`` says.

    The check comes before the copy, so ``"error"`` leaves the model as it was.  The result
    lists the adapter's own missing keys and the unexpected ones, not the base model's.
    """
    plan = _planned_load(wrapper, weights, adapter_name)
    _check_adapter_keys(plan.missing, plan.unexpected, adapter_name, strict_adapter_check)
    loaded = plan.apply(wrapper)
    loaded.missing_keys[:] = plan.missing
    return loaded


def _build_filled[W: _AdaptedModel](
    make: Callable[[nn.Module, PeftConfig, str], W],
    model: nn.Module,
    config: PeftConfig,
    weights: Mapping[str, Tensor],
    adapter_name: str,
    strict_adapter_check: StrictAdapterCheck = "warn",
) -> W:
    """``model`` adapted with ``config`` by ``make`` and holding ``weights``; undone if they do not fit.

    The file's tensors replace whatever the adapter is built with, so it
    is built from ``config._staged()`` — which leaves the base weight
    alone — and the model keeps the file's ``config``.
    """
    with _reading_heads(weights):
        wrapper = make(model, config._staged(), adapter_name)
    try:
        _load_checked(wrapper, weights, adapter_name, strict_adapter_check)
    except BaseException:
        # Whatever stopped the load, ``model`` goes back to what it was, earlier adapters included.
        wrapper.base_model._undo_construction()
        raise
    config._unstaged(wrapper.peft_config[adapter_name])
    return wrapper


def _take_layer_order(wrapper: _AdaptedModel, adapter_name: str, order: _LayerOrder | None) -> None:
    """Give a loaded prefix the layer order ``_file_layer_order`` read from its file."""
    host = wrapper.base_model
    if order is None or not isinstance(host, _PromptLearningTuner):
        return
    if host._layer_order_matters(adapter_name):
        host._set_layer_order(adapter_name, order)


def _check_replacing_layout(wrapper: _AdaptedModel, adapter_name: str, directory: str) -> None:
    """Refuse a file of another layout than the hooks of the prompt whose values it would replace."""
    host = wrapper.base_model
    if isinstance(host, _PromptLearningTuner):
        host._require_hooked_layout(adapter_name, PeftConfig.from_pretrained(directory))


def _load_adapter(
    wrapper: _AdaptedModel,
    where: str,
    model_id: str | os.PathLike[str],
    adapter_name: str,
    is_trainable: bool,
    options: _ReadOptions,
) -> _IncompatibleKeys:
    """Load the adapter ``model_id`` holds into ``wrapper`` under ``adapter_name``; ``where`` names the call.

    An adapter the wrapper does not hold is added from the directory's config and filled from
    its weights; one it holds has its values replaced.  Nothing changes if the files are
    missing or their tensors do not fit.
    """
    options.refuse(where)
    directory = _adapter_directory(model_id, options.subfolder)
    config = None
    if adapter_name not in wrapper.peft_config:
        config = dataclasses.replace(
            PeftConfig.from_pretrained(directory), inference_mode=not is_trainable
        )
        _tuner_for(config)._check_loadable(config, is_trainable)
    else:
        _check_replacing_layout(wrapper, adapter_name, directory)
    # Read before anything is changed, so a missing file leaves the model alone.
    weights = _remapped(_adapter_weights(directory, options.device), options.key_mapping)
    weights = _in_current_convention(weights, directory, _WEIGHTS_NAME, adapter_name)
    if options.convert is not False:
        source = config if config is not None else PeftConfig.from_pretrained(directory)
        converted = _converted(
            wrapper.base_model.model, AdapterFile(source, weights), options.convert
        )
        weights = dict(converted.tensors)
        if config is not None:
            config = dataclasses.replace(converted.config, inference_mode=not is_trainable)
    held = config if config is not None else wrapper.peft_config[adapter_name]
    order = _file_layer_order(directory, _WEIGHTS_NAME, held, adapter_name)
    adding: AbstractContextManager[None] = nullcontext()
    if config is not None:
        with _reading_heads(weights):
            host_config = wrapper._host_config(config._staged())
        adding = wrapper.base_model._adding(adapter_name, host_config)
    with adding:
        if config is not None and is_trainable:
            wrapper.base_model.set_requires_grad(adapter_name)
        loaded = _load_checked(wrapper, weights, adapter_name, options.strict_adapter_check)
    if config is not None:
        config._unstaged(wrapper.peft_config[adapter_name])
    _take_layer_order(wrapper, adapter_name, order)
    if not is_trainable:
        wrapper.eval()
    return loaded
