"""What the two wrappers of an adapted model share: ``PeftModel`` and ``PeftMixedModel``."""

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from types import TracebackType
from typing import override

import lucid.nn as nn
from lucid.peft._config import PeftConfig
from lucid.peft._forwarding import _as_module, _ForwardsAttributes
from lucid.peft._status import _ReportsParameters
from lucid.peft.tuners._host import _AdapterHost


class _AdaptedModel(_ReportsParameters, _ForwardsAttributes, ABC):
    """A module that wraps the host holding a model's adapters: what ``PeftModel`` and ``PeftMixedModel`` share.

    The flows both wrappers run (reading an adapter from a directory, filling a model from
    one, ``disable_adapter()``) are written against this: the host as ``base_model``, how far
    ``disable_adapter()`` is nested, and the four members each wrapper implements in its own
    way.  The wrappers stay separate classes, as the reference's are.
    """

    base_model: _AdapterHost
    _disable_depth: int

    @override
    def _wrapped(self) -> nn.Module | None:
        modules = self.__dict__.get("_modules")
        return _as_module(modules.get("base_model")) if modules else None

    @property
    @abstractmethod
    def peft_config(self) -> dict[str, PeftConfig]:
        """Each adapter's config by adapter name."""

    @abstractmethod
    def add_adapter(
        self,
        adapter_name: str,
        peft_config: PeftConfig,
        low_cpu_mem_usage: bool = False,
        autocast_adapter_dtype: bool = True,
    ) -> None:
        """Add an adapter beside the ones held."""

    @abstractmethod
    def delete_adapter(self, adapter_name: str) -> None:
        """Remove an adapter."""

    @abstractmethod
    def unload(self) -> nn.Module:
        """Remove every adapter without merging and return the original model."""

    @abstractmethod
    def _host_config(self, peft_config: PeftConfig) -> PeftConfig:
        """``peft_config`` as the host takes a new adapter: checked and fitted to the model."""


class _DisabledAdapter(AbstractContextManager[None]):
    """What ``disable_adapter()`` returns: reentrant, the outermost exit re-enables.

    Nested blocks — a helper that disables inside a caller's disabled
    block — leave the adapter off until the outermost one exits.
    """

    __slots__ = ("_model",)

    def __init__(self, model: _AdaptedModel) -> None:
        self._model = model

    @override
    def __enter__(self) -> None:
        model = self._model
        if model._disable_depth == 0:
            model.base_model.disable_adapter_layers()
        model._disable_depth += 1

    @override
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        del exc_type, exc, tb  # an exception passes through; the adapter comes back regardless
        model = self._model
        model._disable_depth -= 1
        if model._disable_depth == 0:
            model.base_model.enable_adapter_layers()
