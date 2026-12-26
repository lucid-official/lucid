"""``PacaModel``: the PaCA tuner — its config and layer family, and the columns its file carries."""

import dataclasses
import zlib
from typing import ClassVar, override

from lucid.peft._config import PeftType, _TargetedConfig
from lucid.peft._targeting import _pattern_value
from lucid.peft.tuners._files import _FileContext, _FileFormat
from lucid.peft.tuners._support import _PerModuleTuner
from lucid.peft.tuners.paca._config import PacaConfig
from lucid.peft.tuners.paca._layer import PacaLayer


def _layer_seed(seed: int | None, name: str) -> int | None:
    """The seed of the module ``name``: its own columns, the same ones on every run."""
    return None if seed is None else (seed + zlib.crc32(name.encode("utf-8"))) % (2**63)


class PacaModel(_FileFormat, _PerModuleTuner, peft_type=PeftType.PACA):
    r"""A model with PaCA layers in it, and the tools to take them out again.

    A module ``config`` selects becomes a :class:`~lucid.peft.tuners.paca.Linear` around it
    that trains the change of a few of its weight's columns; everything else is frozen.  The
    model is edited in place (reachable as ``model``; public names this wrapper lacks are read
    from it) and ``peft_config`` keeps ``config`` with the default targets spelled out.
    Adapters coexist under names (``add_adapter``, ``set_adapter``, ``delete_adapter``).  The
    adapter file holds, per layer, the change and the columns it belongs to.

    Parameters
    ----------
    model : nn.Module
        The model to adapt.
    peft_config : PacaConfig
        What to adapt and how.
    adapter_name : str
        Name of the adapter, the key in every ``paca_delta``.
    low_cpu_mem_usage, state_dict
        As in :class:`~lucid.peft.LoraModel`.

    Raises
    ------
    ValueError
        ``target_modules`` selects nothing or a non-linear module, ``r`` or a given column does
        not fit a weight, or ``modules_to_save`` matches nothing.
    NotImplementedError
        Layers of another method are already in the model.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.peft import PacaConfig, PacaModel
    >>> net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))
    >>> paca = PacaModel(net, PacaConfig(r=2, random_seed=0, target_modules=["0"]), "default")
    >>> paca.targeted_module_names
    ['0']
    >>> net[0].base_layer.weight.requires_grad, net[0].paca_delta["default"].requires_grad
    (False, True)
    >>> paca.unload() is net, type(net[0]) is nn.Linear
    (True, True)
    """

    _layer_types = PacaLayer._layer_types
    _config_class: ClassVar[type[_TargetedConfig]] = PacaConfig

    @override
    @staticmethod
    def _config_for(config: _TargetedConfig, name: str) -> _TargetedConfig:
        """``config`` as the module ``name`` reads it: its own seed, and the columns given for it."""
        assert isinstance(config, PacaConfig)
        columns = _pattern_value(config.paca_indices_pattern, name, None)
        return dataclasses.replace(
            config,
            random_seed=_layer_seed(config.random_seed, name),
            paca_indices_pattern={} if columns is None else {name: columns},
        )

    @override
    @classmethod
    def _shared_keys(cls, context: _FileContext) -> dict[str, str]:
        """Each layer's columns, which no slot table holds: ``<layer>.paca_indices`` in the file."""
        return context.buffer_keys("paca_indices")
