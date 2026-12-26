r"""The PaCA layers: a frozen base module beside the change of a few of its input columns.

``PacaLayer`` is the family root.  An adapter holds ``paca_delta`` (``(d_out, n)``, the trained
change, a ``ParameterDict``) and ``paca_indices`` (``(n,)`` int64, the columns it belongs to,
sorted; a buffer table); a state dict reads ``....paca_delta.default`` and an adapter file
``....paca_delta`` and ``....paca_indices``, the reference's keys.  The update is the dense
``d_out x d_in`` matrix that is ``paca_delta`` in those columns and zero elsewhere, times
``paca_alpha / r``.
"""

from typing import ClassVar, NamedTuple, override

import lucid
import lucid.nn as nn
from lucid.nn.parameter import Parameter
from lucid._tensor.tensor import Tensor
from lucid.peft._config import _TargetedConfig
from lucid.peft.tuners._layer import _parameter_at
from lucid.peft.tuners._shared import _BufferDict
from lucid.peft.tuners._support import (
    _adapter_dtype,
    _config_as,
    _ConfigLayer,
    _LinearSized,
    _ResidualUpdate,
    _SpecField,
)
from lucid.peft.tuners.fourierft._locations import _spectrum_positions
from lucid.peft.tuners.paca._config import PacaConfig


class _PacaSpec(NamedTuple):
    """What a layer remembers of one adapter besides its tensors.

    A tuple, so the scalar state ``lucid.compile`` keys a trace on includes it: the scale
    is baked into the graph.
    """

    r: int
    paca_alpha: int
    scaling: float


class PacaLayer(_ConfigLayer, _LinearSized, _ResidualUpdate, family=True):
    r"""Adapter bookkeeping and the columns-to-weight map shared by the PaCA layers.

    Per adapter: ``paca_delta`` (the trained change), ``paca_indices`` (its columns) and the
    read-only mappings ``r``, ``paca_alpha`` and ``scaling``.  The forward pass adds each active
    adapter's update applied to the input; merging adds it to the weight.

    A layer built by itself takes the columns of the one entry of
    ``config.paca_indices_pattern``, if it has one; a model gives each module the entry that
    matches its name.

    Parameters
    ----------
    base_layer : nn.Module
        The ``nn.Linear`` to adapt, kept as ``base_layer`` with its parameters shared.
    adapter_name : str
        The first adapter's name.
    config : PacaConfig
        Its ``r``, ``paca_alpha``, ``random_seed`` and ``paca_indices_pattern`` shape the adapter.

    Raises
    ------
    TypeError
        ``base_layer`` is not the module type the layer class adapts.
    ValueError
        ``r`` or a given column does not fit the weight, or ``base_layer`` builds parameters on
        its first input.
    """

    adapter_layer_names: ClassVar[tuple[str, ...]] = ("paca_delta",)
    _repr_prefix = "paca."
    paca_delta: nn.ParameterDict
    paca_indices: _BufferDict

    #: Read-only ``{adapter: value}`` views of the spec fields, by the reference's spelling.
    r = _SpecField[int]("Columns each adapter trains here, by name (read-only).")
    paca_alpha = _SpecField[int]("Numerator of each adapter's scale, by name (read-only).")
    scaling = _SpecField[float]("Scale of each adapter's update, by name (read-only).")

    @override
    def _prepare(self, config: _TargetedConfig) -> None:
        del config
        self.paca_indices = _BufferDict(persistent=True)

    def _columns(self, config: PacaConfig) -> list[int]:
        """The sorted columns ``config`` gives this layer: the pattern's, else ``r`` drawn at random."""
        given = next(iter(config.paca_indices_pattern.values()), None)
        width = self.in_features
        if given is not None:
            if max(given) >= width:
                raise ValueError(
                    "The indices in `paca_indices_pattern` must be smaller than in_features "
                    f"({width}) of the base layer, got {given}."
                )
            return sorted(given)
        if config.r > width:
            raise ValueError(
                f"`r` ({config.r}) cannot be larger than in_features ({width}) of the base layer."
            )
        if config.random_seed is None:
            drawn = lucid.randperm(width)
            return sorted(int(drawn[i].item()) for i in range(config.r))
        return sorted(_spectrum_positions(width, config.r, config.random_seed))

    @override
    def _enter(self, adapter_name: str, config: _TargetedConfig) -> None:
        cfg = _config_as(PacaConfig, config)
        columns = self._columns(cfg)
        anchor = self.weight
        shape = (self.out_features, len(columns))
        device, dtype = anchor.device, _adapter_dtype(anchor)
        delta = (
            lucid.zeros(*shape, device=device, dtype=dtype)
            if cfg.init_weights
            else lucid.randn(*shape, device=device, dtype=dtype) * 0.1
        )
        self._specs[adapter_name] = _PacaSpec(len(columns), cfg.paca_alpha, cfg.paca_alpha / cfg.r)
        self.paca_delta[adapter_name] = Parameter(delta)
        self.paca_indices[adapter_name] = lucid.tensor(columns, device=device, dtype=lucid.int64)

    @override
    def delete_adapter(self, adapter_name: str) -> None:
        """Remove ``adapter_name``: its change and its column indices."""
        super().delete_adapter(adapter_name)
        if adapter_name in self.paca_indices:
            del self.paca_indices[adapter_name]

    def _scaled(self, adapter: str) -> tuple[Tensor, Tensor]:
        """``adapter``'s scaled change and the columns it belongs to, on the change's device."""
        spec = self._specs[adapter]
        assert isinstance(spec, _PacaSpec)
        delta = _parameter_at(self.paca_delta, adapter)
        columns = self.paca_indices[adapter].to(device=delta.device)
        return delta * spec.scaling, columns

    @override
    def get_delta_weight(self, adapter: str) -> Tensor:
        r"""Return the update :math:`s\,\Delta` as a dense matrix shaped like the base weight.

        Parameters
        ----------
        adapter : str
            The adapter's name.

        Returns
        -------
        Tensor
            Zero but in the adapter's columns, in the change's dtype.
        """
        delta, columns = self._scaled(adapter)
        place = lucid.eye(self.in_features, device=delta.device, dtype=delta.dtype)
        return delta @ place.index_select(0, columns)

    @override
    def _contribution(self, adapter: str, x: Tensor) -> Tensor:
        delta, columns = self._scaled(adapter)
        return x.to(delta.dtype).index_select(-1, columns) @ delta.mT


class Linear(PacaLayer, base_type=nn.Linear):
    r"""An ``nn.Linear`` with a PaCA update: :math:`y = (W + s\,\Delta)\,x + b`.

    Parameters
    ----------
    base_layer : nn.Linear
        The layer to adapt; the other parameters are those of :class:`PacaLayer`.

    Examples
    --------
    >>> import lucid
    >>> import lucid.nn as nn
    >>> from lucid.peft.tuners.paca import Linear, PacaConfig
    >>> base = nn.Linear(8, 4)
    >>> layer = Linear(base, "default", PacaConfig(r=2, random_seed=3, target_modules=["x"]))
    >>> tuple(layer.paca_delta["default"].shape), tuple(layer.paca_indices["default"].shape)
    ((4, 2), (2,))
    >>> x = lucid.randn(2, 8)
    >>> bool((layer(x) == base(x)).all().item())   # the change starts at zero
    True
    """
