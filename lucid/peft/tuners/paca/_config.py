"""``PacaConfig``: the PaCA hyper-parameters on top of the shared targeting fields."""

from dataclasses import dataclass, field
from typing import ClassVar

from lucid.peft._config import (
    PeftType,
    _Check,
    _check_bool,
    _check_rank,
    _optional_seed,
    _TargetedConfig,
)


def _check_alpha(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"`{name}` must be an int, got {value!r}")
    return value


def _check_indices(key: str, indices: object) -> list[int]:
    """One entry of ``paca_indices_pattern``: a non-empty list of unique, non-negative columns."""
    if not isinstance(indices, (list, tuple)) or not all(isinstance(i, int) for i in indices):
        raise ValueError(
            "The indices in `paca_indices_pattern` must be a list of int (e.g. `tensor.tolist()`), "
            f"got {key!r}: {indices!r}"
        )
    columns = [int(i) for i in indices]
    if not columns:
        raise ValueError(
            f"`paca_indices_pattern` must not contain an empty list of indices, got {key!r}: []"
        )
    if len(set(columns)) != len(columns):
        raise ValueError(
            f"The indices in `paca_indices_pattern` must be unique, got {key!r}: {indices}"
        )
    if min(columns) < 0:
        raise ValueError(
            f"The indices in `paca_indices_pattern` must not be negative, got {key!r}: {indices}"
        )
    return columns


def _check_indices_pattern(name: str, value: object) -> dict[str, list[int]]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"`{name}` must be a dict from str to a list of int, got {value!r}")
    return {str(key): _check_indices(str(key), indices) for key, indices in value.items()}


@dataclass
class PacaConfig(_TargetedConfig, peft_type=PeftType.PACA):
    r"""How :func:`lucid.peft.get_peft_model` adapts a model with PaCA.

    PaCA (Woo et al., 2025, arXiv:2503.01905 — Partial Connection Adaptation) trains the change
    of ``r`` input columns of each targeted ``nn.Linear`` weight, with no low-rank matrices,

    .. math:: y = (W + s\,\Delta)\,x + b, \qquad \Delta_{:,\,c_k} = \delta_{:,\,k},\quad
              s = \mathrm{paca\_alpha} / r ,

    where :math:`c_k` are the chosen columns and :math:`\Delta` is zero elsewhere.
    :math:`\delta` starts at zero.  The columns are drawn at random, or given in
    ``paca_indices_pattern``; the adapter file holds them beside :math:`\delta`.

    ``adapter_config.json`` is the reference adapter library's, field for field and in its order.

    Parameters
    ----------
    task_type, peft_type, auto_mapping, peft_version, base_model_name_or_path, revision, inference_mode
        The fields every :class:`~lucid.peft.PeftConfig` has.
    r : int, default=8
        Columns trained in each layer; at most the layer's ``in_features``.
    paca_alpha : int, default=8
        The update is scaled by ``paca_alpha / r``.
    target_modules : str or list of str, optional
        The ``nn.Linear`` modules to adapt, matched as ``LoraConfig.target_modules``
        is.  ``None`` takes the LoRA default for the base model's ``model_type``.
    exclude_modules : str or list of str, optional
        Modules never adapted, matched like ``target_modules``.
    layers_to_transform : int or list of int, optional
        As in :class:`~lucid.peft.LoraConfig`.
    layers_pattern : str or list of str, optional
        As in :class:`~lucid.peft.LoraConfig`.
    random_seed : int, optional
        Seed of the column choice; each layer draws its own columns from it and its name, as the
        reference does.  ``None`` uses the global generator.
    paca_indices_pattern : dict of str to list of int, optional
        Module names (or patterns) mapped to the columns to train there instead of ``r`` random
        ones.  The scale stays ``paca_alpha / r`` however many columns a layer is given.
    init_weights : bool, default=True
        ``True``: zeros.  ``False``: a normal sample with standard deviation 0.1 (for tests).
    modules_to_save : list of str, optional
        Modules trained in full beside the adapter (a classifier head).

    Raises
    ------
    TypeError
        A field is not of its type.
    ValueError
        ``r`` is not positive, an entry of ``paca_indices_pattern`` is empty, repeats a column
        or holds a negative one, or ``layers_pattern`` comes without ``layers_to_transform``.

    Examples
    --------
    >>> from lucid.peft import PacaConfig
    >>> config = PacaConfig(r=4, random_seed=1, target_modules=["q_proj", "v_proj"])
    >>> config.peft_type, config.paca_alpha
    (<PeftType.PACA: 'PACA'>, 8)
    >>> PacaConfig.from_dict(config.to_dict()) == config
    True
    """

    _field_checks: ClassVar[dict[str, _Check]] = {
        "r": _check_rank,
        "paca_alpha": _check_alpha,
        "random_seed": _optional_seed,
        "paca_indices_pattern": _check_indices_pattern,
        "init_weights": _check_bool,
    }

    r: int = 8
    paca_alpha: int = 8
    target_modules: str | list[str] | set[str] | None = None
    exclude_modules: str | list[str] | set[str] | None = None
    layers_to_transform: int | list[int] | None = None
    layers_pattern: str | list[str] | None = None
    random_seed: int | None = None
    paca_indices_pattern: dict[str, list[int]] = field(default_factory=dict)
    init_weights: bool = True
    modules_to_save: list[str] | None = None
