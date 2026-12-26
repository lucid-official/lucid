"""``lucid.peft.helpers`` — functions that build things out of adapter configs."""

import copy
from collections.abc import Sequence
from typing import Final

from lucid.peft._config import PeftConfig, PeftType
from lucid.peft.tuners.lora._config import LoraConfig

__all__ = ["create_dummy_lora_config"]

#: Fields a dummy config cannot combine: the adapters would differ in more than their rank.
_UNCOMBINABLE: Final = (
    "modules_to_save",
    "lora_bias",
    "target_parameters",
    "trainable_token_indices",
    "layer_replication",
    "megatron_config",
    "ensure_weight_tying",
    "use_dora",
    "use_qalora",
    "alora_invocation_tokens",
    "velora_config",
    "monteclora_config",
    "use_bdlora",
    "arrow_config",
    "kasa_config",
)
#: Fields that must read the same for one adapter to be swapped in for another.
_SWAPPED_KEYS: Final = ("use_rslora", "lora_dropout", "alpha_pattern", "use_dora")
#: Fields the dummy takes from whichever config names them; they may not disagree.
_SHARED_FIELDS: Final = ("base_model_name_or_path", "revision", "task_type")


def _checked(index: int, config: PeftConfig, first: LoraConfig) -> LoraConfig:
    """``config`` as a LoRA config the dummy can cover, or the reason it cannot."""
    if not isinstance(config, LoraConfig) or config.peft_type is not PeftType.LORA:
        raise TypeError(f"Configuration {index} must be a LoRA configuration.")
    if isinstance(config.target_modules, str) or not config.target_modules:
        raise ValueError(
            f"Configuration {index} must specify nonempty target_modules as a list of strings."
        )
    if config.bias != "none":
        raise ValueError(
            f"Configuration {index} has unsupported bias={config.bias!r}; use bias='none'."
        )
    for name in _UNCOMBINABLE:
        if getattr(config, name):
            raise ValueError(
                f"Configuration {index} has unsupported {name} for dummy LoRA hotswapping."
            )
    if config.fan_in_fan_out != first.fan_in_fan_out:
        raise ValueError("Configurations have incompatible fan_in_fan_out settings.")
    mine, theirs = first.to_dict(), config.to_dict()
    for key in _SWAPPED_KEYS:
        if mine.get(key) != theirs.get(key):
            raise ValueError(
                f"Configs are incompatible: for {key}, {mine.get(key)} != {theirs.get(key)}"
            )
    return config


def create_dummy_lora_config(configs: Sequence[LoraConfig]) -> LoraConfig:
    r"""A LoRA config that does nothing and has room for any of ``configs``.

    Swapping adapters into one model needs the first one to put factors on every
    layer the later ones target, and factors of at least their rank.  This
    config targets the union of ``target_modules`` at the largest rank, starts as
    a no-op (``init_lora_weights=True``) and is for inference only.  Layer
    filters and exclusions are dropped, which may cover more layers than any one
    adapter does.

    Parameters
    ----------
    configs : sequence of LoraConfig
        Configs for one base model, each with ``target_modules`` as a non-empty
        list (not a regex or ``"all-linear"``), ``bias="none"`` and no extra
        saved modules or parameters.

    Returns
    -------
    LoraConfig
        A copy of the first config with the union of targets and the largest rank.

    Raises
    ------
    TypeError
        A config is not a LoRA config.
    ValueError
        ``configs`` is empty, or their settings are unsupported or differ.

    Examples
    --------
    >>> from lucid.peft import LoraConfig
    >>> from lucid.peft.helpers import create_dummy_lora_config
    >>> dummy = create_dummy_lora_config(
    ...     [LoraConfig(r=4, target_modules=["q"]), LoraConfig(r=8, target_modules=["v"])]
    ... )
    >>> dummy.r, sorted(dummy.target_modules), dummy.inference_mode
    (8, ['q', 'v'], True)
    """
    if not configs:
        raise ValueError("At least one LoRA configuration is required.")
    targets: set[str] = set()
    rank = 0
    for index, given in enumerate(configs):
        config = _checked(index, given, configs[0])
        assert config.target_modules is not None
        targets.update(config.target_modules)
        rank = max(rank, config.r, *config.rank_pattern.values())

    dummy = copy.deepcopy(configs[0])
    for name in _SHARED_FIELDS:
        values = {getattr(c, name) for c in configs if getattr(c, name) is not None}
        if len(values) > 1:
            raise ValueError(f"Configurations have incompatible {name} values: {sorted(values)}.")
        if values:
            setattr(dummy, name, values.pop())
    dummy.target_modules = targets
    dummy.r = rank
    dummy.rank_pattern = {}
    dummy.exclude_modules = None
    dummy.layers_to_transform = None
    dummy.layers_pattern = None
    dummy.init_lora_weights = True
    dummy.inference_mode = True
    return dummy
