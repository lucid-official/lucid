"""One value for a weight a checkpoint holds under two names.

A model that ties its LM head to the input table has one parameter for both, and a
checkpoint saved with separate tables has two values for it.  Copying them in module order
left the last one, without a word.  :class:`~lucid.models.PretrainedModel` settles this as
it loads, so every path that ends in ``load_state_dict`` answers the same: the factory's
``pretrained=True``, ``from_pretrained`` and a direct call.  A plain
:class:`lucid.nn.Module` keeps the reference's behaviour, where the last key wins.
"""

import warnings

import lucid.nn as nn
from lucid._tensor.tensor import Tensor

__all__: list[str] = []


def _names_by_weight(module: nn.Module) -> list[list[str]]:
    """The names of each parameter ``module`` holds under more than one, in module order."""
    names: dict[int, list[str]] = {}
    for name, weight in module.named_parameters(remove_duplicate=False):
        names.setdefault(id(weight), []).append(name)
    return [held for held in names.values() if len(held) > 1]


def _same_value(a: Tensor, b: Tensor) -> bool:
    return a.shape == b.shape and bool((a == b.to(a.device)).all().item())


def settle_tied(
    module: nn.Module, state_dict: dict[str, Tensor], prefix: str, *_rest: object
) -> None:
    """Give the keys of each tied weight the value of the first, in ``state_dict``.

    A ``load_state_dict`` pre-hook of every :class:`~lucid.models.PretrainedModel`.

    The first of the module's names wins: the trunk is registered before the head, so a
    table tied to a head takes the input embedding's saved value.  A key whose shape is not
    the weight's takes no part, so loading it still fails as it does untied.

    Parameters
    ----------
    module : Module
        The model being loaded.
    state_dict : dict[str, Tensor]
        The load's own copy of the checkpoint, edited in place.
    prefix : str
        Where ``module``'s keys start in ``state_dict``.
    *_rest : object
        The hook's other arguments, which the rule has no use for.

    Warns
    -----
    UserWarning
        Once, naming each key whose value differed and was not used.
    """
    dropped: list[str] = []
    for names in _names_by_weight(module):
        shape = module.get_parameter(names[0]).shape
        given = [
            key
            for key in (prefix + name for name in names)
            if key in state_dict and state_dict[key].shape == shape
        ]
        for key in given[1:]:
            if not _same_value(state_dict[given[0]], state_dict[key]):
                dropped.append(f"{key!r} (shares its weight with {given[0]!r})")
                state_dict[key] = state_dict[given[0]]
    if dropped:
        warnings.warn(
            f"{type(module).__name__} ties weights that were given different values; the "
            f"first is used and these are not: {', '.join(dropped)}.",
            UserWarning,
            stacklevel=2,
        )
