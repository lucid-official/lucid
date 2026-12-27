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
    if a.shape != b.shape:
        return False
    b = b.to(a.device)
    return bool(((a == b) | ((a != a) & (b != b))).all().item())  # NaN twice is one value


def settle_tied(
    module: nn.Module, state_dict: dict[str, Tensor], prefix: str
) -> list[tuple[str, list[str]]]:
    """Give the keys of each tied weight the value of the first, in ``state_dict``.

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

    Returns
    -------
    list of (str, list[str])
        For each tied weight, the name whose value the load takes and every name it has,
        as :func:`retie` wants them.

    Warns
    -----
    UserWarning
        Once, naming each key whose value differed and was not used.
    """
    dropped: list[str] = []
    ties: list[tuple[str, list[str]]] = []
    for names in _names_by_weight(module):
        shape = module.get_parameter(names[0]).shape
        given = [
            key
            for key in (prefix + name for name in names)
            if key in state_dict and state_dict[key].shape == shape
        ]
        ties.append((given[0][len(prefix) :] if given else names[0], names))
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
    return ties


def retie(module: nn.Module, ties: list[tuple[str, list[str]]]) -> None:
    """Put one parameter back under every name it had before an assign load.

    An assign load puts a new parameter under each key, so the names of a tied weight
    come out with one each.

    Parameters
    ----------
    module : Module
        The model that was loaded.
    ties : list of (str, list[str])
        What :func:`settle_tied` returned before the load.
    """
    for keep, names in ties:
        weight = module.get_parameter(keep)
        for name in names:
            path, _, leaf = name.rpartition(".")
            setattr(module.get_submodule(path), leaf, weight)
