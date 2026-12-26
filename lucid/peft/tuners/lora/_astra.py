r"""Astra's calibration pass (:func:`preprocess_astra`): eigenvectors of each target's output covariance."""

import os
from collections.abc import Callable, Mapping

import lucid
import lucid.linalg as linalg
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.peft._targeting import _pattern_value
from lucid.peft.tuners.lora._config import AstraConfig, LoraConfig
from lucid.peft.tuners.lora._inits import _ASTRA_VECTORS
from lucid.peft.tuners.lora._loraga import _target_linears


def _targets(model: nn.Module, config: LoraConfig) -> dict[str, nn.Linear]:
    """The ``nn.Linear`` modules ``config`` selects in ``model``, by name."""
    if config.target_modules is None:
        raise ValueError(
            "`target_modules` must be set explicitly for Astra preprocessing because covariance "
            "matrices are collected from the targeted modules."
        )
    return dict(_target_linears(model, config))


def _written(path: str | None) -> bool:
    return path is not None and os.path.exists(path) and os.path.getsize(path) > 0


def _saved_tensors(path: str, device: str) -> dict[str, Tensor]:
    loaded = lucid.load(path, map_location=device)
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected a dict of tensors in {path!r}, got {type(loaded).__name__}")
    return {str(name): value for name, value in loaded.items() if isinstance(value, Tensor)}


def _save_tensors(tensors: dict[str, Tensor], path: str) -> None:
    if folder := os.path.dirname(path):
        os.makedirs(folder, exist_ok=True)
    lucid.save(tensors, path)


def _collecting(
    sums: dict[str, Tensor], counts: dict[str, int], name: str, half: bool
) -> Callable[[object, tuple[Tensor, ...], Tensor | tuple[Tensor, ...]], None]:
    """A forward hook that adds ``output.T @ output`` of the module ``name`` into ``sums``."""

    def hook(module: object, args: tuple[Tensor, ...], output: Tensor | tuple[Tensor, ...]) -> None:
        del module, args
        first = output if isinstance(output, Tensor) else output[0]
        rows = first.detach().reshape(-1, first.shape[-1])
        rows = rows.to(lucid.float16 if half else lucid.float32)
        rows = rows / rows.max().abs()  # the covariance does not depend on the magnitude
        if not bool(lucid.isfinite(rows).all().item()):
            raise ValueError("Invalid value found in output, please check your output data.")
        product = rows.mT @ rows
        if not bool(lucid.isfinite(product).all().item()):
            raise ValueError(f"Invalid value found in the covariance of {name!r}.")
        sums[name] = product if name not in sums else sums[name] + product
        counts[name] = counts.get(name, 0) + 1

    return hook


def _covariances(
    model: nn.Module,
    config: LoraConfig,
    astra: AstraConfig,
    run_model: Callable[[], None] | None,
    hooked_model: nn.Module | None,
) -> dict[str, Tensor]:
    """Each target's mean output covariance: read from the covariance file, or collected by ``run_model``."""
    targets = _targets(model, config)
    path = astra.covariance_file
    if path is not None and _written(path):
        stored = _saved_tensors(path, next(iter(targets.values())).weight.device.type)
        return {name: _held(stored, name, name, path) for name in targets}
    if run_model is None:
        raise ValueError(
            "run_model must be specified when covariance file and cache file aren't built."
        )
    hooked = model if hooked_model is None else hooked_model
    sums: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    was_training = hooked.training
    hooked.eval()
    handles = [
        module.register_forward_hook(
            _collecting(sums, counts, name, astra.use_float16_for_covariance)
        )
        for name, module in _targets(hooked, config).items()
    ]
    try:
        with lucid.no_grad():
            run_model()
    finally:
        for handle in handles:
            handle.remove()
        hooked.train(was_training)
    silent = [name for name in targets if name not in sums]
    if silent:
        raise ValueError(f"`run_model` never called the target modules {silent}")
    means = {name: sums[name] / counts[name] for name in targets}
    if path is not None:
        _save_tensors(means, path)
    return means


def _leading_vectors(
    model: nn.Module, config: LoraConfig, covariances: dict[str, Tensor], verbose: bool
) -> dict[str, Tensor]:
    """``<name>.eigens.S`` (all eigenvalues) and ``<name>.eigens.V`` (the ``r`` leading vectors) of each target."""
    found: dict[str, Tensor] = {}
    for name, module in _targets(model, config).items():
        if verbose:
            print(f"Astra: eigenvectors of {name}")
        rank = _pattern_value(config.rank_pattern, name, config.r)
        width = int(module.weight.shape[0])
        if rank > width:
            raise ValueError(
                f"Astra requires `r` <= out_features but got r={rank} for a layer with weight shape "
                f"{tuple(module.weight.shape)} (max usable r is {width})."
            )
        values, vectors = linalg.eigh(covariances[name].to(lucid.float32))
        found[f"{name}.eigens.S"] = values.detach()
        found[f"{name}.eigens.V"] = vectors[:, -rank:].contiguous()
    return found


def _held(saved: Mapping[str, Tensor], key: str, module: str, path: str | None) -> Tensor:
    """``saved[key]``, the entry of ``module`` in the file ``path``."""
    if key not in saved:
        raise ValueError(
            f"{path!r} holds nothing for the module {module!r}: it was made for other targets; "
            "delete it, or name another file"
        )
    return saved[key]


def preprocess_astra(
    model: nn.Module,
    lora_config: LoraConfig,
    run_model: Callable[[], None] | None = None,
    hooked_model: nn.Module | None = None,
) -> None:
    r"""Prepare ``model`` for ``get_peft_model(model, LoraConfig(init_lora_weights="astra"))``.

    Runs the model on calibration data, takes the covariance of each target
    ``nn.Linear``'s output and keeps its ``r`` leading eigenvectors on the
    module, where the initialisation reads them.

    Parameters
    ----------
    model : nn.Module
        The unadapted base model.
    lora_config : LoraConfig
        Its ``astra_config`` and ``target_modules`` must be set; ``r`` and
        ``rank_pattern`` give each layer's rank.
    run_model : callable, optional
        Takes no argument and runs the model on calibration data.  Needed unless
        a cache or covariance file already exists.
    hooked_model : nn.Module, optional
        The model ``run_model`` runs, if it is not ``model``; its modules are
        matched to ``model``'s by name.

    Raises
    ------
    ValueError
        ``astra_config`` or ``target_modules`` is missing, ``run_model`` is
        needed and not given, a rank exceeds a layer's ``out_features``, or a
        target is never called.

    Examples
    --------
    >>> import lucid
    >>> import lucid.nn as nn
    >>> from lucid.peft import LoraConfig, get_peft_model
    >>> from lucid.peft.tuners.lora import AstraConfig, preprocess_astra
    >>> _ = lucid.manual_seed(0)
    >>> net = nn.Sequential(nn.Linear(6, 4))
    >>> data = lucid.randn(32, 6)
    >>> before = net(data)
    >>> config = LoraConfig(r=2, target_modules=["0"], init_lora_weights="astra",
    ...                     astra_config=AstraConfig())
    >>> preprocess_astra(net, config, run_model=lambda: net(data))
    >>> bool(lucid.allclose(get_peft_model(net, config)(data), before, atol=1e-5))
    True
    """
    astra = lora_config.astra_config
    if astra is None:
        raise ValueError(
            "`lora_config.astra_config` must be set to use Astra. Set `init_lora_weights='astra'` "
            "and pass an `AstraConfig`."
        )
    targets = _targets(model, lora_config)
    if not targets:
        raise ValueError("No target `nn.Linear` modules matched `lora_config.target_modules`.")
    cache = astra.cache_file
    if cache is not None and _written(cache):
        found = _saved_tensors(cache, next(iter(targets.values())).weight.device.type)
    else:
        covariances = _covariances(model, lora_config, astra, run_model, hooked_model)
        found = _leading_vectors(model, lora_config, covariances, astra.verbose)
        if cache is not None:
            _save_tensors(found, cache)
    for name, module in targets.items():
        vectors = _held(found, f"{name}.eigens.V", name, cache)
        module.__dict__[_ASTRA_VECTORS] = vectors.to(module.weight.device)
