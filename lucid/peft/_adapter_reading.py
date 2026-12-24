"""Reading a saved adapter directory: its tensors, and its config with them (private)."""

import os
from typing import Final

from lucid._tensor.tensor import Tensor
from lucid.peft._adapter_file import _AdapterFile
from lucid.peft._config import PeftConfig, _adapter_directory
from lucid.serialization import load_safetensors

_WEIGHTS_NAME: Final = "adapter_model.safetensors"
_PICKLE_WEIGHTS_NAME: Final = "adapter_model.bin"


def _adapter_weights(directory: str, device: str | None = None) -> dict[str, Tensor]:
    """The tensors of the adapter saved in ``directory``, on ``device`` if one is named."""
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


def _read_adapter(model_id: str | os.PathLike[str]) -> _AdapterFile[PeftConfig]:
    """The config and tensors of the adapter saved in the directory ``model_id``."""
    directory = _adapter_directory(model_id)
    return _AdapterFile(PeftConfig.from_pretrained(directory), _adapter_weights(directory))
