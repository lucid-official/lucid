"""What a saved adapter's tensors mean, by who wrote the file and when (private).

The reference adapter library before 0.22.0 applied the ``out_proj`` factors of
an ``nn.MultiheadAttention`` twice.  This library has always applied them once,
so a file of its own never needs a change, whatever ``peft_version`` it
carries: releases up to 3.16.4 kept the version of the file an adapter was read
from.  Who wrote a file is told by where its ``safetensors`` header holds
``__metadata__``: this library writes it after the tensors, the reference's
writer before them.
"""

import json
import os
import re
import warnings
from typing import Final, Literal

from lucid._tensor.tensor import Tensor
from lucid.peft._config import PeftConfig
from lucid.peft.tuners._prompt._encoder import _LayerOrder, _shares_decoder_layers

#: The ``lora_B`` of an ``nn.MultiheadAttention``'s output projection, as a file keys it.
_MHA_OUTPUT_B: Final = ".base_layer.out_proj.lora_B.weight"

#: The key of a weights file's metadata that says how its prefix is shared out over decoder layers.
_LAYER_ORDER_KEY: Final = "lucid_prefix_layer_order"

type _Writer = Literal["lucid", "reference"]


def _applied_twice(version: str) -> bool:
    """Whether the reference's release ``version`` applied the ``out_proj`` factors twice.

    As the reference decides it: every release before 0.22.0, but not the development
    builds after 0.21.0, which already applied them once.
    """
    number, _, _ = version.partition("@")
    parts = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", number)
    if parts is None:
        raise ValueError(f"peft_version={version!r} is not a version number")
    release = tuple(int(part or 0) for part in parts.groups())
    return release < (0, 21, 1) or ("dev" not in number and release < (0, 22, 0))


def _header_of(weights_path: str) -> dict[str, object]:
    """The header of a ``safetensors`` file that has been read once, so is sound."""
    with open(weights_path, "rb") as handle:
        header: dict[str, object] = json.loads(
            handle.read(int.from_bytes(handle.read(8), "little"))
        )
    return header


def _config_fields(directory: str) -> dict[str, object]:
    """What ``adapter_config.json`` in ``directory`` holds, or nothing without one."""
    path = os.path.join(directory, "adapter_config.json")
    return PeftConfig.from_json_file(path) if os.path.isfile(path) else {}


def _file_layer_order(
    directory: str, weights_name: str, config: PeftConfig, adapter_name: str
) -> _LayerOrder | None:
    """How the prefix in ``directory``'s file is to be shared out, or ``None`` where ``config`` has no order.

    It only reads, so it is asked before the model changes.

    The file's metadata says it; without that, a file this library wrote is one of its releases
    up to 3.17.0, and any other follows the reference.  Where the files do not say who wrote
    them, the reference's reading is taken with a warning that names the other.
    """
    layers = getattr(config, "num_layers", None)
    if not _shares_decoder_layers(config) or layers == 1:
        return None
    path = os.path.join(directory, weights_name)
    metadata = _header_of(path).get("__metadata__")
    stated = metadata.get(_LAYER_ORDER_KEY) if isinstance(metadata, dict) else None
    if stated == "reference" or stated == "per_layer":
        return "reference" if stated == "reference" else "per_layer"
    if stated is not None:
        raise ValueError(f"{path!r} states an unknown {_LAYER_ORDER_KEY}: {stated!r}")
    writer = _writer_of(path, _config_fields(directory))
    if writer == "lucid":
        return "per_layer"
    if writer is None:
        warnings.warn(
            f"Adapter '{adapter_name}' in {directory!r} does not say which library wrote it, and "
            "its prefix is read as the reference's. If this library wrote it in 3.17.0 or older, "
            "it needs the legacy layout: call "
            f"set_prefix_layer_order('per_layer', adapter_name='{adapter_name}') on the model.",
            skip_file_prefixes=(os.path.dirname(__file__),),
        )
    return "reference"


def _writer_of(weights_path: str, fields: dict[str, object]) -> _Writer | None:
    """Which library wrote the adapter, or ``None`` when the files do not tell."""
    mapping = fields.get("auto_mapping")
    library = mapping.get("parent_library") if isinstance(mapping, dict) else None
    if isinstance(library, str) and library.split(".")[0] == "lucid":
        return "lucid"
    names = list(_header_of(weights_path))
    if "__metadata__" not in names:
        return None
    return "reference" if names[0] == "__metadata__" else "lucid"


def _in_current_convention(
    weights: dict[str, Tensor], directory: str, weights_name: str, adapter_name: str
) -> dict[str, Tensor]:
    """``weights`` as they apply once each: the factors an older reference file holds, doubled.

    A file of this library is returned as it is.  Where the files do not say who wrote
    them, and their release does not settle it, ``ValueError`` names both ways out.
    """
    doubled = [key for key in weights if key.endswith(_MHA_OUTPUT_B)]
    if not doubled:
        return weights
    fields = _config_fields(directory)
    version = fields.get("peft_version")
    if isinstance(version, str) and not _applied_twice(version):
        return weights
    writer = _writer_of(os.path.join(directory, weights_name), fields)
    if writer == "lucid":
        return weights
    if writer is None:
        raise ValueError(
            f"Adapter '{adapter_name}' in {directory!r} does not say which library wrote it, "
            "so how often its out_proj LoRA weights of MultiheadAttention apply is unknown. "
            "If this library wrote it, or the reference adapter library from 0.22.0, set "
            '"peft_version" to "0.22.0" in adapter_config.json. If the reference wrote it '
            f"before 0.22.0, multiply every '*{_MHA_OUTPUT_B}' tensor by 2 and set it too."
        )
    warnings.warn(
        f"Adapter '{adapter_name}' was saved with PEFT < 0.22.0, which applied the out_proj "
        "LoRA weights of MultiheadAttention twice. They were doubled to keep the outputs of "
        "the adapter unchanged.",
        stacklevel=4,
    )
    return {key: value * 2 if key in doubled else value for key, value in weights.items()}
