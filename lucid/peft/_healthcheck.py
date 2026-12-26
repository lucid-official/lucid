"""The report of ``PeftModel.healthcheck``: what looks wrong about an adapted model before training."""

import platform
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final, NamedTuple, Protocol

import lucid.nn as nn
from lucid.peft._config import _PARITY_VERSION, PeftConfig, PeftType
from lucid.peft._heads import CLASSIFIER_HEADS, SPAN_HEADS
from lucid.peft._modules_to_save import ModulesToSaveWrapper
from lucid.peft._status import TunerLayerStatus, TunerModelStatus
from lucid.version import __version__

_HEAD_CLASS_SUFFIXES: Final = (
    "ForSequenceClassification",
    "ForTokenClassification",
    "ForQuestionAnswering",
)
_REPORTED_FIELDS: Final = (
    "task_type",
    "inference_mode",
    "target_modules",
    "target_parameters",
    "modules_to_save",
    "layers_to_transform",
    "layers_pattern",
)


class _Inspected(Protocol):
    """What the report reads of a ``PeftModel``."""

    training: bool

    @property
    def base_model(self) -> nn.Module: ...

    @property
    def peft_config(self) -> dict[str, PeftConfig]: ...

    @property
    def active_adapters(self) -> list[str]: ...

    def get_base_model(self) -> nn.Module: ...

    def get_nb_trainable_parameters(self) -> tuple[int, int]: ...


class _Statuses(NamedTuple):
    """The status of a model whose method has tuner layers."""

    model: TunerModelStatus
    layers: Sequence[TunerLayerStatus]


def _finding(code: str, severity: str, message: str) -> dict[str, str]:
    return {"code": code, "severity": severity, "message": message}


def _json_value(value: object) -> object:
    """``value`` with sets sorted and enums as their value, ready for ``json.dumps``."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return getattr(value, "value", value)
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, set):
        return sorted(str(item) for item in value)
    return str(value)


def _configurations(configs: Mapping[str, PeftConfig]) -> dict[str, object]:
    return {
        name: {
            field: _json_value(value)
            for field in _REPORTED_FIELDS
            if (value := getattr(config, field, None)) is not None
        }
        for name, config in configs.items()
    }


def _runtime(model: _Inspected) -> dict[str, object]:
    base = model.get_base_model()
    config = getattr(base, "config", None)
    dtypes: Counter[str] = Counter()
    devices: set[str] = set()
    for parameter in base.parameters():
        dtypes[str(parameter.dtype).rpartition(".")[2]] += parameter.numel()
        devices.add(parameter.device.type)
    device_map = getattr(base, "hf_device_map", None)
    return {
        "model_name_or_path": getattr(config, "name_or_path", None),
        "model_type": getattr(config, "model_type", None),
        "revision": getattr(config, "_commit_hash", None),
        "training": model.training,
        "activation_checkpointing": bool(getattr(base, "is_gradient_checkpointing", False)),
        "parameter_dtypes": dict(sorted(dtypes.items())),
        "parameter_devices": sorted(devices),
        "hf_device_map_devices": (
            None
            if not isinstance(device_map, Mapping)
            else sorted({str(device) for device in device_map.values()})
        ),
        "quantization": {
            "is_loaded_in_4bit": bool(getattr(base, "is_loaded_in_4bit", False)),
            "is_loaded_in_8bit": bool(getattr(base, "is_loaded_in_8bit", False)),
            "method": _json_value(getattr(base, "quantization_method", None)),
        },
    }


def _parameter_findings(
    trainable: int, total: int, minimum: int, percent_limit: float
) -> tuple[float, list[dict[str, str]]]:
    percent = 100 * trainable / total if total else 0.0
    findings: list[dict[str, str]] = []
    if trainable < minimum:
        findings.append(
            _finding(
                "TOO_FEW_TRAINABLE_PARAMETERS",
                "error",
                f"The model should have at least {minimum} trainable parameter(s).",
            )
        )
    elif percent > percent_limit:
        findings.append(
            _finding(
                "HIGH_TRAINABLE_PARAMETER_FRACTION",
                "warning",
                f"{percent:.2f}% of model parameters are trainable; expected no more than "
                f"{percent_limit}% for PEFT training.",
            )
        )
    return percent, findings


def _state_findings(status: TunerModelStatus) -> list[dict[str, str]]:
    """What the layers say about being enabled, active and merged."""
    findings: list[dict[str, str]] = []
    if status.enabled == "irregular":
        findings.append(
            _finding(
                "IRREGULAR_ADAPTER_ENABLED_STATE",
                "error",
                "Adapter layers are not consistently enabled.",
            )
        )
    elif not status.enabled:
        findings.append(
            _finding("ADAPTERS_DISABLED", "warning", "All adapter layers are disabled.")
        )
    if status.active_adapters == "irregular":
        findings.append(
            _finding(
                "IRREGULAR_ACTIVE_ADAPTERS",
                "error",
                "Active adapters differ across adapter layers.",
            )
        )
    if status.merged_adapters == "irregular":
        findings.append(
            _finding(
                "IRREGULAR_MERGED_ADAPTERS",
                "error",
                "Merged adapters differ across adapter layers.",
            )
        )
    elif status.merged_adapters:
        merged = ", ".join(f"'{name}'" for name in status.merged_adapters)
        findings.append(
            _finding(
                "MERGED_ADAPTERS",
                "warning",
                f"Adapter(s) {merged} is/are merged; unmerge them before training.",
            )
        )
    return findings


def _training_findings(status: TunerModelStatus) -> list[dict[str, str]]:
    """What the adapters' ``requires_grad`` says."""
    if "irregular" in status.requires_grad.values():
        return [
            _finding(
                "IRREGULAR_REQUIRES_GRAD",
                "error",
                "Adapter parameters do not consistently have requires_grad set across adapter layers.",
            )
        ]
    if status.active_adapters == "irregular":
        return []
    frozen = [n for n in status.active_adapters if status.requires_grad.get(n) is False]
    if not frozen:
        return []
    return [
        _finding(
            "ACTIVE_ADAPTERS_NOT_TRAINABLE",
            "warning",
            f"Active adapter(s) {', '.join(frozen)} are not trainable.",
        )
    ]


def _head_findings(model: _Inspected) -> list[dict[str, str]]:
    """A task head that was made with random weights and is not saved with the adapter."""
    base = model.get_base_model()
    architectures = getattr(getattr(base, "config", None), "architectures", None)
    name = type(base).__name__
    if not name.endswith(_HEAD_CLASS_SUFFIXES) or not architectures or name in architectures:
        return []
    heads = [
        child_name
        for child_name, child in base.named_children()
        if child_name in (*CLASSIFIER_HEADS, *SPAN_HEADS)
        and not isinstance(child, ModulesToSaveWrapper)
    ]
    if not heads:
        return []
    listed = ", ".join(f"'{head}'" for head in heads)
    return [
        _finding(
            "TASK_HEAD_NOT_SAVED",
            "warning",
            f"The task head {listed} was newly initialized when the base model was loaded but is "
            "not in `modules_to_save`, so it is not saved with the adapter. Loading the adapter "
            "later gives a different random head. Set `task_type` in the PEFT config or add the "
            "head to `modules_to_save`.",
        )
    ]


def _summary_and_state(
    model: _Inspected, statuses: _Statuses | None
) -> tuple[dict[str, object], dict[str, object]]:
    """The ``summary`` and ``adapter_state`` entries, with the layer fields if the method has layers."""
    configs = model.peft_config
    summary: dict[str, object] = {
        "model_id": getattr(getattr(model, "config", None), "name_or_path", None) or "other",
        "base_model_type": type(model.get_base_model()).__name__,
    }
    if statuses is None:
        summary["peft_types"] = {name: str(c.peft_type) for name, c in configs.items()}
        if any(c.peft_type is PeftType.ADAPTION_PROMPT for c in configs.values()):
            summary["adapter_model_type"] = type(model.base_model).__name__
        state: dict[str, object] = {
            "active_adapters": model.active_adapters,
            "available_adapters": sorted(configs),
        }
        return summary, state
    status = statuses.model
    summary["adapter_model_type"] = status.adapter_model_type
    summary["peft_types"] = status.peft_types
    summary["num_adapter_layers"] = status.num_adapter_layers
    summary["adapter_layer_types"] = {
        adapter: dict(
            Counter(
                layer.module_type
                for layer in statuses.layers
                if adapter in layer.available_adapters
            ).most_common()
        )
        for adapter in status.available_adapters
    }
    state = {
        "enabled": status.enabled,
        "active_adapters": status.active_adapters,
        "merged_adapters": status.merged_adapters,
        "requires_grad": status.requires_grad,
        "available_adapters": status.available_adapters,
        "devices": status.devices,
        "quantization_backend": getattr(status, "quantization_backend", None),
    }
    return summary, state


def _run_healthcheck(
    model: _Inspected,
    statuses: _Statuses | None,
    min_trainable_params: int,
    max_trainable_params_percent: float,
) -> dict[str, object]:
    """The report of ``model``; ``statuses`` is ``None`` for a method without tuner layers."""
    trainable, total = model.get_nb_trainable_parameters()
    percent, findings = _parameter_findings(
        trainable, total, min_trainable_params, max_trainable_params_percent
    )
    summary, state = _summary_and_state(model, statuses)
    summary.update(trainable_params=trainable, total_params=total, trainable_percent=percent)
    if statuses is not None:
        findings += _state_findings(statuses.model) + _training_findings(statuses.model)
        findings += _head_findings(model)
    return {
        "is_ready": not any(finding["severity"] == "error" for finding in findings),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "peft_version": _PARITY_VERSION,
            "lucid_version": __version__,
        },
        "summary": summary,
        "adapter_configurations": _configurations(model.peft_config),
        "model_runtime": _runtime(model),
        "adapter_state": state,
        "findings": findings,
    }


def _mapping(value: object) -> Mapping[str, object]:
    assert isinstance(value, Mapping)
    return value


def _names(value: object) -> str:
    """A list of adapter names as one line; ``"irregular"`` as it is."""
    if isinstance(value, str):
        return value
    assert isinstance(value, list)
    return ", ".join(str(name) for name in value) or "none"


def _format_healthcheck(report: Mapping[str, object], sep: str = ", ", indent: str = "  ") -> str:
    """``report`` as a short text."""
    summary = _mapping(report["summary"])
    state = _mapping(report["adapter_state"])
    environment = _mapping(report["environment"])
    runtime = _mapping(report["model_runtime"])
    types = ", ".join(f"{n} ({t})" for n, t in _mapping(summary["peft_types"]).items())
    dtypes = ", ".join(f"{k}={v:,}" for k, v in _mapping(runtime["parameter_dtypes"]).items())
    counts = [
        f"trainable: {summary['trainable_params']:,}",
        f"total: {summary['total_params']:,}",
        f"percent trainable: {summary['trainable_percent']:.4f}%",
    ]
    if "num_adapter_layers" in summary:
        counts.append(f"adapter layers: {summary['num_adapter_layers']}")
    states = [f"adapter is enabled: {state['enabled']}"] if "enabled" in state else []
    states.append(f"active: {_names(state['active_adapters'])}")
    if "merged_adapters" in state:
        states.append(f"merged: {_names(state['merged_adapters'])}")
    else:
        states.append(f"available: {_names(state['available_adapters'])}")
    lines = [
        "PEFT healthcheck",
        sep.join(
            (
                f"Model:\n{indent}ID: {summary['model_id']}",
                f"type: {summary['base_model_type']}",
                f"adapters: {types}",
            )
        ),
        sep.join(
            (
                f"Environment:\n{indent}peft: {environment['peft_version']}",
                f"lucid: {environment['lucid_version']}",
                f"Python: {environment['python_version']}",
            )
        ),
        sep.join(
            (
                f"Runtime:\n{indent}training: {runtime['training']}",
                f"devices: {_names(runtime['parameter_devices'])}",
                f"dtypes: {dtypes}",
                f"activation checkpointing: {runtime['activation_checkpointing']}",
            )
        ),
        f"Parameters:\n{indent}" + sep.join(counts),
        f"State:\n{indent}" + sep.join(states),
    ]
    if "adapter_layer_types" in summary:
        lines.append("Layer types:")
        for adapter, kinds in _mapping(summary["adapter_layer_types"]).items():
            lines.append(f"{indent}{adapter}:")
            lines.append(2 * indent + sep.join(f"{k}={v}" for k, v in _mapping(kinds).items()))
    findings = report["findings"]
    assert isinstance(findings, list)
    if findings:
        lines.append("Findings:")
        lines += [f"{indent}{f['severity'].upper()}: {f['message']}" for f in findings]
    return "\n".join(lines)
