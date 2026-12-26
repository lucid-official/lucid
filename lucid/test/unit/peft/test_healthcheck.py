"""``PeftModel.healthcheck``: what a model looks like before training, and what looks wrong.

The ``parity`` test puts the same adapter in both libraries, breaks both the same way and
compares the finding codes and the adapter state.
"""

import json
from types import ModuleType

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, PeftType, PromptTuningConfig, get_peft_model
from lucid.test.unit.peft._parity import adapter_library
from lucid.test.unit.peft._tuner_recipes import RECIPES


def _peft(**kw: object) -> PeftModel:
    lucid.manual_seed(0)
    net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
    config = LoraConfig(r=2, target_modules=["0", "2"], **kw)  # type: ignore[arg-type]
    return get_peft_model(net, config)


def _codes(report: dict[str, object]) -> list[str]:
    findings = report["findings"]
    assert isinstance(findings, list)
    return [finding["code"] for finding in findings]


def test_a_fresh_adapter_is_ready_and_the_report_is_json() -> None:
    report = _peft().healthcheck()
    assert report["is_ready"] is True and _codes(report) == []
    assert json.loads(json.dumps(report))["summary"]["num_adapter_layers"] == 2


@pytest.mark.parametrize(
    ("spoil", "codes"),
    [
        (lambda peft: peft.merge_adapter(), ["MERGED_ADAPTERS"]),
        (lambda peft: peft.base_model.disable_adapter_layers(), ["ADAPTERS_DISABLED"]),
        (
            lambda peft: peft.base_model.model[0].lora_A["default"].weight.requires_grad_(False),
            ["IRREGULAR_REQUIRES_GRAD"],
        ),
    ],
    ids=["merged", "disabled", "irregular_grad"],
)
def test_a_spoiled_state_is_reported(spoil: object, codes: list[str]) -> None:
    peft = _peft()
    assert callable(spoil)
    spoil(peft)
    assert _codes(peft.healthcheck()) == codes


def test_the_parameter_counts_are_judged() -> None:
    peft = _peft()
    assert _codes(peft.healthcheck(min_trainable_params=10**6)) == ["TOO_FEW_TRAINABLE_PARAMETERS"]
    assert not peft.healthcheck(min_trainable_params=10**6)["is_ready"]
    assert _codes(peft.healthcheck(max_trainable_params_percent=1)) == [
        "HIGH_TRAINABLE_PARAMETER_FRACTION"
    ]


def test_a_method_without_tuner_layers_reports_without_layer_fields(
    device: str, tmp_path: object
) -> None:
    del tmp_path
    recipe = RECIPES[PeftType.PROMPT_TUNING]
    peft = get_peft_model(
        recipe.base(lucid.float32, device),
        PromptTuningConfig(num_virtual_tokens=2, task_type="CAUSAL_LM"),
    )
    report = peft.healthcheck()
    summary = report["summary"]
    assert isinstance(summary, dict) and "num_adapter_layers" not in summary
    assert summary["peft_types"] == {"default": "PROMPT_TUNING"}


def test_the_text_holds_the_sections_and_the_findings() -> None:
    peft = _peft()
    peft.merge_adapter()
    lines: list[str] = []
    peft.print_healthcheck(lines.append, sep="; ")
    text = lines[0]
    for heading in ("PEFT healthcheck", "Model:", "Runtime:", "Parameters:", "Layer types:"):
        assert heading in text
    assert "WARNING: Adapter(s) 'default' is/are merged" in text


@pytest.mark.parity
def test_the_findings_and_state_are_the_references(ref: ModuleType) -> None:
    library = adapter_library()
    mine = _peft()
    twin = ref.nn.Sequential(ref.nn.Linear(8, 8), ref.nn.ReLU(), ref.nn.Linear(8, 8))
    theirs = library.get_peft_model(twin, library.LoraConfig(r=2, target_modules=["0", "2"]))
    for peft in (mine, theirs):
        peft.merge_adapter()
    a, b = mine.healthcheck(), theirs.healthcheck()
    assert _codes(a) == [f["code"] for f in b["findings"]]
    assert a["adapter_state"]["merged_adapters"] == b["adapter_state"]["merged_adapters"]
    assert a["adapter_state"]["requires_grad"] == b["adapter_state"]["requires_grad"]
    for key in ("trainable_params", "total_params", "num_adapter_layers", "peft_types"):
        assert a["summary"][key] == b["summary"][key], key
    assert a["adapter_configurations"]["default"].keys() == (
        b["adapter_configurations"]["default"].keys()
    )
