"""``create_dummy_lora_config``: one no-op config with room for several LoRA adapters."""

from types import ModuleType

import pytest

import lucid.nn as nn
from lucid.peft import AdaLoraConfig, LoraConfig, get_peft_model
from lucid.peft.helpers import create_dummy_lora_config
from lucid.test.unit.peft._parity import adapter_library


def _config(**kw: object) -> LoraConfig:
    return LoraConfig(**{"target_modules": ["0"], **kw})  # type: ignore[arg-type]


def test_the_union_of_targets_at_the_largest_rank() -> None:
    dummy = create_dummy_lora_config(
        [
            _config(r=2, rank_pattern={"0": 6}),
            _config(r=4, target_modules=["2"], task_type="SEQ_CLS"),
        ]
    )
    assert (dummy.r, sorted(dummy.target_modules or []), dummy.rank_pattern) == (6, ["0", "2"], {})
    assert dummy.task_type == "SEQ_CLS" and dummy.inference_mode
    net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
    assert get_peft_model(net, LoraConfig(r=dummy.r, target_modules=["0", "2"]))


@pytest.mark.parametrize(
    ("configs", "error", "match"),
    [
        ([], ValueError, "At least one LoRA configuration"),
        (
            [AdaLoraConfig(target_modules=["0"], total_step=1)],
            TypeError,
            "must be a LoRA configuration",
        ),
        ([_config(target_modules="all-linear")], ValueError, "nonempty target_modules"),
        ([_config(bias="all")], ValueError, "unsupported bias"),
        ([_config(modules_to_save=["h"])], ValueError, "unsupported modules_to_save"),
        ([_config(), _config(fan_in_fan_out=True)], ValueError, "fan_in_fan_out"),
        ([_config(), _config(use_rslora=True)], ValueError, "for use_rslora"),
        (
            [_config(task_type="SEQ_CLS"), _config(task_type="CAUSAL_LM")],
            ValueError,
            "incompatible task_type",
        ),
    ],
)
def test_what_cannot_be_combined_is_refused(
    configs: list[LoraConfig], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        create_dummy_lora_config(configs)


@pytest.mark.parity
def test_the_result_is_the_references(ref: ModuleType) -> None:
    del ref
    adapter_library()
    from peft.helpers import create_dummy_lora_config as theirs
    from peft import LoraConfig as TheirConfig

    given = [
        {"r": 2, "target_modules": ["0"], "rank_pattern": {"0": 6}},
        {"r": 4, "target_modules": ["2"], "base_model_name_or_path": "m"},
    ]
    a = create_dummy_lora_config([LoraConfig(**kw) for kw in given])  # type: ignore[arg-type]
    b = theirs([TheirConfig(**kw) for kw in given])
    for name in (
        "r",
        "rank_pattern",
        "init_lora_weights",
        "inference_mode",
        "base_model_name_or_path",
    ):
        assert getattr(a, name) == getattr(b, name), name
    assert set(a.target_modules or []) == set(b.target_modules)
