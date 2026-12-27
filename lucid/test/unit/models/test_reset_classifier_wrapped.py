"""``reset_classifier`` on a model that ``lucid.peft`` has wrapped (LCD-1296).

A head trained in full (``modules_to_save``) is replaced in every copy the
wrapper holds; a head that carries adapter weights is refused with a message
that says what to do, and the model is left as it was.
"""

from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.peft as peft
from lucid.models import create_model
from lucid.test._fixtures.devices import device_dtype_params


def _resnet() -> nn.Module:
    lucid.manual_seed(0)
    return create_model(
        "resnet_18_cls",
        layers=(1, 1, 1, 1),
        hidden_sizes=(8, 16, 32, 64),
        stem_channels=8,
        num_classes=5,
    )


def _head_saved(**extra: object) -> nn.Module:
    config = peft.LoraConfig(
        r=2, target_modules=["layer1.0.conv1"], modules_to_save=["classifier"], **extra
    )
    return peft.get_peft_model(_resnet(), config)


def _x() -> lucid.Tensor:
    lucid.manual_seed(1)
    return lucid.randn(2, 3, 32, 32)


def test_saved_head_is_replaced_in_every_copy() -> None:
    model = _head_saved()
    model.add_adapter("other", peft.LoraConfig(r=2, target_modules=["layer1.0.conv1"],
                                               modules_to_save=["classifier"]))  # fmt: skip
    wrapper = model.classifier
    body = {k: v.numpy().copy() for k, v in model.state_dict().items() if "lora_" in k}
    model.reset_classifier(3)

    assert model.classifier is wrapper and model.config.num_classes == 3
    original = wrapper.original_module
    assert original.out_features == 3 and not original.weight.requires_grad
    for name, copy in wrapper.modules_to_save.items():
        assert copy.out_features == 3
        assert copy.weight is not original.weight
        assert copy.weight.requires_grad == (name == "default")
        assert lucid.equal(copy.weight, original.weight)
    after = model.state_dict()
    for key, value in body.items():
        assert (after[key].numpy() == value).all(), key

    model.train()
    out = model(_x()).logits
    assert out.shape == (2, 3)
    out.sum().backward()
    assert wrapper.modules_to_save["default"].weight.grad is not None
    assert original.weight.grad is None
    with model.disable_adapter():
        assert model(_x()).logits.shape == (2, 3)


def test_saved_head_round_trips_through_the_adapter_file(tmp_path: Path) -> None:
    model = _head_saved()
    model.reset_classifier(3)
    model.classifier.modules_to_save["default"].weight.data.add_(0.5)
    model.eval()
    want = model(_x()).logits.numpy()
    model.save_pretrained(tmp_path)

    base = _resnet()
    base.reset_classifier(3)
    loaded = peft.PeftModel.from_pretrained(base, tmp_path)
    loaded.eval()
    assert loaded(_x()).logits.numpy() == pytest.approx(want, abs=1e-5)


def test_saved_head_with_dropout_is_replaced() -> None:
    lucid.manual_seed(0)
    net = create_model(
        "resnet_18_cls", layers=(1, 1, 1, 1), hidden_sizes=(8, 16, 32, 64),
        stem_channels=8, num_classes=5, dropout=0.2,
    )  # fmt: skip
    model = peft.get_peft_model(
        net,
        peft.LoraConfig(r=2, target_modules=["layer1.0.conv1"], modules_to_save=["classifier"]),
    )
    model.reset_classifier(3)
    model.eval()
    assert model(_x()).logits.shape == (2, 3)


@pytest.mark.parametrize(
    "config",
    [
        peft.LoraConfig(r=2, target_modules=["classifier"]),
        peft.LoraConfig(r=2, target_modules=["classifier"], use_dora=True),
        peft.IA3Config(target_modules=["classifier"], feedforward_modules=["classifier"]),
    ],
    ids=["lora", "dora", "ia3"],
)
def test_adapted_head_is_refused_and_left_alone(config: peft.PeftConfig) -> None:
    model = peft.get_peft_model(_resnet(), config)
    before = {k: v.numpy().copy() for k, v in model.state_dict().items()}
    with pytest.raises(NotImplementedError, match="merge_and_unload.*modules_to_save"):
        model.reset_classifier(3)
    after = model.state_dict()
    assert model.config.num_classes == 5
    assert list(after) == list(before)
    assert all((after[k].numpy() == v).all() for k, v in before.items())
    model.merge_and_unload().reset_classifier(3)


@pytest.mark.parametrize("device, dtype", device_dtype_params((lucid.float32, lucid.float16)))
def test_each_copy_stays_where_its_head_was(device: str, dtype: lucid.dtype) -> None:
    model = peft.get_peft_model(
        _resnet().to(device).to(dtype),
        peft.LoraConfig(r=2, target_modules=["layer1.0.conv1"], modules_to_save=["classifier"]),
    )
    wrapper = model.classifier
    before = [wrapper.original_module, wrapper.modules_to_save["default"]]
    want = [(h.weight.device, h.weight.dtype) for h in before]
    model.reset_classifier(3)
    after = [wrapper.original_module, wrapper.modules_to_save["default"]]
    assert [(h.weight.device, h.weight.dtype) for h in after] == want
    model.eval()
    assert model(_x().to(device).to(dtype)).logits.shape == (2, 3)


def test_refusal_names_the_adapted_layer_under_a_saved_copy() -> None:
    model = peft.get_peft_model(_resnet(), peft.LoraConfig(r=2, target_modules=["classifier"]))
    model.add_adapter(
        "saved",
        peft.LoraConfig(r=2, target_modules=["layer1.0.conv1"], modules_to_save=["classifier"]),
    )
    with pytest.raises(NotImplementedError, match=r"\(lora\.Linear\)"):
        model.reset_classifier(3)
    assert model.config.num_classes == 5
