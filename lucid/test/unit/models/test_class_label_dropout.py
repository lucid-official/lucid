"""Label dropout follows ``self.training`` (LCD-1217).

DiT, MeanFlow and TVM replaced class labels with the null token in ``eval()``
too, so a validation loss was noisy and biased.  Every registered generator
whose config has a ``class_dropout`` field is swept, so a new family is covered.
"""

import dataclasses
from typing import TYPE_CHECKING

import pytest

import lucid
from lucid.models import create_model
from lucid.models._registry import _REGISTRY

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

_CLASSES = 10
_TINY: dict[str, object] = dict(
    sample_size=8, hidden_size=32, depth=1, num_heads=4, num_classes=_CLASSES
)


def _has_class_dropout(name: str) -> bool:
    entry = _REGISTRY[name]
    return (
        entry.task == "image-generation"
        and entry.default_config is not None
        and any(f.name == "class_dropout" for f in dataclasses.fields(entry.default_config))
    )


# A pixel family whose patch and class tokens the latent-sized ``_TINY`` cannot hold.
_EXTRA: dict[str, dict[str, object]] = {
    "jit": dict(
        patch_size=2,
        in_channels=4,
        out_channels=4,
        bottleneck_dim=8,
        in_context_len=2,
        in_context_start=0,
    ),
}

_FACTORIES = sorted(name for name in _REGISTRY if _has_class_dropout(name))


def test_the_sweep_finds_the_label_conditioned_generators() -> None:
    assert {_REGISTRY[name].family for name in _FACTORIES} >= {"dit", "jit", "mean_flow", "tvm"}


def _labels_seen(factory: str, training: bool) -> list[int]:
    """The labels the network is last given in one forward at dropout 1.

    Earlier calls may be unconditional by design (guidance targets).
    """
    lucid.manual_seed(0)
    extra = _EXTRA.get(_REGISTRY[factory].family, {})
    model = create_model(factory, class_dropout=1.0, **_TINY, **extra).train(training)
    seen: list[list[int]] = []

    def record(_module: object, args: tuple[Tensor, ...]) -> None:
        seen.append(args[0].tolist())

    hooks = [
        module.register_forward_pre_hook(record)
        for name, module in model.named_modules()
        if name.endswith("label_embed") and not name.startswith("target_network")
    ]
    assert hooks
    model(lucid.randn(4, 4, 8, 8), labels=lucid.tensor([1, 2, 3, 4]).long())
    return seen[-1]


@pytest.mark.parametrize("factory", _FACTORIES)
def test_labels_are_dropped_only_in_training(factory: str) -> None:
    assert _labels_seen(factory, training=False) == [1, 2, 3, 4]
    assert _labels_seen(factory, training=True) == [_CLASSES] * 4
