"""The objective of every classification head (LCD-1216).

Softmax cross-entropy over one class is identically zero, so a classifier
built with one output unit trained nothing: loss 0 and no gradient.
``classification_loss`` owns the choice (one unit: mean squared error, more:
cross-entropy); the registry-driven test below makes a new family go through it.
"""

from typing import TYPE_CHECKING

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.models import create_model
from lucid.models._registry import _REGISTRY
from lucid.models._utils._classification import classification_loss
from lucid.test.unit.models.test_reset_classifier import _TINY

if TYPE_CHECKING:
    from lucid._tensor.tensor import Tensor

# Registered under a classification task, but with no head whose width the
# user's label count sets.
_NOT_A_LABEL_HEAD = {
    "BERTForNextSentencePrediction": "two classes by definition",
    "BERTForPreTraining": "two next-sentence classes by definition",
    "BERTForQuestionAnswering": "scores positions of the sequence",
    "RoFormerForQuestionAnswering": "scores positions of the sequence",
    "RoFormerForMultipleChoice": "scores the choices against each other",
    "CLIPForZeroShotImageClassification": "no labels; classes are sentences",
}

_TEXT: dict[str, object] = dict(
    vocab_size=50,
    num_hidden_layers=1,
    hidden_size=32,
    num_attention_heads=4,
    intermediate_size=64,
    max_position_embeddings=32,
)
_TEXT_EXTRA: dict[str, dict[str, object]] = {
    "gpt": dict(pad_token_id=0),
    "gpt2": dict(bos_token_id=49, eos_token_id=49, pad_token_id=0),
}

# Fields a family's shrinking overrides do not cover, for the factories that
# set them.
_SHRINK_MORE: dict[str, dict[str, object]] = {
    "coatnet_6_cls": dict(mixed_s3=None),
    "coatnet_7_cls": dict(mixed_s3=None),
    "cspdarknet_53_cls": dict(
        depths=(1, 1, 1, 1, 1),
        out_chs=(16, 16, 16, 16, 16),
        groups=(1, 1, 1, 1, 1),
    ),
}


def _factories(task: str) -> list[str]:
    return sorted(
        name
        for name, entry in _REGISTRY.items()
        if entry.task == task
        and entry.model_class is not None
        and entry.model_class.__name__ not in _NOT_A_LABEL_HEAD
    )


def _train_step(model: nn.Module, x: Tensor, labels: Tensor) -> None:
    """One backward pass; the loss and every one-unit head must be live."""
    out = model(x, labels=labels)
    assert out.loss is not None
    assert out.loss.item() > 0.0
    out.loss.backward()
    heads = [m for m in model.modules() if isinstance(m, nn.Linear) and m.out_features == 1]
    assert heads
    for head in heads:
        assert head.weight.grad is not None
        assert head.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("factory", _factories("image-classification"))
def test_one_unit_image_classifier_trains(factory: str) -> None:
    family = _REGISTRY[factory].family
    _, overrides, shape = _TINY[family]
    lucid.manual_seed(0)
    overrides = {**overrides, **_SHRINK_MORE.get(factory, {})}
    model = create_model(factory, num_classes=1, **overrides).train()
    batch = max(shape[0], 2)
    x = lucid.randn(batch, *shape[1:])
    _train_step(model, x, lucid.linspace(0.3, 2.7, batch))


@pytest.mark.parametrize("factory", _factories("sequence-classification"))
def test_one_unit_sequence_classifier_trains(factory: str) -> None:
    family = _REGISTRY[factory].family
    overrides = {**_TEXT, **_TEXT_EXTRA.get(family, {})}
    lucid.manual_seed(0)
    model = create_model(factory, num_labels=1, **overrides).train()
    ids = lucid.tensor([[5, 7, 9], [3, 4, 6]]).long()
    _train_step(model, ids, lucid.tensor([0.7, 2.7]))
    model.zero_grad()
    # Integer scores are regression targets too.
    _train_step(model, ids, lucid.tensor([3, 1]).long())


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_more_units_is_cross_entropy_bit_for_bit(smoothing: float) -> None:
    lucid.manual_seed(0)
    values = lucid.randn(4, 5)
    labels = lucid.tensor([0, 4, 2, 2]).long()
    ours = values.detach().requires_grad_(True)
    ref = values.detach().requires_grad_(True)
    a = classification_loss(ours, labels, label_smoothing=smoothing)
    b = F.cross_entropy(ref, labels, label_smoothing=smoothing)
    a.backward()
    b.backward()
    assert a.item() == b.item()
    assert ours.grad is not None and ref.grad is not None
    assert ours.grad.tolist() == ref.grad.tolist()


def test_one_unit_takes_labels_in_the_logits_dtype() -> None:
    logits = lucid.tensor([[1.0], [2.0]])
    for labels in (lucid.tensor([[3.0], [2.0]]), lucid.tensor([3, 2]).long()):
        assert classification_loss(logits, labels).item() == 2.0


def test_one_unit_refuses_a_wrong_label_count() -> None:
    with pytest.raises(ValueError, match="one label per sample"):
        classification_loss(lucid.randn(3, 1), lucid.tensor([1.0]))
