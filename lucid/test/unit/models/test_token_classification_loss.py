"""A token classifier picks its loss by its number of output units.

One unit is a per-token regression (mean squared error over the positions
whose label is not ``-100``), more are cross-entropy — the rule the sequence
classifiers follow.  Over one class, cross-entropy is identically zero.
"""

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.models.text.bert import BERTConfig, BERTForTokenClassification
from lucid.models.text.roformer import RoFormerConfig, RoFormerForTokenClassification
from lucid.models.text.transformer import TransformerConfig, TransformerForTokenClassification

_TINY = {
    "vocab_size": 32,
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 16,
    "hidden_dropout": 0.0,
    "attention_dropout": 0.0,
}

_FAMILIES = {
    "bert": (BERTConfig, BERTForTokenClassification),
    "roformer": (RoFormerConfig, RoFormerForTokenClassification),
    "transformer": (TransformerConfig, TransformerForTokenClassification),
}

_Head = (
    BERTForTokenClassification | RoFormerForTokenClassification | TransformerForTokenClassification
)


def _build(family: str, num_labels: int) -> _Head:
    config_class, model_class = _FAMILIES[family]
    lucid.manual_seed(0)
    return model_class(config_class(num_labels=num_labels, **_TINY)).eval()


def _ids() -> lucid.Tensor:
    return lucid.tensor([[1, 2, 3], [4, 5, 6]])


@pytest.mark.parametrize("family", _FAMILIES)
@pytest.mark.parametrize(
    "labels",
    [[[0, 0, 0], [0, 0, -100]], [[0, 1, 1], [0, -100, 3]], [[0.5, -1.5, 2.0], [0.25, -100.0, 1.0]]],
)
def test_one_unit_regresses_each_kept_token(family: str, labels: list[list[float]]) -> None:
    model = _build(family, 1)
    out = model(_ids(), labels=lucid.tensor(labels))
    predicted = [v for row in out.logits.tolist() for [v] in row]
    wanted = [v for row in labels for v in row]
    errors = [(p - t) ** 2 for p, t in zip(predicted, wanted, strict=True) if t != -100]
    assert out.loss is not None
    assert out.loss.item() == pytest.approx(sum(errors) / len(errors), rel=1e-5)
    out.loss.backward()
    head = model.classifier
    assert isinstance(head, nn.Linear) and head.weight.grad is not None
    assert head.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("family", _FAMILIES)
def test_an_ignored_token_gets_no_gradient(family: str) -> None:
    logits = lucid.tensor([[[1.0], [7.0]]], requires_grad=True)
    loss = _build(family, 1)._compute_token_classification_loss(logits, lucid.tensor([[3, -100]]))
    loss.backward()
    assert loss.item() == 4.0
    assert logits.grad is not None and logits.grad.tolist() == [[[-4.0], [0.0]]]


@pytest.mark.parametrize("family", _FAMILIES)
def test_several_units_stay_cross_entropy(family: str) -> None:
    model = _build(family, 3)
    labels = lucid.tensor([[0, 1, 2], [2, -100, 0]])
    out = model(_ids(), labels=labels)
    expected = F.cross_entropy(out.logits.reshape(6, 3), labels.reshape(6))
    assert out.loss is not None
    assert out.loss.item() == expected.item()


def test_a_label_count_that_is_not_the_token_count_is_refused() -> None:
    with pytest.raises((ValueError, RuntimeError)):
        _build("bert", 1)(_ids(), labels=lucid.tensor([1.0, 2.0]))


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.float32])
def test_one_unit_loss_of_a_large_half_batch_is_finite(dtype: lucid.dtype) -> None:
    # The squared errors sum to 144000, past float16's 65504; their mean is 9.
    logits = lucid.zeros(4, 4001, 1, dtype=dtype, requires_grad=True)
    labels = lucid.full((4, 4001), 3.0)
    labels[:, 0] = -100.0
    loss = _build("bert", 1)._compute_token_classification_loss(logits, labels)
    loss.backward()
    assert loss.dtype is dtype
    assert loss.item() == 9.0
    assert logits.grad is not None and logits.grad.dtype is dtype
    assert logits.grad[0, 0, 0].item() == 0.0
    assert logits.grad[0, 1, 0].item() == pytest.approx(-6.0 / 16000, rel=2e-2)
