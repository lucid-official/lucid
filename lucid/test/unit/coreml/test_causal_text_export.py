"""A causal text model exports with the mask it builds itself (LCD-1251)."""

from pathlib import Path

import pytest

import lucid
import lucid.coreml as cml
import lucid.nn as nn
from lucid.models import create_model

_TINY = {
    "hidden_size": 16,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 32,
    "vocab_size": 32,
    "max_position_embeddings": 16,
}


class _Logits(nn.Module):
    """The logits alone: an export returns tensors, not a model output."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: lucid.Tensor) -> lucid.Tensor:
        return self.model(input_ids).logits


@pytest.mark.parametrize("scale", [1.0, 1000.0], ids=["plain", "large-scores"])
def test_a_causal_bert_exports_and_matches(scale: float, tmp_path: Path) -> None:
    lucid.manual_seed(0)
    model = create_model("bert_base_causal_lm", **_TINY)
    with lucid.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("query.weight", "key.weight")):
                parameter.mul_(scale)
    wrapped = _Logits(model).eval()
    ids = lucid.tensor([[1, 7, 3, 9, 4, 2]]).long()
    exported = cml.export(wrapped, (ids,), str(tmp_path / "bert.mlpackage"))
    try:
        assert exported.verify(wrapped, (ids,), relative=True) < 1e-3
    finally:
        exported.close()
