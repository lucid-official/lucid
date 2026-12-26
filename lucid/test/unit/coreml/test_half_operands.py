"""A constant beside an explicit float16 value takes that value's type (LCD-1273).

A model may keep part of its work in half (``x.half()``) inside a FLOAT32 package.  Core ML
refuses an operation whose operands mix the two widths, so every constant an emitter writes
in the body precision has to follow the operand, whichever operation it belongs to.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.coreml as cml
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.test._helpers.compare import assert_close

pytestmark = pytest.mark.skipif(
    not hasattr(_C_engine, "coreml"), reason="the engine was built without the Core ML writer"
)

_T = lucid.Tensor


def _attend(**kwargs: object) -> Callable[[_T], _T]:
    return lambda x: F.scaled_dot_product_attention(x, x, x, **kwargs)


_HALF: dict[str, Callable[[_T], _T]] = {
    "add": lambda x: x + 1.5,
    "rsub": lambda x: 1.0 - x,
    "mul": lambda x: x * 0.25,
    "rdiv": lambda x: 1.0 / x,
    "pow": lambda x: x**2.0,
    "compare": lambda x: (x > 2.0).half(),
    "to-bool": lambda x: x.bool().half(),
    "clip": lambda x: x.clip(1.5, 4.0),
    "relu6": F.relu6,
    "leaky-relu": lambda x: F.leaky_relu(2.5 - x, 0.1),
    "elu": lambda x: F.elu(2.5 - x),
    "gelu": F.gelu,
    "silu": F.silu,
    "softplus": F.softplus,
    "hardswish": F.hardswish,
    "hardsigmoid": F.hardsigmoid,
    "softmax": lambda x: F.softmax(x, dim=-1),
    "log-softmax": lambda x: F.log_softmax(x, dim=-1),
    "amax": lambda x: x.amax(dim=-1),
    "amin": lambda x: x.amin(),
    "sum": lambda x: x.sum(dim=1),
    "mean": lambda x: x.mean(dim=-1),
    "var": lambda x: x.var(dim=-1),
    "tril": lambda x: lucid.tril(x, 1),
    "masked-fill": lambda x: lucid.masked_fill(x, x > 3.0, -2.0),
    "where-scalar": lambda x: lucid.where(x > 3.0, x, lucid.zeros_like(x)),
    "arange": lambda x: x + lucid.arange(2).half(),
    "full": lambda x: x * lucid.full((3, 2), 0.5, dtype=lucid.float16),
    "layer-norm": lambda x: F.layer_norm(x, (2,)),
    "normalize": lambda x: F.normalize(x, dim=-1),
    "sdpa": _attend(),
    "sdpa-causal": _attend(is_causal=True),
    "sdpa-bool-mask": _attend(attn_mask=lucid.eye(3) > 0.5),
    "sdpa-float-mask": _attend(attn_mask=lucid.zeros(3, 3).half()),
    "sdpa-traced-mask": lambda x: _attend(attn_mask=(x[..., :1] > 2.0).expand(1, 3, 3))(x),
}


class _Half(nn.Module):
    """Run ``fn`` in float16, with a float32 input and output."""

    def __init__(self, fn: Callable[[_T], _T]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: _T) -> _T:
        return self.fn(x.half()).float()


def _predict(model: nn.Module, x: _T, precision: cml.Precision, folder: Path) -> _T:
    with cml.export(model.eval(), x, folder / "m.mlpackage", precision=precision) as package:
        return package.predict(x)


@pytest.mark.parametrize("precision", [cml.Precision.FLOAT16, cml.Precision.FLOAT32])
@pytest.mark.parametrize("name", _HALF)
def test_a_half_operand_exports(name: str, precision: cml.Precision, tmp_path: Path) -> None:
    x = lucid.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    model = _Half(_HALF[name])
    assert_close(_predict(model, x, precision, tmp_path), model(x), atol=2e-2)


@pytest.mark.parametrize("precision", [cml.Precision.FLOAT16, cml.Precision.FLOAT32])
@pytest.mark.parametrize("name", ["amax", "amin"])
def test_an_extremum_of_truths_exports(name: str, precision: cml.Precision, tmp_path: Path) -> None:
    x = lucid.tensor([[[1.0, 2.0], [1.0, 4.0], [5.0, 6.0]]])
    model = _Half(lambda h: getattr(h > 2.0, name)(dim=-1).half())
    got = _predict(model, x, precision, tmp_path)
    assert got.tolist() == model(x).tolist()
