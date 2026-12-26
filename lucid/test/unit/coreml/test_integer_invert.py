"""``~x`` of an integer exports as ``-1 - x``, and of a boolean as ``logical_not``.

``logical_not`` takes a boolean only, so an integer ``~x`` died with a raw
"failed to compile" from Core ML (LCD-1254).
"""

from collections.abc import Callable
from pathlib import Path

import pytest

import lucid
import lucid.coreml as cml
import lucid.nn as nn
from lucid._C import engine as _C_engine

pytestmark = pytest.mark.skipif(
    not hasattr(_C_engine, "coreml"), reason="the engine was built without the Core ML writer"
)

#: Both ends of each width.  int32 and int64 stop at ``+-2**24``, the range a
#: package is exact in on every chip; ``~`` maps it onto itself.
_ENDS = {
    "int8": (-(2**7), 2**7 - 1),
    "int16": (-(2**15), 2**15 - 1),
    "int32": (-(2**24), 2**24 - 1),
    "int64": (-(2**24), 2**24 - 1),
}


class _Of(nn.Module):
    def __init__(self, fn: Callable[[lucid.Tensor], lucid.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.fn(x)


def _assert_eager(model: nn.Module, x: lucid.Tensor, path: Path) -> None:
    units = cml.ComputeUnits.CPU_ONLY
    with cml.export(model.eval(), x, str(path), compute_units=units) as package:
        answer = package.predict(x)
    assert isinstance(answer, lucid.Tensor)
    assert answer.tolist() == model(x).tolist()


@pytest.mark.parametrize("name", list(_ENDS))
@pytest.mark.parametrize("fn", [lambda x: ~x, lucid.bitwise_not], ids=["operator", "bitwise_not"])
def test_an_integer_invert_is_eagers(
    name: str, fn: Callable[[lucid.Tensor], lucid.Tensor], tmp_path: Path
) -> None:
    """An int8 or int16 operand arrives by a cast: a package takes no narrow input."""
    low, high = _ENDS[name]
    values = [low, high, -1, 0, 1, low + 1, high - 1]
    fed = lucid.tensor(values, dtype=lucid.int64 if name == "int64" else lucid.int32)
    dtype = getattr(lucid, name)
    model = _Of(lambda t: fn(t.to(dtype)).to(lucid.int32))
    _assert_eager(model, fed, tmp_path / "m.mlpackage")


@pytest.mark.parametrize("name", ["int8", "int16"])
def test_an_inverted_cast_keeps_its_width(name: str, tmp_path: Path) -> None:
    """Values past the width wrap in the cast, and ``~`` of them adds up wrapped."""
    dtype = getattr(lucid, name)
    low, high = _ENDS[name]
    x = lucid.tensor([low, high, high + 1, low - 1, 1000], dtype=lucid.int32)
    model = _Of(lambda t: (~t.to(dtype) + ~t.to(dtype)).to(lucid.int32))
    _assert_eager(model, x, tmp_path / "m.mlpackage")


def test_a_boolean_invert_is_eagers(tmp_path: Path) -> None:
    x = lucid.tensor([1.0, -1.0, 0.0])
    _assert_eager(_Of(lambda t: (~(t > 0.0)).to(lucid.int32)), x, tmp_path / "m.mlpackage")


@pytest.mark.parametrize(
    ("symbol", "fn"), [("lshift", lambda x: x << 1), ("rshift", lambda x: x >> 1)]
)
def test_a_shift_is_still_refused_by_name(
    symbol: str, fn: Callable[[lucid.Tensor], lucid.Tensor], tmp_path: Path
) -> None:
    path = tmp_path / "m.mlpackage"
    x = lucid.tensor([1, 2], dtype=lucid.int32)
    with pytest.raises(cml.UnsupportedOp, match="shift"):
        cml.export(_Of(fn).eval(), x, str(path))
    assert not path.exists()
