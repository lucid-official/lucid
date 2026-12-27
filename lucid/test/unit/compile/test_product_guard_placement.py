"""Which compiled products get the node that keeps MPSGraph from aborting (LCD-1319).

The node costs time on every call and stops MPSGraph fusing across it, so only a product
whose left operand lost an axis from a tensor with a unit axis has it.  These read the
emitted graph; ``test_reshaped_products_run.py`` runs the products.
"""

from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.test.unit.compile._helpers import COMPILE_DEVICE
from lucid.test.unit.compile._rank_twins import Side, emitted


def _metal_ok() -> bool:
    try:
        lucid.zeros(1).to(COMPILE_DEVICE)
    except Exception:  # noqa: BLE001 — any failure means no Metal here
        return False
    return True


pytestmark = pytest.mark.skipif(not _metal_ok(), reason="Metal unavailable")


def _identities(fn: Callable[..., lucid.Tensor], *shapes: tuple[int, ...]) -> int:
    args = tuple(lucid.ones(*s, device=COMPILE_DEVICE) for s in shapes)
    return sum(label.startswith("mps_identity") for _, label, _, _ in emitted(Side(fn, args)))


def _mlp() -> nn.Module:
    return nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.Linear(8, 4))


@pytest.mark.parametrize("batch", [1, 4])
def test_a_plain_mlp_gets_none(batch: int) -> None:
    assert _identities(_mlp().to(COMPILE_DEVICE), (batch, 8)) == 0


def test_an_mlp_after_flatten_gets_none() -> None:
    model = nn.Sequential(nn.Flatten(), _mlp()).to(COMPILE_DEVICE)
    assert _identities(model, (4, 2, 2, 2)) == 0


def test_attention_on_matrices_gets_none() -> None:
    def fn(q: lucid.Tensor, k: lucid.Tensor, v: lucid.Tensor) -> lucid.Tensor:
        return F.softmax(q @ k.mT, dim=-1) @ v

    assert _identities(fn, (6, 6), (6, 6), (6, 6)) == 0


def test_a_reshaped_right_operand_gets_none() -> None:
    assert _identities(lambda a, b: a @ b.reshape(6, 6), (6, 6), (1, 6, 6)) == 0


_LOST_A_UNIT: dict[str, tuple[tuple[int, ...], Callable[[lucid.Tensor], lucid.Tensor]]] = {
    "reshape": ((1, 6, 6), lambda a: a.reshape(6, 6)),
    "squeeze": ((1, 6, 6), lambda a: a.squeeze(0)),
    "two-units": ((1, 1, 6, 6), lambda a: a.reshape(6, 6)),
    "then-transposed": ((1, 6, 6), lambda a: a.reshape(6, 6).mT),
    "then-scaled": ((1, 6, 6), lambda a: a.reshape(6, 6) * 1.0),
    "through-a-vector": ((1, 6, 6), lambda a: a.reshape(36).reshape(6, 6)),
    "behind-a-product": ((1, 6, 6), lambda a: a.reshape(6, 6) @ a.reshape(6, 6)),
    "unit-moved-to-the-middle": ((1, 6, 6), lambda a: a.reshape(6, 1, 6).squeeze(1)),
    "unit-permuted-to-the-middle": ((1, 6, 6), lambda a: a.permute(1, 0, 2).squeeze(1)),
    "unit-moved-to-the-end": ((1, 6, 6), lambda a: a.reshape(6, 6, 1).reshape(6, 6)),
}


@pytest.mark.parametrize("name", _LOST_A_UNIT)
def test_a_left_operand_that_lost_a_unit_gets_one(name: str) -> None:
    shape, chain = _LOST_A_UNIT[name]
    assert _identities(lambda a, b: chain(a) @ b, shape, (6, 6)) >= 1
