"""Which ops between ``softmax`` and ``@ v`` keep the attention-weights mark (LCD-1295).

On an affected GPU MPSGraph's fused attention gives wrong values, and the matmul emitter
breaks the pattern (label ``matmul_attn``) for a matmul reading marked weights.  MPSGraph
folds the ops below away and fuses through them, so each has to keep the mark.  These read
the emitted graph: an unaffected GPU computes the right value either way.
"""

from collections.abc import Callable, Iterator

import pytest

import lucid
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.test.unit.compile._rank_twins import Side, emitted

Fn = Callable[[lucid.Tensor, lucid.Tensor], lucid.Tensor]


@pytest.fixture(autouse=True)
def _affected_gpu() -> Iterator[None]:
    state = _C_engine.compile.attention_workaround_state()
    _C_engine.compile.set_attention_workaround_state(1)
    yield
    _C_engine.compile.set_attention_workaround_state(state)


def _labels(chain: Fn, device: str) -> list[str]:
    def fn(q: lucid.Tensor, k: lucid.Tensor, v: lucid.Tensor) -> lucid.Tensor:
        return chain(F.softmax(q @ k.mT, dim=-1), v)

    args = tuple(lucid.ones(2, 3, 4, 4, device=device) for _ in range(3))
    nodes = emitted(Side(fn, args))
    return [label for cls, label, _, _ in nodes if cls == "MPSGraphMatrixMultiplicationOp"]


_FUSED: dict[str, Fn] = {
    "plain": lambda w, v: w @ v,
    "detach": lambda w, v: w.detach() @ v,
    "copy": lambda w, v: w.clone() @ v,
    "same-dtype": lambda w, v: w.to(lucid.float32) @ v,
    "unsqueeze-squeeze": lambda w, v: w.unsqueeze(0).squeeze(0) @ v,
    "transposed-twice": lambda w, v: w.mT.mT @ v,
    "heads-permuted-twice": lambda w, v: w.permute(1, 0, 2, 3).permute(1, 0, 2, 3) @ v,
    "transposed-around-views": lambda w, v: w.mT.detach().clone().mT @ v,
    "views-then-swapped-back": lambda w, v: w.view(6, 4, 4).view(2, 3, 4, 4).mT.mT @ v,
}

# MPSGraph does not fuse these, so marking them would only cost speed.  A transposed weights operand
# must stay unmarked: transposing it again would hand MPSGraph the fused form.
_UNFUSED: dict[str, Fn] = {
    "transposed-once": lambda w, v: w.mT @ v,
    "heads-permuted-once": lambda w, v: w.permute(1, 0, 2, 3) @ v.permute(1, 0, 2, 3),
    "by-transposed-weights": lambda w, v: v.mT @ w.mT,
    "times-one": lambda w, v: (w * 1.0) @ v,
    "plus-zero": lambda w, v: (w + 0) @ v,
    "flipped-twice": lambda w, v: w.flip(-1).flip(-1) @ v,
}


@pytest.mark.parametrize("name", _FUSED)
def test_weights_mpsgraph_fuses_through_stay_marked(name: str, device_gpu_only: str) -> None:
    assert "matmul_attn" in _labels(_FUSED[name], device_gpu_only)


@pytest.mark.parametrize("name", _UNFUSED)
def test_weights_mpsgraph_does_not_fuse_through_are_unmarked(
    name: str, device_gpu_only: str
) -> None:
    assert "matmul_attn" not in _labels(_UNFUSED[name], device_gpu_only)
