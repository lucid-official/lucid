"""Compiled optimizer steps on half parameters are eager's (LCD-1311).

The compiled update traced in float16 divided zero by zero for the Adam
family, as eager did.  Both now compute in float32 and round once, so they
agree to the bit, on the parameters and on the state.
"""

import pytest

import lucid
import lucid.compile as compile_
import lucid.nn as nn
import lucid.optim as optim
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="needs Metal")

# (optimizer class name, keyword arguments)
_CASES: dict[str, tuple[str, dict[str, object]]] = {
    "sgd": ("SGD", {}),
    "sgd-momentum": ("SGD", {"momentum": 0.9, "weight_decay": 0.1}),
    "asgd": ("ASGD", {"t0": 2.0}),
    "adam": ("Adam", {}),
    "adam-amsgrad": ("Adam", {"amsgrad": True, "weight_decay": 0.1}),
    "adamw": ("AdamW", {}),
    "nadam": ("NAdam", {}),
    "radam": ("RAdam", {}),
    "adamax": ("Adamax", {}),
    "adagrad": ("Adagrad", {}),
    "adadelta": ("Adadelta", {}),
    "rmsprop": ("RMSprop", {}),
    "rmsprop-centered-momentum": ("RMSprop", {"centered": True, "momentum": 0.9}),
    "rprop": ("Rprop", {}),
    "sparse-adam": ("SparseAdam", {}),
}
_GRADS = [[0.0, 1e-7, 1e-4], [1e-4, -1.0, 0.0], [1e3, 0.0, -1e-4]]
_HALF = [lucid.float16, lucid.bfloat16]


class _Weights(nn.Module):
    def __init__(self, dtype: lucid.dtype) -> None:
        super().__init__()
        self.w = nn.Parameter(lucid.tensor([1.0, -0.5, 0.25], dtype=dtype, device="metal"))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return (self.w * x).sum()


def _run(case: str, dtype: lucid.dtype, mode: str) -> tuple[list[float], dict[str, object]]:
    name, kwargs = _CASES[case]
    model = _Weights(dtype)
    opt = getattr(optim, name)(model.parameters(), lr=0.05, **kwargs)
    if mode == "fused":
        step = compile_.fused_step(model, lambda out: out, opt)
    elif mode == "compiled":
        opt = compile_.compile_optimizer(opt)
    for k in range(6):
        x = lucid.tensor(_GRADS[k % len(_GRADS)], dtype=dtype, device="metal")
        if mode == "fused":
            step(x)
        else:
            opt.zero_grad()
            model(x).backward()
            opt.step()
    # fused_step keeps the state in its own compiled optimizer.
    state = {} if mode == "fused" else opt.state[model.w]
    values = {
        key: (v.dtype, v.tolist())
        for key, v in state.items()
        if isinstance(v, lucid.Tensor) and v.shape == model.w.shape
    }
    return model.w.tolist(), values


@pytest.mark.parametrize("mode", ["compiled", "fused"])
@pytest.mark.parametrize("dtype", _HALF, ids=["float16", "bfloat16"])
@pytest.mark.parametrize("case", list(_CASES))
def test_compiled_half_step_is_eager(case: str, dtype: lucid.dtype, mode: str) -> None:
    eager_w, eager_state = _run(case, dtype, "eager")
    w, state = _run(case, dtype, mode)
    # ``repr`` so that a NaN eager also reaches (centered RMSprop in float16,
    # see unit/optim/test_half_precision_step.py) compares equal.
    assert repr(w) == repr(eager_w)
    if mode == "compiled":
        assert repr(state) == repr(eager_state)
