"""Parity: optimizer steps on ``float16`` parameters with small gradients.

The state keeps the parameter's dtype, as in the reference, so a squared
gradient below about ``3e-8`` is lost and the step comes out large.  The
reference's own ``float16`` run divides by an ``eps`` that is zero there, so
it is run in ``float64`` with its parameter and state rounded to ``float16``
after every step: its algorithm, with the state its dtypes hold.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.parity

_DEVICES = ["cpu"] + (["metal"] if metal_available() else [])
_NAMES = ["Adam", "AdamW", "NAdam", "RAdam", "Adamax", "RMSprop", "Adagrad", "Adadelta"]
_START = np.array([1.0, -0.5, 0.25], dtype=np.float16)
_STEPS = 10


def _lucid_run(name: str, grad: float, device: str) -> np.ndarray:
    p = nn.Parameter(lucid.tensor(_START.copy(), dtype=lucid.float16, device=device))
    opt = getattr(optim, name)([p], lr=0.01)
    for _ in range(_STEPS):
        p.grad = lucid.full((3,), grad, dtype=lucid.float16, device=device)
        opt.step()
    return p.detach().cpu().numpy()


def _reference_run(name: str, grad: float, ref: Any) -> np.ndarray:
    def half(t: Any) -> Any:
        return t.to(ref.float16).to(ref.float64)

    p = ref.nn.Parameter(ref.tensor(_START.astype(np.float64)))
    opt = getattr(ref.optim, name)([p], lr=0.01)
    g = float(np.float16(grad))
    for _ in range(_STEPS):
        p.grad = ref.full((3,), g, dtype=ref.float64)
        opt.step()
        with ref.no_grad():
            p.copy_(half(p))
        state = opt.state[p]
        for key, value in list(state.items()):
            if ref.is_tensor(value) and value.shape == p.shape:
                state[key] = half(value)
    return p.detach().numpy()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("grad", [1e-4, 1e-3, 1e-2])
@pytest.mark.parametrize("name", _NAMES)
def test_small_half_gradients_step_as_the_reference_states_do(
    name: str, grad: float, device: str, ref: Any
) -> None:
    got = _lucid_run(name, grad, device)
    want = _reference_run(name, grad, ref)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=2 * 2.0**-10, atol=1e-6)
