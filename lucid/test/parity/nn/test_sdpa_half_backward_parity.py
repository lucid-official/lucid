"""Half-precision attention gradients against the reference's Metal stream (LCD-1257).

Both are measured against the reference's float32 CPU gradients of the same
rounded inputs; Lucid's error may not exceed 1.5x the reference's.
"""

from typing import Any

import numpy as np
import pytest

import lucid
import lucid.nn.functional as F
from lucid.test._fixtures.devices import metal_available


@pytest.mark.parity
@pytest.mark.skipif(not metal_available(), reason="needs Metal")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("std", [1.0, 4.0, 8.0])
@pytest.mark.parametrize("causal", [False, True])
def test_gradients_are_as_accurate_as_the_reference(
    ref: Any, causal: bool, std: float, dtype: str
) -> None:
    rng = np.random.default_rng(1)
    shape = (1, 4, 128, 64)
    q, k, v = ((rng.standard_normal(shape) * std).astype(np.float32) for _ in range(3))
    g = rng.standard_normal(shape).astype(np.float32)
    ref_dt = getattr(ref, dtype)

    exact = [ref.tensor(a).to(ref_dt).float().requires_grad_(True) for a in (q, k, v)]
    ref.nn.functional.scaled_dot_product_attention(*exact, is_causal=causal).backward(
        ref.tensor(g).to(ref_dt).float()
    )
    theirs = [ref.tensor(a).to(ref_dt).to("mps").requires_grad_(True) for a in (q, k, v)]
    ref.nn.functional.scaled_dot_product_attention(*theirs, is_causal=causal).backward(
        ref.tensor(g).to(ref_dt).to("mps")
    )
    ours = [
        lucid.tensor(a, device="metal").to(getattr(lucid, dtype)).requires_grad_(True)
        for a in (q, k, v)
    ]
    F.scaled_dot_product_attention(*ours, is_causal=causal).backward(
        lucid.tensor(g, device="metal").to(getattr(lucid, dtype))
    )

    for name, mine, other, truth in zip(("dq", "dk", "dv"), ours, theirs, exact):
        want = truth.grad.numpy()
        norm = np.linalg.norm(want)
        err = np.linalg.norm(mine.grad.to(lucid.float32).to("cpu").numpy() - want)
        ref_err = np.linalg.norm(other.grad.float().cpu().numpy() - want)
        assert err / norm <= 1.5 * ref_err / norm, name
