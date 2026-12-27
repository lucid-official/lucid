"""Gradient accumulation holds one pending sum, not every micro-batch (LCD-1323).

A sum on Metal is recorded lazily and keeps both operands until something
reads it, so sixty ``backward()`` calls without an optimizer step held sixty
gradients, and ``total += loss.detach()`` held sixty forward graphs.

The footprint is read before and after the accumulator is.  A pending sum
keeps evaluated buffers until it runs; a chain nothing has computed holds no
buffer until the read computes it.  Each step
sleeps a little so that scheduled work does not queue up and count as held.
The footprint is what is read: neither ``lucid.metal.memory_allocated()`` nor
MLX's active memory counts the buffers a compiled executable returns.
"""

from time import sleep

import pytest

import lucid
import lucid.compile as compile_
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.test._fixtures.devices import metal_available
from lucid.test.unit.compile._footprint import footprint_mb

pytestmark = [
    pytest.mark.skipif(not metal_available(), reason="needs Metal"),
    pytest.mark.requires_unsanitized_memory,
]

# Each micro-batch adds 8 MB of gradient and 4 MB of activations.
_WIDTH = 1024
_BATCH = 512
_WARMUP = 10
_STEPS = 60
# The fifty steps after the warm-up held 400 MB and more before the fix.
_LIMIT_MB = 150.0


@pytest.fixture(autouse=True)
def _cold_cache() -> None:
    """Buffers an earlier case freed sit in MLX's cache, and would absorb a leak."""
    lucid.metal.empty_cache()


def _model() -> nn.Module:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(_WIDTH, _WIDTH), nn.ReLU(), nn.Linear(_WIDTH, _WIDTH)).to(
        "metal"
    )


# Long enough for one step's scheduled work to finish.
_DRAIN_S = 0.02


def _loss(out: lucid.Tensor, target: lucid.Tensor) -> lucid.Tensor:
    return F.mse_loss(out, target)


@pytest.mark.parametrize("mode", ["eager", "compiled", "inputs"])
def test_accumulation_does_not_grow(mode: str) -> None:
    model = _model()
    x = lucid.randn(_BATCH, _WIDTH, device="metal")
    step = compile_.make_step(model, _loss) if mode == "compiled" else None
    params = list(model.parameters())
    at_warmup = 0.0
    for i in range(_STEPS):
        loss = step(x, x) if step is not None else _loss(model(x), x)
        if mode == "inputs":
            loss.backward(inputs=params)
        else:
            loss.backward()
        loss.item()
        sleep(_DRAIN_S)
        if i == _WARMUP:
            at_warmup = footprint_mb()
    held = footprint_mb()  # evaluated buffers a pending sum still keeps
    grads = [p.grad for p in params if p.grad is not None]
    assert len(grads) == len(params)
    assert all(bool(lucid.isfinite(g.sum()).item()) for g in grads)
    assert max(held, footprint_mb()) - at_warmup < _LIMIT_MB


@pytest.mark.parametrize("grad_mode", [True, False])
def test_a_scalar_total_does_not_grow(grad_mode: bool) -> None:
    model = _model()
    x = lucid.randn(_BATCH, _WIDTH, device="metal")
    total = lucid.zeros((), device="metal")
    at_warmup = 0.0
    for i in range(_STEPS):
        with lucid.set_grad_enabled(grad_mode):
            total += _loss(model(x), x).detach()
        sleep(_DRAIN_S)
        if i == _WARMUP:
            at_warmup = footprint_mb()
    summed = total.item()
    assert footprint_mb() - at_warmup < _LIMIT_MB
    with lucid.no_grad():
        one = _loss(model(x), x).item()
    assert summed == pytest.approx(_STEPS * one, rel=1e-4)


@pytest.mark.parametrize("create_graph", [False, True])
def test_accumulated_gradient_is_the_sum(create_graph: bool) -> None:
    w = lucid.tensor([1.0, 2.0], device="metal", requires_grad=True)
    seen: list[list[float]] = []
    w.register_post_accumulate_grad_hook(lambda t: seen.append(t.grad.tolist()))
    for k in range(1, 5):
        (w * w * k).sum().backward(create_graph=create_graph)
    assert w.grad is not None
    assert w.grad.tolist() == [20.0, 40.0]
    assert seen == [[2.0, 4.0], [6.0, 12.0], [12.0, 24.0], [20.0, 40.0]]
    if create_graph:
        (second,) = lucid.autograd.grad(w.grad.sum(), [w])
        assert second.tolist() == [20.0, 20.0]
