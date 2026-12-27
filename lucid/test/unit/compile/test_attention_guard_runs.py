"""Every guarded product of attention weights is run, and gives eager's values (LCD-1295).

The guard writes a product as ``(bᵀ @ aᵀ)ᵀ``.  Beside a reshape that drops and restores a
leading unit dimension, MPSGraph failed an assertion on that form and ended the process, so
each form runs in its own interpreter and an abort is that form's test failure.  The
emitted-graph tests are in ``test_attention_weights_mark.py``.
"""

import subprocess
import sys

import pytest

import lucid

from lucid.test.unit.compile._helpers import COMPILE_DEVICE


def _metal_ok() -> bool:
    try:
        lucid.zeros(1).to(COMPILE_DEVICE)
    except Exception:  # noqa: BLE001 — any failure means no Metal here
        return False
    return True


pytestmark = pytest.mark.skipif(not _metal_ok(), reason="Metal unavailable")


_SCRIPT = r"""
import itertools, sys

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._C import engine as _C_engine
from lucid.compile._entry.step import make_step

_C_engine.compile.set_attention_workaround_state(1)

# name: (product of the weights ``a`` and ``b``, the shape of ``b`` for (B, M, N, K))
FORMS = {
    "matmul": (lambda a, b: a @ b, lambda B, M, N, K: (B, K, N)),
    "matmul-transposed-right": (lambda a, b: a @ b.mT, lambda B, M, N, K: (B, N, K)),
    "matmul-2d-weights": (
        lambda a, b: a.reshape(-1, a.shape[-1]) @ b,
        lambda B, M, N, K: (K, N),
    ),
    "bmm": (lambda a, b: lucid.bmm(a, b), lambda B, M, N, K: (B, K, N)),
    "einsum": (
        lambda a, b: lucid.einops.einsum("bmk,bkn->bmn", a, b),
        lambda B, M, N, K: (B, K, N),
    ),
    "mv": (
        lambda a, b: lucid.mv(a.reshape(-1, a.shape[-1]), b),
        lambda B, M, N, K: (K,),
    ),
    "linear": (lambda a, b: F.linear(a, b), lambda B, M, N, K: (N, K)),
    "linear-transposed-weight": (
        lambda a, b: F.linear(a, b.mT),
        lambda B, M, N, K: (K, N),
    ),
    "inner": (lambda a, b: lucid.linalg.inner(a, b), lambda B, M, N, K: (N, K)),
    "tensordot": (
        lambda a, b: lucid.tensordot(a, b, dims=([2], [1])),
        lambda B, M, N, K: (N, K),
    ),
    "tensordot-first-axis": (
        lambda a, b: lucid.tensordot(a, b, dims=([2], [0])),
        lambda B, M, N, K: (K, N),
    ),
}


# MPSGraph's own fault in the reverse graph (LCD-1319), met with the guard off too: these
# compiled steps with a computed second operand and M == N end the process.
def step_aborts(name, B, M, N, computed, lifted):
    if not computed or M != N:
        return False
    if name == "linear-transposed-weight":
        return B == 1 or lifted
    return B == 1 and name in ("inner", "tensordot")


def close(got, want):
    assert got.shape == want.shape, (got.shape, want.shape)
    assert bool(lucid.allclose(got, want, rtol=1e-4, atol=1e-5))


def forward(name):
    product, b_shape = FORMS[name]
    cases = itertools.product((1, 2), ((6, 6), (6, 5)), (False, True), (False, True))
    for B, (M, N), computed, lifted in cases:
        K = 6
        shape = b_shape(B, M, N, K)

        def fn(x, z):
            b = (z * 1.0).reshape(*shape) if computed else z
            y = product(F.softmax(x, dim=-1), b)
            return y.unsqueeze(0) if lifted else y

        print("case", B, M, N, computed, lifted, flush=True)
        x = lucid.randn(B, M, K, device="metal")
        z = lucid.randn(*((1, *shape) if computed else shape), device="metal")
        compiled = lucid.compile(fn)
        with lucid.no_grad():
            got = compiled(x, z)
            close(got, fn(x, z))
        assert not compiled.cache_info()["eager_only"]


class Model(nn.Module):
    def __init__(self, product, q, v, shape, computed, lifted):
        super().__init__()
        self.product, self.shape = product, shape
        self.computed, self.lifted = computed, lifted
        self.q = nn.Parameter(q.clone())
        self.v = nn.Parameter(v.clone())

    def forward(self, s):
        b = (self.v * s).reshape(*self.shape) if self.computed else self.v
        y = self.product(F.softmax(self.q * s, dim=-1), b)
        return y.unsqueeze(0) if self.lifted else y


def backward(name, only_aborting=False):
    product, b_shape = FORMS[name]
    cases = itertools.product((1, 2), ((6, 6), (6, 5)), (False, True), (False, True))
    for B, (M, N), computed, lifted in cases:
        if step_aborts(name, B, M, N, computed, lifted) is not only_aborting:
            continue
        K = 6
        shape = b_shape(B, M, N, K)
        print("case", B, M, N, computed, lifted, flush=True)
        q = lucid.randn(B, M, K, device="metal")
        v = lucid.randn(*((1, *shape) if computed else shape), device="metal")
        s = lucid.ones(1, device="metal")
        eager = Model(product, q, v, shape, computed, lifted)
        traced = Model(product, q, v, shape, computed, lifted)

        def loss_of(y):
            return (y * y).sum()

        want = loss_of(eager(s))
        want.backward()
        step = make_step(traced, loss_of)
        got = step(s)
        assert not step.eager_only
        got.backward()
        close(got.detach(), want.detach())
        close(traced.q.grad, eager.q.grad)
        close(traced.v.grad, eager.v.grad)


MODES = {
    "forward": forward,
    "backward": backward,
    "aborting-step": lambda name: backward(name, only_aborting=True),
}
MODES[sys.argv[1]](sys.argv[2])
print("done")
"""


def _run(mode: str, form: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, mode, form],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0 and done.stdout.endswith("done\n"), (
        f"exit {done.returncode} after:\n{done.stdout[-200:]}\n{done.stderr[-3000:]}"
    )


_FORMS = [
    "matmul",
    "matmul-transposed-right",
    "matmul-2d-weights",
    "bmm",
    "einsum",
    "mv",
    "linear",
    "linear-transposed-weight",
    "inner",
    "tensordot",
    "tensordot-first-axis",
]


@pytest.mark.parametrize("form", _FORMS)
def test_a_guarded_forward_runs_and_matches_eager(form: str) -> None:
    _run("forward", form)


@pytest.mark.parametrize("form", _FORMS)
def test_a_guarded_step_runs_and_matches_eager(form: str) -> None:
    _run("backward", form)


@pytest.mark.xfail(strict=True, reason="LCD-1319: MPSGraph ends the process in this step")
def test_the_skipped_step_runs() -> None:
    _run("aborting-step", "inner")
