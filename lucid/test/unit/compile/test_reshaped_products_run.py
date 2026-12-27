"""A compiled product of reshaped matrices runs, and gives eager's values (LCD-1319).

MPSGraph failed an assertion, ending the process, on a product of two matrices whose left
operand had lost an axis from a tensor with a unit axis and whose result was transposed and
reshaped, in forward and in gradient graphs.  Each case here runs in its own interpreter,
so an abort is that case's test failure.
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


# ``chain LA TA``: every choice of reshaped and transposed operands and result for one
# product, in forward and as a compiled step.  ``moved`` takes the unit axis away from another
# place than it arrived in.  The others are the reported programs.
_SCRIPT = r"""
import itertools, sys

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.compile._entry.step import make_step

M, N, K = 6, 6, 6


def close(got, want):
    assert got.shape == want.shape, (got.shape, want.shape)
    tol = 1e-2 if want.dtype is lucid.float16 else 1e-4
    scale = max(1.0, want.abs().max().item())
    assert bool(lucid.allclose(got, want, rtol=tol, atol=scale * tol / 10))


class Model(nn.Module):
    def __init__(self, fn, a, b):
        super().__init__()
        self.fn = fn
        self.a = nn.Parameter(a.clone())
        self.b = nn.Parameter(b.clone())

    def forward(self, s):
        return self.fn(self.a * s, self.b * s)


def check(fn, a_shape, b_shape, dtype=lucid.float32):
    a, b = (lucid.randn(*s, device="metal").to(dtype) for s in (a_shape, b_shape))
    s = lucid.ones(1, dtype=dtype, device="metal")
    compiled = lucid.compile(Model(fn, a, b))
    with lucid.no_grad():
        close(compiled(s), fn(a, b))
    assert not compiled.cache_info()["eager_only"]

    eager, traced = Model(fn, a, b), Model(fn, a, b)
    loss = lambda y: (y * y).sum()
    want = loss(eager(s))
    want.backward()
    step = make_step(traced, loss)
    got = step(s)
    assert not step.eager_only
    got.backward()
    close(got.detach(), want.detach())
    close(traced.a.grad, eager.a.grad)
    close(traced.b.grad, eager.b.grad)


def chain(reshaped_a, turned_a):
    def operand(rows, cols, reshaped, turned):
        shape = (cols, rows) if turned else (rows, cols)
        return ((1, *shape) if reshaped else shape), shape

    for reshaped_b, turned_b, turned_y, lifted in itertools.product((0, 1), repeat=4):
        a_shape, a_seen = operand(M, K, reshaped_a, turned_a)
        b_shape, b_seen = operand(K, N, reshaped_b, turned_b)

        def fn(x, z):
            x = x.reshape(*a_seen) if reshaped_a else x
            z = z.reshape(*b_seen) if reshaped_b else z
            y = (x.mT if turned_a else x) @ (z.mT if turned_b else z)
            y = y.mT if turned_y else y
            return y.reshape(1, *y.shape) if lifted else y

        print("case", reshaped_b, turned_b, turned_y, lifted, flush=True)
        check(fn, a_shape, b_shape)


def reported(n):
    square = (1, n, n)
    for dtype in (lucid.float32, lucid.float16):
        print("case", n, dtype, flush=True)
        check(
            lambda z, q: (z.reshape(n, n) @ q.mT).mT.unsqueeze(0),
            square,
            (n, n),
            dtype,
        )
        check(lambda q, v: lucid.linalg.inner(q, v.reshape(n, n)), square, square, dtype)
        check(lambda q, v: F.linear(q, v.reshape(n, n).mT), square, square, dtype)
        check(
            lambda a, b: ((a.reshape(n, n) @ b) @ b).mT.reshape(1, n, n),
            square,
            (n, n),
            dtype,
        )


def moved():
    n = M
    forms = {
        "middle": lambda x: x.reshape(n, 1, n).squeeze(1),
        "permuted": lambda x: x.permute(1, 0, 2).squeeze(1),
        "end": lambda x: x.reshape(n, n, 1).reshape(n, n),
    }
    products = {
        "matmul": lambda a, w: a @ w,
        "linear": F.linear,
        "inner": lucid.linalg.inner,
        "turned": lambda a, w: a.mT @ w,
    }
    for (form, prep), (name, product) in itertools.product(
        forms.items(), products.items()
    ):
        print("case", form, name, flush=True)
        check(
            lambda x, w: product(prep(x), w).mT.unsqueeze(0),
            (1, n, n),
            (n, n),
        )
    # A feature map flattened at batch one, as in front of a classifier head.
    print("case head", flush=True)
    check(
        lambda x, w: F.linear(x.flatten(1), w).mT.unsqueeze(0),
        (1, 2, 3, 4),
        (5, 24),
    )


if sys.argv[1] == "chain":
    chain(int(sys.argv[2]), int(sys.argv[3]))
elif sys.argv[1] == "moved":
    moved()
else:
    reported(int(sys.argv[2]))
print("done")
"""


def _run(*argv: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _SCRIPT, *argv],
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0 and done.stdout.endswith("done\n"), (
        f"exit {done.returncode} after:\n{done.stdout[-200:]}\n{done.stderr[-3000:]}"
    )


@pytest.mark.parametrize("turned", ["0", "1"], ids=["a-plain", "a-turned"])
@pytest.mark.parametrize("reshaped", ["0", "1"], ids=["a-held", "a-reshaped"])
def test_every_reshaped_and_transposed_product_runs(reshaped: str, turned: str) -> None:
    _run("chain", reshaped, turned)


@pytest.mark.parametrize("n", ["2", "6", "20"])
def test_the_reported_programs_run(n: str) -> None:
    _run("reported", n)


def test_a_unit_axis_moved_before_it_is_dropped_runs() -> None:
    _run("moved")
