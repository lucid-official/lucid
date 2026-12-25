"""A parameter that takes a complex number says so (LCD-1081).

``lucid._types.Scalar`` is ``int | float | bool``, and ``alpha``, ``beta``,
``value`` and the number operand of the arithmetic ops were typed with it or
with ``float``.  A complex number on a complex tensor ran, and ``mypy --strict``
refused the call.  The client below is checked by mypy: the calls it makes all
run, and the ones an op refuses still do not type-check.
"""

import sys
import textwrap
from pathlib import Path

import pytest

mypy_api = pytest.importorskip("mypy.api")

_ACCEPTED = textwrap.dedent("""
    import lucid

    z = 0.5 + 0.5j
    t = lucid.ones((2, 2), dtype=lucid.complex64)
    v = lucid.ones((2,), dtype=lucid.complex64)
    b = lucid.ones((2, 2, 2), dtype=lucid.complex64)
    i = lucid.tensor([0, 1])
    m = t == t

    lucid.add(t, z, alpha=z)
    lucid.sub(t, z, alpha=z)
    lucid.subtract(t, z, alpha=z)
    lucid.mul(t, z)
    lucid.multiply(t, z)
    lucid.div(t, z)
    lucid.divide(t, z)
    lucid.true_divide(t, z)
    lucid.pow(t, z)
    lucid.eq(t, z)
    lucid.ne(t, z)
    lucid.not_equal(t, z)
    lucid.isclose(t, z)
    lucid.logaddexp(t, z)
    lucid.logical_and(t, z)
    lucid.logical_or(t, z)
    lucid.logical_xor(t, z)
    lucid.result_type(t, z)
    lucid.where(m, t, z)
    lucid.scatter(t, 0, lucid.tensor([[0, 1]]), z)
    lucid.addmm(t, t, t, beta=z, alpha=z)
    lucid.addmv(v, t, v, beta=z, alpha=z)
    lucid.addr(t, v, v, beta=z, alpha=z)
    lucid.addbmm(t, b, b, beta=z, alpha=z)
    lucid.baddbmm(b, b, b, beta=z, alpha=z)
    lucid.addcmul(t, t, t, value=z)
    lucid.addcdiv(t, t, t, value=z)
    lucid.index_add(t, 0, i, t, alpha=z)
    lucid.index_fill(t, 0, i, z)
    lucid.masked_fill(t, m, z)

    t.add(z, alpha=z)
    t.sub(z, alpha=z)
    t.subtract(z, alpha=z)
    t.mul(z)
    t.multiply(z)
    t.div(z)
    t.divide(z)
    t.true_divide(z)
    t.pow(z)
    t.eq(z)
    t.ne(z)
    t.not_equal(z)
    t.isclose(z)
    t.logaddexp(z)
    t.logical_and(z)
    t.logical_or(z)
    t.logical_xor(z)
    t.where(m, z)
    t.scatter(0, lucid.tensor([[0, 1]]), z)
    t.addmm(t, t, beta=z, alpha=z)
    v.addmv(t, v, beta=z, alpha=z)
    t.addr(v, v, beta=z, alpha=z)
    t.addbmm(b, b, beta=z, alpha=z)
    b.baddbmm(b, b, beta=z, alpha=z)
    t.addcmul(t, t, value=z)
    t.addcdiv(t, t, value=z)
    t.index_add(0, i, t, alpha=z)
    t.index_fill(0, i, z)
    t.masked_fill(m, z)
    t.new_full((2,), z)
    t.new_tensor(z)
    lucid.Tensor(z)

    t + z
    z + t
    t - z
    z - t
    t * z
    z * t
    t / z
    z / t
    t**z
    z**t

    w = lucid.ones((2, 2), dtype=lucid.complex64)
    w.add_(z, alpha=z)
    w.sub_(z, alpha=z)
    w.subtract_(z, alpha=z)
    w.mul_(z)
    w.multiply_(z)
    w.div_(z)
    w.divide_(z)
    w.true_divide_(z)
    w.pow_(z)
    w.eq_(z)
    w.ne_(z)
    w.not_equal_(z)
    w.logical_and_(z)
    w.logical_or_(z)
    w.logical_xor_(z)
    w.addmm_(t, t, beta=z, alpha=z)
    w.addcmul_(t, t, value=z)
    w.addcdiv_(t, t, value=z)
    w.index_add_(0, i, t, alpha=z)
    w.index_fill_(0, i, z)
    w.masked_fill_(m, z)
    w.scatter_(0, lucid.tensor([[0, 1]]), z)
    w.fill_(z)
    w[0] = z
    lucid.ones((1,), dtype=lucid.complex128).float_power_(z)
    """)

#: Calls the runtime refuses with a complex number; the checker must too.
_REFUSED = (
    "lucid.lt(t, 1j)",
    "lucid.maximum(t, 1j)",
    "lucid.remainder(t, 1j)",
    "lucid.constant_pad_nd(t, (1, 1), 1j)",
    "t.gt(1j)",
    "t.clamp(1j)",
)

_PRELUDE = "import lucid\nt = lucid.ones((2,), dtype=lucid.complex64)\n"


def test_the_accepted_calls_run() -> None:
    exec(compile(_ACCEPTED, "client", "exec"), {})


@pytest.mark.parametrize("call", _REFUSED)
def test_the_refused_calls_are_refused(call: str) -> None:
    with pytest.raises((TypeError, NotImplementedError)):
        exec(_PRELUDE + call, {})


def _check(tmp: Path, source: str) -> str:
    client = tmp / "client.py"
    client.write_text(source)
    config = tmp / "mypy.ini"
    config.write_text("[mypy]\n")
    stdout, stderr, _ = mypy_api.run(
        [
            str(client),
            "--config-file",
            str(config),
            "--python-executable",
            sys.executable,
            "--cache-dir",
            str(tmp / "cache"),
            "--follow-imports=silent",
            "--no-error-summary",
            "--show-error-codes",
            "--no-color-output",
        ]
    )
    assert not stderr, stderr
    return stdout


def test_mypy_takes_the_accepted_calls_and_not_the_refused(tmp_path: Path) -> None:
    source = _ACCEPTED + "".join(f"{call}\n" for call in _REFUSED)
    first = len(_ACCEPTED.splitlines()) + 1
    stdout = _check(tmp_path, source)
    flagged = {int(line.split(":")[1]) for line in stdout.splitlines() if ": error:" in line}
    assert flagged == set(range(first, first + len(_REFUSED))), stdout
