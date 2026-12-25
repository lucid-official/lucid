"""Calls the reference refuses are refused, with its exception class (LCD-1200).

``lucid/test/unit/test_stub_defaults.py`` holds the required arguments of
every public op; the values and types an op turns away are held here.
"""

from collections.abc import Callable
from types import ModuleType

import pytest

import lucid
from lucid.amp import autocast


def _refused(call: Callable[[ModuleType], object], ref: ModuleType) -> None:
    with pytest.raises((TypeError, ValueError, RuntimeError)) as theirs:
        call(ref)
    with pytest.raises(theirs.type if theirs.type.__module__ == "builtins" else Exception):
        call(lucid)


_CASES: dict[str, Callable[[ModuleType], object]] = {
    "transpose": lambda m: m.ones((2, 3)).transpose(),
    "scatter_reduce": lambda m: m.ones((2, 2)).scatter_reduce(
        0, m.zeros((1, 2), dtype=m.int64), m.ones((1, 2))
    ),
    "scatter_reduce_": lambda m: m.ones((2, 2)).scatter_reduce_(
        0, m.zeros((1, 2), dtype=m.int64), m.ones((1, 2))
    ),
    "histogramdd": lambda m: m.histogramdd(m.ones((3, 2))),
    "tril_indices": lambda m: m.tril_indices(3),
    "triu_indices": lambda m: m.triu_indices(3),
    **{
        f"{name}-{label}": lambda m, name=name, dx=dx: getattr(m, name)(m.ones(3), dx=dx)
        for name in ("trapezoid", "cumulative_trapezoid")
        for label, dx in (("complex", 1j), ("real-complex", complex(1, 0)), ("bool", True))
    },
    "trapezoid-complex-tensor": lambda m: m.trapezoid(m.ones(3), dx=m.tensor(1j)),
    "pairwise_distance": lambda m: m.nn.functional.pairwise_distance(
        m.ones((2, 3)), m.ones((2, 3)), eps=0.5 + 0.5j
    ),
    "frexp-complex": lambda m: m.frexp(m.ones(2, dtype=m.complex64)),
    "polar-float16": lambda m: m.polar(m.ones(2, dtype=m.float16), m.ones(2, dtype=m.float16)),
    **{
        f"householder_product-{label}": lambda m, rows=rows, tau=tau: (
            m.linalg.householder_product(
                m.ones(rows, dtype=m.float16), m.ones(tau, dtype=m.float16)
            )
        )
        for label, rows, tau in (
            ("square-reflectors", (3, 2), (2,)),
            ("batched", (2, 3, 2), (2, 2)),
            ("fewer", (3, 2), (1,)),
        )
    },
    **{
        f"arange-{label}": lambda m, args=args: m.arange(*args)
        for label, args in (
            ("nan", (float("nan"),)),
            ("inf", (0, float("inf"))),
            ("complex-end", (1j,)),
            ("complex-stop", (0, 1j)),
            ("complex-step", (0, 3, 1j)),
        )
    },
}


@pytest.mark.parametrize("case", _CASES)
def test_refused_like_the_reference(case: str, ref: ModuleType) -> None:
    _refused(_CASES[case], ref)


def test_arange_reads_a_complex_number_with_no_imaginary_part(ref: ModuleType) -> None:
    for args in ((3 + 0j,), (1 + 0j, 3 + 0j, 1 + 0j)):
        got, want = lucid.arange(*args), ref.arange(*args)
        assert got.tolist() == want.tolist()
        assert str(got.dtype).rsplit(".", 1)[-1] == str(want.dtype).rsplit(".", 1)[-1]


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize(
    "value", [[128, 128], (1, 2), range(2), [], [lucid.tensor(1), 2], "12", None], ids=repr
)
def test_assigning_a_sequence_is_refused(device: str, value: object, ref: ModuleType) -> None:
    x = lucid.zeros(4, dtype=lucid.int8, device=device)
    with pytest.raises(TypeError, match="can't assign"):
        x[0:2] = value
    assert x.tolist() == [0, 0, 0, 0]


@pytest.mark.parametrize("key", [0, slice(None), ..., [0, 1], (slice(None), 0)], ids=repr)
def test_every_index_form_refuses_a_list(key: object, ref: ModuleType) -> None:
    for m in (ref, lucid):
        x = m.zeros((2, 2))
        with pytest.raises(TypeError):
            x[key] = [1.0, 2.0]


def test_assigning_a_tensor_or_a_number_still_writes() -> None:
    x = lucid.zeros(4)
    x[0:2] = lucid.tensor([1.0, 2.0])
    x[2] = 3
    x[3] = True
    assert x.tolist() == [1.0, 2.0, 3.0, 1.0]


def test_polar_takes_half_under_autocast() -> None:
    """Autocast widens the pair to float32 first, so nothing is refused."""
    x = lucid.ones(2, dtype=lucid.float16)
    with autocast(device_type="cpu", dtype=lucid.bfloat16):
        assert lucid.polar(x, x).dtype == lucid.complex64


def test_a_real_dx_still_integrates() -> None:
    y = lucid.ones(3)
    assert lucid.trapezoid(y, dx=2.0).item() == 4.0
    assert lucid.trapezoid(y, dx=lucid.tensor(2.0)).item() == 4.0
