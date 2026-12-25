"""What ``linalg`` and ``isin`` answer and refuse, without the reference (LCD-1180, LCD-1071).

The reference comparison is ``parity/linalg/test_linalg_refusal_grid.py``; this holds the same
contract on both devices where the reference is not installed.
"""

import pytest

import lucid


def _matrix(device: str) -> lucid.Tensor:
    return lucid.tensor([[3.0, 1.0], [1.0, 2.0]], device=device)


@pytest.mark.parametrize("dtype", [lucid.bool_, lucid.int8, lucid.int32], ids=str)
@pytest.mark.parametrize("shape", [(0, 0), (2, 0, 0), (0, 3, 3)])
def test_an_empty_integral_eigh_is_answered(
    device: str, dtype: lucid.dtype, shape: tuple[int, ...]
) -> None:
    a = lucid.zeros(*shape, dtype=dtype, device=device)
    w, v = lucid.linalg.eigh(a)
    assert (tuple(w.shape), w.dtype) == (shape[:-1], dtype)
    assert (tuple(v.shape), v.dtype) == (shape, dtype)
    values = lucid.linalg.eigvalsh(a)
    assert (tuple(values.shape), values.dtype) == (shape[:-1], dtype)


@pytest.mark.parametrize("pivots", [[0, 2], [3, 2], [-3, -3]])
def test_an_out_of_range_pivot_is_refused(device: str, pivots: list[int]) -> None:
    a = _matrix(device)
    piv = lucid.tensor(pivots, dtype=lucid.int32, device=device)
    b = lucid.ones(2, 1, device=device)
    for call in (
        lambda: lucid.linalg.lu_solve(a, piv, b),
        lambda: lucid.linalg.lu_unpack(a, piv),
        lambda: lucid.linalg.ldl_solve(a, piv, b),
    ):
        with pytest.raises(RuntimeError, match="pivot"):
            call()


@pytest.mark.parametrize("op", ["matrix_rank", "cond"])
def test_a_vector_is_a_runtime_and_a_value_error(device: str, op: str) -> None:
    with pytest.raises(RuntimeError, match="at least 2 dimensions") as caught:
        getattr(lucid.linalg, op)(lucid.ones(3, device=device))
    assert isinstance(caught.value, ValueError)


@pytest.mark.parametrize(
    "op", ["cholesky", "cholesky_ex", "eigh", "eigvalsh", "svd", "svdvals", "qr"]
)
def test_a_shape_error_names_the_public_op(device: str, op: str) -> None:
    public = {"cholesky_ex": "cholesky", "eigvalsh": "eigh", "svdvals": "svd"}.get(op, op)
    with pytest.raises(RuntimeError, match=f"linalg.{public}: The input tensor A"):
        getattr(lucid.linalg, op)(lucid.ones(3, device=device))


@pytest.mark.parametrize(
    "dtypes",
    [(lucid.float32, lucid.bfloat16), (lucid.bfloat16, lucid.float32)],
    ids=["f32-bf16", "bf16-f32"],
)
def test_autocast_casts_both_operands_of_solve(dtypes: tuple[lucid.dtype, lucid.dtype]) -> None:
    a, b = _matrix("cpu").to(dtypes[0]), lucid.ones(2, 1).to(dtypes[1])
    with lucid.amp.autocast(device_type="cpu", dtype=lucid.bfloat16):
        assert lucid.linalg.solve(a, b).dtype == lucid.float32
        assert lucid.linalg.tensorsolve(a, b.squeeze(-1)).dtype == lucid.float32
        with pytest.raises(RuntimeError, match="same dtype"):
            lucid.linalg.solve_ex(a, b)


@pytest.mark.parametrize("options", [{"adjoint": True}, {"left": False}], ids=str)
def test_lu_solve_keeps_its_dtype_under_autocast(options: dict[str, bool]) -> None:
    a = _matrix("cpu")
    piv = lucid.tensor([1, 2], dtype=lucid.int32)
    b = lucid.ones(1, 2) if "left" in options else lucid.ones(2, 1)
    with lucid.amp.autocast(device_type="cpu", dtype=lucid.bfloat16):
        assert lucid.linalg.lu_solve(a, piv, b, **options).dtype == lucid.float32


@pytest.mark.parametrize("dtype", [lucid.complex64], ids=str)
def test_isin_refuses_a_complex_operand(device: str, dtype: lucid.dtype) -> None:
    complex_ = lucid.ones(2, dtype=dtype, device=device)
    real = lucid.ones(2, device=device)
    for elements, test in ((complex_, complex_), (complex_, real), (real, complex_), (real, 1j)):
        with pytest.raises(RuntimeError, match="isin does not accept"):
            lucid.isin(elements, test)
