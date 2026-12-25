"""The class a refusal raises, as the reference raises it (LCD-1065)."""

import pytest

import lucid
import lucid.nn.functional as F


@pytest.mark.parametrize("name", ["view_as_real", "imag"])
def test_a_real_operand_of_a_complex_view_is_a_dtype_error(device: str, name: str) -> None:
    x = lucid.tensor([1, 2], dtype=lucid.int32, device=device)
    with pytest.raises(RuntimeError) as caught:
        getattr(lucid, name)(x)
    assert isinstance(caught.value, TypeError)


@pytest.mark.parametrize("dtype", ["bool_", "float32", "complex64"])
def test_bincount_has_no_kernel_but_for_integers(dtype: str) -> None:
    x = lucid.zeros(3, dtype=getattr(lucid, dtype))
    with pytest.raises(NotImplementedError):
        lucid.bincount(x)


def test_cosine_embedding_loss_reads_a_complex_target(device: str) -> None:
    x = lucid.tensor([[1.0, 2.0]], device=device)
    y = lucid.tensor([1 + 0j], dtype=lucid.complex64, device=device)
    F.cosine_embedding_loss(x, x, y)
