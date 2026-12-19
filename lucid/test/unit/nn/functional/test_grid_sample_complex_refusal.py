"""The samplers are real-valued and refuse a complex operand (LCD-1066).

``grid_sample`` cast a complex image to float32 and sampled that: the imaginary part was dropped
and a real tensor came back, where the reference raises (``NotImplementedError`` for the image,
a dtype ``RuntimeError`` for the grid).  ``affine_grid`` did the same to a 5-D ``theta`` (and
refused a 4-D one with the wrong class).  The cast was a helper of three call sites; the entries
now refuse the dtype once, through the refusal table, and the helper is gone.
"""

from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn.functional as F

_MODES = [("bilinear", 4), ("nearest", 4), ("bicubic", 4), ("bilinear", 5), ("nearest", 5)]


def _operands(rank: int, device: str) -> tuple[lucid.Tensor, lucid.Tensor]:
    """A real image and grid of ``rank`` dimensions."""
    if rank == 4:
        return (
            lucid.randn(1, 2, 3, 3, device=device),
            lucid.zeros(1, 2, 2, 2, device=device),
        )
    return (
        lucid.randn(1, 1, 2, 3, 3, device=device),
        lucid.zeros(1, 2, 2, 2, 3, device=device),
    )


def _complex(t: lucid.Tensor) -> lucid.Tensor:
    return lucid.complex(t, lucid.ones_like(t))


@pytest.mark.parametrize(("mode", "rank"), _MODES)
def test_a_complex_image_is_refused_not_read_as_its_real_part(
    device: str, mode: str, rank: int
) -> None:
    x, grid = _operands(rank, device)
    with pytest.raises(NotImplementedError, match="grid_sample does not accept complex64"):
        F.grid_sample(_complex(x), grid, mode=mode, align_corners=False)


@pytest.mark.parametrize(("mode", "rank"), _MODES)
def test_a_complex_grid_is_a_dtype_guard(device: str, mode: str, rank: int) -> None:
    x, grid = _operands(rank, device)
    with pytest.raises(
        RuntimeError, match="grid_sample does not accept a complex64 grid"
    ) as caught:
        F.grid_sample(x, _complex(grid), mode=mode, align_corners=False)
    assert not isinstance(caught.value, NotImplementedError)


@pytest.mark.parametrize("padding_mode", ["zeros", "border", "reflection"])
def test_every_padding_mode_refuses_before_it_samples(device: str, padding_mode: str) -> None:
    # Reflection runs ``reflect_grid`` ahead of the kernel; the refusal comes first on every path.
    x, grid = _operands(4, device)
    with pytest.raises(NotImplementedError):
        F.grid_sample(_complex(x), grid, padding_mode=padding_mode)
    with pytest.raises(RuntimeError):
        F.grid_sample(x, _complex(grid), padding_mode=padding_mode)


@pytest.mark.parametrize("size", [(1, 1, 3, 3), (1, 1, 2, 3, 3)], ids=["2d", "3d"])
def test_a_complex_theta_is_a_value_error(device: str, size: tuple[int, ...]) -> None:
    shape = (1, 2, 3) if len(size) == 4 else (1, 3, 4)
    theta = _complex(lucid.zeros(*shape, device=device))
    with pytest.raises(ValueError, match="affine_grid does not accept complex64"):
        F.affine_grid(theta, size, align_corners=False)


def test_a_real_operand_still_samples(device: str) -> None:
    x, grid = _operands(4, device)
    assert F.grid_sample(x, grid, align_corners=False).dtype == lucid.float32
    theta = lucid.zeros(1, 2, 3, device=device)
    assert F.affine_grid(theta, (1, 1, 3, 3), align_corners=False).dtype == lucid.float32


# ── against the reference ───────────────────────────────────────────────────────────────────────


def _reference_error(call: Any) -> BaseException:
    with pytest.raises(Exception) as caught:
        call()
    return caught.value


@pytest.mark.parity
@pytest.mark.parametrize(("mode", "rank"), _MODES)
def test_the_reference_refuses_the_same_operands_in_the_same_classes(
    ref: ModuleType, mode: str, rank: int
) -> None:
    shape = (1, 2, 3, 3) if rank == 4 else (1, 1, 2, 3, 3)
    grid_shape = (1, 2, 2, 2) if rank == 4 else (1, 2, 2, 2, 3)
    x = ref.randn(*shape, dtype=ref.complex64)
    real = ref.randn(*shape)
    grid = ref.zeros(*grid_shape)
    sample = ref.nn.functional.grid_sample
    assert isinstance(
        _reference_error(lambda: sample(x, grid, mode=mode, align_corners=False)),
        NotImplementedError,
    )
    guard = _reference_error(
        lambda: sample(real, grid.to(ref.complex64), mode=mode, align_corners=False)
    )
    assert isinstance(guard, RuntimeError) and not isinstance(guard, NotImplementedError)


@pytest.mark.parity
@pytest.mark.parametrize("size", [(1, 1, 3, 3), (1, 1, 2, 3, 3)], ids=["2d", "3d"])
def test_the_reference_refuses_a_complex_theta_with_a_value_error(
    ref: ModuleType, size: tuple[int, ...]
) -> None:
    shape = (1, 2, 3) if len(size) == 4 else (1, 3, 4)
    theta = ref.zeros(*shape, dtype=ref.complex64)
    error = _reference_error(
        lambda: ref.nn.functional.affine_grid(theta, list(size), align_corners=False)
    )
    assert isinstance(error, ValueError)
