"""The pixel centres of a volumetric ``affine_grid`` are the reference's (LCD-1175)."""

from types import ModuleType

import pytest

import lucid
import lucid.nn.functional as F

_IDENTITY = [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]


@pytest.mark.parity
@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("steps", [2, 5, 7, 224])
def test_volumetric_grid_centres_match_the_reference(
    ref: ModuleType, device: str, steps: int, align_corners: bool
) -> None:
    size = [1, 1, 2, 3, steps]
    want = ref.nn.functional.affine_grid(
        ref.tensor(_IDENTITY), size, align_corners=align_corners
    ).tolist()
    theta = lucid.tensor(_IDENTITY, device=device)
    assert F.affine_grid(theta, size, align_corners=align_corners).tolist() == want
