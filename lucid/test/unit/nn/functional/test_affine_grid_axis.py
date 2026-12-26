"""A volumetric ``affine_grid`` centre is never farther from exact than the reference's.

The reference scales a ``linspace``; Lucid rounds the exact centre once
(LCD-1177), so the two agree to a few ulp and not bit for bit.
"""

from fractions import Fraction
from types import ModuleType

import pytest

import lucid
import lucid.nn.functional as F

_IDENTITY = [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]]


@pytest.mark.parity
@pytest.mark.parametrize("align_corners", [True, False])
@pytest.mark.parametrize("steps", [2, 5, 7, 224])
def test_volumetric_grid_centres_against_the_reference(
    ref: ModuleType, device: str, steps: int, align_corners: bool
) -> None:
    size = [1, 1, 2, 3, steps]
    theirs = ref.nn.functional.affine_grid(
        ref.tensor(_IDENTITY), size, align_corners=align_corners
    )[0, 0, 0, :, 0].tolist()
    theta = lucid.tensor(_IDENTITY, device=device)
    ours = F.affine_grid(theta, size, align_corners=align_corners)[0, 0, 0, :, 0].tolist()
    d = steps - 1 if align_corners else steps
    for i, (got, other) in enumerate(zip(ours, theirs, strict=True)):
        exact = Fraction(2 * i + 1 - steps, d)
        assert abs(Fraction(got) - exact) <= abs(Fraction(other) - exact)
        assert got == pytest.approx(other, rel=0, abs=4 * 2.0**-24)
