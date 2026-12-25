"""LCD-1214: ``F.prelu`` takes the weight shapes the reference framework takes, and no other."""

from types import ModuleType

import pytest

import lucid
import lucid.nn.functional as F

_INPUTS = [(), (5,), (2, 3), (2, 3, 4), (2, 3, 4, 4), (2, 0), (2, 1, 4), (0, 3), (3,), (64,)]
_WEIGHTS = [(), (1,), (3,), (4,), (1, 1), (3, 1), (1, 3), (2, 3), (0,), (64,)]


def _outcome(
    fw: ModuleType, x_shape: tuple[int, ...], w_shape: tuple[int, ...], where: str
) -> object:
    x = fw.ones(x_shape, device=where)
    weight = fw.full(w_shape, 0.25, device=where)
    try:
        return tuple(fw.nn.functional.prelu(x, weight).shape)
    except RuntimeError:
        return RuntimeError


@pytest.mark.parity
@pytest.mark.parametrize("x_shape", _INPUTS, ids=str)
def test_weight_shapes_against_the_reference(
    ref: ModuleType, device: str, x_shape: tuple[int, ...]
) -> None:
    for w_shape in _WEIGHTS:
        got = _outcome(lucid, x_shape, w_shape, device)
        want = _outcome(ref, x_shape, w_shape, "cpu")
        assert got == want, f"input {x_shape}, weight {w_shape}: {got} != {want}"


def test_a_single_slope_of_shape_one_adds_no_axis(device: str) -> None:
    x = lucid.tensor(-2.0, device=device)
    weight = lucid.tensor([0.25], device=device, requires_grad=True)
    out = F.prelu(x, weight)
    assert out.shape == ()
    assert out.item() == -0.5
    out.backward()
    assert weight.grad is not None
    assert weight.grad.tolist() == [-2.0]


@pytest.mark.parametrize(
    ("x_shape", "w_shape", "message"),
    [((), (3,), "single slope"), ((2, 4, 5), (3,), "channels"), ((2, 3), (1, 1), "0-d or 1-D")],
)
def test_refusals_name_the_cause(
    x_shape: tuple[int, ...], w_shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(RuntimeError, match=message):
        F.prelu(lucid.ones(x_shape), lucid.ones(w_shape))


def test_channel_slopes_follow_dim_one(device: str) -> None:
    x = -lucid.ones((2, 3, 4, 4), device=device)
    out = F.prelu(x, lucid.tensor([0.1, 0.2, 0.3], device=device))
    assert lucid.allclose(out[0, :, 0, 0], lucid.tensor([-0.1, -0.2, -0.3], device=device))
