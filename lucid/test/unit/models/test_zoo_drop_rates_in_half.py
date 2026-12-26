"""A zoo model trains in half precision with its drop rates on (LCD-1274).

The training-step sweep of test_zoo_dtype_follows_input.py builds each family with its
default rates, which are 0 for stochastic depth.  Its mask was float32, so a float16
model with ``drop_path_rate > 0`` met float32 at the next layer and raised.  Here every
rate a config has is on, at once.
"""

import dataclasses
from typing import Any

import pytest

import lucid
import lucid.models as models
from lucid.models._registry import _REGISTRY
from lucid.models._utils._classification import DropPath, drop_path
from lucid.models.vision.resnest._model import _DropBlock2d
from lucid.models.vision.swin._model import _WindowAttention
from lucid.test.unit.models.test_models_train_step import CASES, _family_of
from lucid.test.unit.models.test_zoo_dtype_follows_input import _step_keeps

_HALVES = pytest.mark.parametrize(
    "dtype", [lucid.float16, lucid.bfloat16], ids=["float16", "bfloat16"]
)


def _drop_rates(factory: str) -> dict[str, float]:
    """Every probability of the factory's config that drops something, at 0.25."""
    config = _REGISTRY[factory].default_config
    return {
        f.name: 0.25
        for f in dataclasses.fields(config)
        if "drop" in f.name and isinstance(getattr(config, f.name), float)
    }


def _parts(case: Any) -> tuple[str, dict[str, Any], Any]:
    _family, factory, overrides, make_inputs = case.values if hasattr(case, "values") else case
    return factory, overrides, make_inputs


_DROPPING = [case for case in CASES if _drop_rates(_parts(case)[0])]


def test_stochastic_depth_is_in_the_sweep() -> None:
    """The families the defect was found in stay in the list the sweep reads."""
    assert {"coatnet", "cvt", "efficientnet", "maxvit", "pvt", "resnest", "swin"} <= {
        _family_of(case) for case in _DROPPING
    }


@_HALVES
@pytest.mark.parametrize("index", range(len(_DROPPING)), ids=[_family_of(c) for c in _DROPPING])
def test_a_training_step_with_every_drop_rate_on_keeps_the_dtype(
    index: int, dtype: lucid.dtype
) -> None:
    factory, overrides, make_inputs = _parts(_DROPPING[index])
    lucid.manual_seed(0)
    model = models.create_model(factory, **{**overrides, **_drop_rates(factory)}).to(dtype)
    args, kwargs = make_inputs()
    _step_keeps(model.train(), args, kwargs, dtype)


@pytest.mark.parametrize("dtype", [lucid.float16, lucid.bfloat16, lucid.float32, lucid.float64])
def test_drop_path_keeps_the_dtype_and_the_scale(dtype: lucid.dtype, device: str) -> None:
    if device == "metal" and dtype == lucid.float64:
        pytest.skip("Metal has no float64")
    x = lucid.ones(64, 3, dtype=dtype, device=device)
    y = DropPath(0.5).train()(x)
    assert y.dtype == dtype
    assert set(y.flatten().tolist()) == {0.0, 2.0}
    assert drop_path(x, 0.0) is x


@_HALVES
def test_drop_block_counts_past_the_float16_range(dtype: lucid.dtype) -> None:
    """The kept units are counted in float32: 98,304 of them are infinity in float16."""
    y = _DropBlock2d(0.1, 3).train()(lucid.ones(2, 3, 128, 128, dtype=dtype))
    assert y.dtype == dtype
    assert abs(y.to(lucid.float32).mean().item() - 1.0) < 1e-2


def test_window_attention_scales_before_the_product() -> None:
    """The largest raw score is 1.04e5, past float16; scaled by 1 / sqrt(32) it fits."""
    lucid.manual_seed(0)
    attention = _WindowAttention(64, 4, 2, 0.0).eval()
    x = lucid.randn(1, 16, 64) * 150
    want = attention(x)
    got = attention.half()(x.half())
    assert bool(got.isfinite().all())
    assert (got.float() - want).abs().max().item() < 0.05 * want.abs().max().item()
