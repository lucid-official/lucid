"""An integer ``max_pool1d`` answers its indices form and refuses the plain one (LCD-1066).

The reference has no 1-D max-pool kernel for an integer, so ``max_pool1d(x)`` is refused; its
indices form pools through the 2-D kernel and answers every integer width.  The engine's 1-D
kernel has no integer instantiation either, and its schema refuses every call -- so Lucid refused
the indices form the reference answers.  ``_max_pool`` now reads the window itself for that one
case (the path a dilated pool already takes) and leaves the engine to the plain form.

The same body serves ``max_pool1d_with_indices`` and ``nn.MaxPool1d``; the 2-D and 3-D pools were
never refused, and the adaptive pools are refused by the reference too.
"""

from types import ModuleType
from typing import Any

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._ops._bool_refusal import engine_declines_integer

_WIDTHS = ["int8", "int16", "int32", "int64"]

#: Windows that are plain, overlapping, padded, ceil-moded and dilated -- the ways the pooled
#: positions and the window's reach differ.
_GEOMETRIES: list[dict[str, Any]] = [
    {"kernel_size": 2},
    {"kernel_size": 3, "stride": 1},
    {"kernel_size": 3, "stride": 2, "padding": 1},
    {"kernel_size": 3, "stride": 2, "padding": 1, "ceil_mode": True},
    {"kernel_size": 2, "dilation": 2},
]

_VALUES = [[[3, -7, 5, 5, 0, 9, -2, 9, 1]]]


def _geometry_id(kwargs: dict[str, Any]) -> str:
    return ",".join(f"{k}={v}" for k, v in kwargs.items())


@pytest.mark.parametrize("width", _WIDTHS)
def test_the_indices_form_answers_an_integer_in_its_own_dtype(device: str, width: str) -> None:
    x = lucid.tensor(_VALUES, dtype=getattr(lucid, width), device=device)
    out, idx = F.max_pool1d(x, 2, return_indices=True)
    # Windows [3, -7] [5, 5] [0, 9] [-2, 9]; a tie goes to the first element.
    assert out.dtype == x.dtype
    assert idx.dtype == lucid.int64
    assert out.tolist() == [[[3, 5, 9, 9]]]
    assert idx.tolist() == [[[0, 2, 5, 7]]]


@pytest.mark.parametrize("width", _WIDTHS)
def test_the_plain_form_still_refuses_an_integer(device: str, width: str) -> None:
    x = lucid.tensor(_VALUES, dtype=getattr(lucid, width), device=device)
    with pytest.raises(NotImplementedError, match="max_pool1d"):
        F.max_pool1d(x, 2)


def test_a_bool_is_refused_in_either_form(device: str) -> None:
    x = lucid.tensor([[[True, False, True, True]]], device=device)
    with pytest.raises(NotImplementedError, match="max_pool1d"):
        F.max_pool1d(x, 2)
    with pytest.raises(NotImplementedError, match="max_pool1d"):
        F.max_pool1d(x, 2, return_indices=True)


def test_every_spelling_of_the_indices_form_answers(device: str) -> None:
    x = lucid.tensor(_VALUES, dtype=lucid.int32, device=device)
    want = F.max_pool1d(x, 2, return_indices=True)
    for out, idx in (
        F.max_pool1d_with_indices(x, 2),
        nn.MaxPool1d(2, return_indices=True)(x),
    ):
        assert out.tolist() == want[0].tolist()
        assert idx.tolist() == want[1].tolist()


def test_an_unbatched_integer_input_answers(device: str) -> None:
    x = lucid.tensor(_VALUES[0], dtype=lucid.int32, device=device)
    out, idx = F.max_pool1d(x, 2, return_indices=True)
    assert tuple(out.shape) == (1, 4)
    assert idx.tolist() == [[0, 2, 5, 7]]


def test_a_float_still_takes_the_engine_kernel(device: str) -> None:
    # The route is for the dtype the engine refuses: a float's gradient and values come from the
    # kernel, and its indices form must keep returning both.
    x = lucid.tensor([[[3.0, -7.0, 5.0, 5.0, 0.0, 9.0]]], device=device, requires_grad=True)
    out, idx = F.max_pool1d(x, 2, return_indices=True)
    out.sum().backward()
    assert out.tolist() == [[[3.0, 5.0, 9.0]]]
    assert idx.tolist() == [[[0, 2, 5]]]
    assert x.grad is not None
    assert x.grad.tolist() == [[[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]]]


def test_the_sibling_pools_were_never_refused(device: str) -> None:
    # 2-D and 3-D answer an integer in both forms; the adaptive pools are refused in both, as the
    # reference refuses them.
    x2 = lucid.arange(32, device=device).reshape(1, 2, 4, 4).to(lucid.int32)
    assert F.max_pool2d(x2, 2).dtype == lucid.int32
    assert F.max_pool2d(x2, 2, return_indices=True)[0].dtype == lucid.int32
    x3 = lucid.arange(64, device=device).reshape(1, 1, 4, 4, 4).to(lucid.int32)
    assert F.max_pool3d(x3, 2, return_indices=True)[0].dtype == lucid.int32
    x1 = lucid.tensor(_VALUES, dtype=lucid.int32, device=device)
    with pytest.raises(NotImplementedError, match="adaptive_max_pool1d"):
        F.adaptive_max_pool1d(x1, 2, return_indices=True)


def test_the_schema_question_the_route_asks_reads_the_engine_row(device: str) -> None:
    # Only a signed integer the engine's schema turns away is rerouted: a float and a bool are not
    # (the bool stays refused), and the 2-D pool's schema refuses neither.
    ask = engine_declines_integer
    ints = lucid.tensor(_VALUES, dtype=lucid.int32, device=device)
    assert ask("max_pool1d", ints)
    assert not ask("max_pool2d", ints)
    assert not ask("max_pool1d", ints.to(lucid.float32))
    assert not ask("max_pool1d", ints.to(lucid.bool_))
    assert not ask("max_pool1d", 3)


# ── against the reference ───────────────────────────────────────────────────────────────────────


@pytest.mark.parity
@pytest.mark.parametrize("kwargs", _GEOMETRIES, ids=_geometry_id)
@pytest.mark.parametrize("width", _WIDTHS)
def test_values_and_indices_match_the_reference(
    ref: ModuleType, device: str, width: str, kwargs: dict[str, Any]
) -> None:
    values = lucid.randint(-50, 50, (2, 3, 11)).to(getattr(lucid, width))
    got_out, got_idx = F.max_pool1d(values.to(device), return_indices=True, **kwargs)
    want_out, want_idx = ref.nn.functional.max_pool1d(
        ref.tensor(values.tolist(), dtype=getattr(ref, width)), return_indices=True, **kwargs
    )
    assert got_out.dtype == getattr(lucid, width)
    assert got_out.tolist() == want_out.tolist()
    assert got_idx.tolist() == want_idx.tolist()


@pytest.mark.parity
@pytest.mark.parametrize("width", _WIDTHS)
def test_the_reference_answers_the_indices_form_and_refuses_the_plain_one(
    ref: ModuleType, width: str
) -> None:
    x = ref.tensor(_VALUES, dtype=getattr(ref, width))
    out, _ = ref.nn.functional.max_pool1d(x, 2, return_indices=True)
    assert out.dtype == getattr(ref, width)
    with pytest.raises(NotImplementedError):
        ref.nn.functional.max_pool1d(x, 2)
