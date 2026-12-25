"""LCD-1215: ``lucid.repeat_interleave(repeats)``, the one-tensor form of the reference."""

from types import ModuleType

import pytest

import lucid


def _outcome(fw: ModuleType, counts: object, dtype: str, where: str, **kwargs: object) -> object:
    tensor = fw.tensor(counts, dtype=getattr(fw, dtype), device=where)
    try:
        out = fw.repeat_interleave(tensor, **kwargs)
    except NotImplementedError:
        return NotImplementedError
    except RuntimeError:
        return RuntimeError
    return out.tolist(), str(out.dtype).split(".")[-1], tuple(out.shape)


@pytest.mark.parity
@pytest.mark.parametrize(
    ("counts", "dtype", "kwargs"),
    [
        ([1, 2, 3], "int64", {}),
        ([1, 2], "int32", {}),
        ([3] * 70 + [0, 5], "int64", {}),
        ([], "int64", {}),
        ([0, 0], "int64", {}),
        ([1, 2, 3], "int64", {"output_size": 6}),
        ([1, 2, 3], "int64", {"output_size": 5}),
        ([1, 2, 3], "int64", {"output_size": -1}),
        ([1, -2, 3], "int64", {}),
        ([1.0, 2.0], "float32", {}),
        ([True], "bool", {}),
        ([1, 2], "int16", {}),
        ([1, 2], "int8", {}),
        ([[1, 2]], "int64", {}),
        (3, "int64", {}),
    ],
)
def test_counts_form(
    ref: ModuleType, device: str, counts: object, dtype: str, kwargs: dict[str, object]
) -> None:
    got = _outcome(lucid, counts, dtype, device, **kwargs)
    want = _outcome(ref, counts, dtype, "cpu", **kwargs)
    assert got == want


def test_counts_by_keyword(device: str) -> None:
    out = lucid.repeat_interleave(repeats=lucid.tensor([1, 2, 3], device=device))
    assert out.tolist() == [0, 1, 1, 2, 2, 2]


def test_two_argument_forms_are_unchanged(device: str) -> None:
    x = lucid.tensor([1, 2], device=device)
    assert lucid.repeat_interleave(x, 2).tolist() == [1, 1, 2, 2]
    assert lucid.repeat_interleave(input=x, repeats=2).tolist() == [1, 1, 2, 2]
    assert x.repeat_interleave(2).tolist() == [1, 1, 2, 2]


@pytest.mark.parametrize(
    "call",
    [
        lambda x: lucid.repeat_interleave(x, dim=0),
        lambda x: lucid.repeat_interleave(x, None),
        lambda x: lucid.repeat_interleave(x, repeats=None),
        lambda x: lucid.repeat_interleave(repeats=x, dim=0),
        lambda x: lucid.repeat_interleave(input=x),
        lambda x: lucid.repeat_interleave(x, input=x, repeats=2),
        lambda x: lucid.repeat_interleave(input=3, repeats=2),
        lambda x: lucid.repeat_interleave(3),
        lambda x: lucid.repeat_interleave(),
        lambda x: x.repeat_interleave(),
    ],
)
def test_calls_the_reference_refuses(call: object) -> None:
    with pytest.raises(TypeError):
        call(lucid.tensor([1, 2]))  # type: ignore[operator]


@pytest.mark.parametrize(
    ("repeats", "expected"),
    [(2, [1, 1, 2, 2]), ([2, 0], [1, 1]), ([2], [1, 1, 2, 2]), ([0, 0], [])],
)
def test_counts_per_element_beside_an_input(
    device: str, repeats: object, expected: list[int]
) -> None:
    x = lucid.tensor([1, 2], device=device)
    counts = lucid.tensor(repeats, device=device)
    assert lucid.repeat_interleave(x, counts).tolist() == expected
    assert x.repeat_interleave(counts, output_size=len(expected)).tolist() == expected


@pytest.mark.parametrize("repeats", [[1.0, 2.0], [[1, 2]], [1, 2, 3], [1, -1]])
def test_bad_counts_beside_an_input(repeats: object) -> None:
    with pytest.raises(RuntimeError):
        lucid.repeat_interleave(lucid.tensor([1, 2]), lucid.tensor(repeats))
