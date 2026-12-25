"""An index with no element is read whatever its dtype (LCD-1100).

``gather`` and ``take_along_dim`` are held by ``test_mixed_dtype_refusal.py``.
"""

import pytest

import lucid


@pytest.mark.parametrize("dtype", ["float32", "bool_"])
@pytest.mark.parametrize("name", ["scatter", "scatter_add"])
def test_scatter_of_an_empty_index_ignores_its_dtype(device: str, name: str, dtype: str) -> None:
    x = lucid.tensor([[1.0, 2.0]], device=device)
    index = lucid.zeros(1, 0, dtype=getattr(lucid, dtype), device=device)
    src = lucid.zeros(1, 0, device=device)
    out = getattr(lucid, name)(x, 1, index, src)
    assert out.to("cpu").tolist() == [[1.0, 2.0]]
