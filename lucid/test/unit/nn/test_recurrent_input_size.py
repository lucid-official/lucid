"""A wrong last axis of a recurrent layer's input is named, with the size it must have (LCD-1337)."""

import pytest

import lucid
import lucid.nn as nn
from lucid.test._fixtures.devices import metal_available

_DEVICES = ["cpu", "metal"] if metal_available() else ["cpu"]
_LAYERS = [nn.RNN, nn.LSTM, nn.GRU]
_CELLS = [nn.RNNCell, nn.LSTMCell, nn.GRUCell]
_MESSAGE = "input.size\\(-1\\) must be equal to input_size. Expected 4, got 7"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("layer", _LAYERS)
@pytest.mark.parametrize("shape", [(5, 2, 7), (5, 7)])
def test_a_layer_names_the_input(
    layer: type[nn.Module], shape: tuple[int, ...], device: str
) -> None:
    module = layer(4, 6).to(device)  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match=_MESSAGE):
        module(lucid.zeros(shape, device=device))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("cell", _CELLS)
@pytest.mark.parametrize("shape", [(2, 7), (7,)])
def test_a_cell_names_the_input(cell: type[nn.Module], shape: tuple[int, ...], device: str) -> None:
    module = cell(4, 6).to(device)  # type: ignore[call-arg]
    with pytest.raises(RuntimeError, match=_MESSAGE):
        module(lucid.zeros(shape, device=device))


@pytest.mark.parametrize("layer", _LAYERS)
def test_a_packed_sequence_is_checked_too(layer: type[nn.Module]) -> None:
    packed = nn.utils.rnn.pack_sequence([lucid.zeros((3, 7)), lucid.zeros((2, 7))])
    with pytest.raises(RuntimeError, match=_MESSAGE):
        layer(4, 6)(packed)  # type: ignore[call-arg]
