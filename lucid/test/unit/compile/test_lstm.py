"""``lucid.compile`` over ``nn.LSTM``: eager's answer, and the reason why.

The ``lstm`` op is refused (LCD-1195): MPSGraph's LSTM op has an inaccurate
``tanh`` inside, which loses small states.  A forward that reaches it runs
eagerly, as a whole, so the answers are eager's bit for bit.
"""

import warnings

import pytest

import lucid
import lucid.nn as nn
from lucid.compile._core.fallback import CompileFallbackWarning

from lucid.test.unit.compile._helpers import COMPILE_DEVICE, metal_tensor

# Compiled forwards under grad mode run eagerly (LCD-582); these test them.
pytestmark = pytest.mark.usefixtures("inference")

_REASON = "op 'lstm' is not lowered: MPSGraph's LSTM op has an inaccurate tanh"


class _Stack(nn.Module):
    def __init__(self, num_layers: int, bidirectional: bool, proj_size: int = 0) -> None:
        super().__init__()
        lucid.manual_seed(0)
        self.lstm = nn.LSTM(
            input_size=4,
            hidden_size=8,
            num_layers=num_layers,
            bidirectional=bidirectional,
            proj_size=proj_size,
        )
        # Zero biases, so that small inputs give small states.
        for name, param in self.lstm.named_parameters():
            if name.startswith("bias"):
                param.zero_()

    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, ...]:
        out, (h_n, c_n) = self.lstm(x)
        return out, h_n, c_n


@pytest.mark.parametrize("scale", [1e-9, 1e-4, 1e-2, 1.0])
@pytest.mark.parametrize(
    ("num_layers", "bidirectional", "proj_size"),
    [(1, False, 0), (2, False, 0), (1, True, 0), (2, True, 0), (1, False, 3)],
)
def test_compiled_lstm_is_eager_bit_for_bit(
    num_layers: int, bidirectional: bool, proj_size: int, scale: float
) -> None:
    model = _Stack(num_layers, bidirectional, proj_size).to(COMPILE_DEVICE).eval()
    x = metal_tensor(5, 3, 4) * scale
    eager = model(x)
    compiled = lucid.compile(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        compiled(x)
        got = compiled(x)
    for name, g, e in zip(("output", "h_n", "c_n"), got, eager, strict=True):
        assert g.tolist() == e.tolist(), name
    assert compiled.cache_info()["eager_only"]


@pytest.mark.parametrize("scale", [1e-9, 1e-4, 1e-2, 1.0])
@pytest.mark.parametrize(("num_layers", "bidirectional"), [(1, False), (2, True)])
def test_compiled_lstm_output_alone_is_eager_bit_for_bit(
    num_layers: int, bidirectional: bool, scale: float
) -> None:
    # A forward that leaves the states unread was the lowered form.
    model = _Stack(num_layers, bidirectional).to(COMPILE_DEVICE).eval()
    x = metal_tensor(5, 3, 4) * scale
    compiled = lucid.compile(lambda t: model(t)[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        compiled(x)
        got = compiled(x)
    assert got.tolist() == model(x)[0].tolist()


def test_fallback_report_names_the_reason(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every fallback is printed under this; the warning is once per process.
    monkeypatch.setenv("LUCID_COMPILE_VERBOSE", "1")
    model = _Stack(1, False).to(COMPILE_DEVICE).eval()
    lucid.compile(model)(metal_tensor(5, 3, 4))
    assert _REASON in capsys.readouterr().err
