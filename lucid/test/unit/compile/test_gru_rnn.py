"""``lucid.compile`` over ``nn.GRU`` and ``nn.RNN``: eager's answer, from eager.

A graph of the steps runs slower than the eager kernel, and more so in a
training step, so the trace of either layer is refused.  A forward that
reaches one runs eagerly, as a whole, with the answers eager's bit for bit.
"""

import warnings

import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid.compile import compiled_step, make_step
from lucid.compile._core.fallback import CompileFallbackWarning

from lucid.test.unit.compile._helpers import COMPILE_DEVICE, metal_tensor

_LAYERS: dict[str, type[nn.Module]] = {"GRU": nn.GRU, "RNN": nn.RNN}


class _Head(nn.Module):
    """A linear stem, the recurrence, and a linear head."""

    def __init__(self, kind: str, num_layers: int = 1, bidirectional: bool = False) -> None:
        super().__init__()
        lucid.manual_seed(0)
        self.stem = nn.Linear(4, 4)
        self.rnn = _LAYERS[kind](4, 8, num_layers=num_layers, bidirectional=bidirectional)
        self.head = nn.Linear(16 if bidirectional else 8, 2)

    def forward(self, x: lucid.Tensor) -> tuple[lucid.Tensor, lucid.Tensor]:
        out, h_n = self.rnn(self.stem(x))
        return self.head(out), h_n


def _loss(out: tuple[lucid.Tensor, lucid.Tensor]) -> lucid.Tensor:
    return (out[0] * out[0]).mean() + out[1].sum()


@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize(("num_layers", "bidirectional"), [(1, False), (2, True)])
@pytest.mark.parametrize("kind", _LAYERS)
def test_compiled_forward_is_eager_bit_for_bit(
    kind: str, num_layers: int, bidirectional: bool
) -> None:
    model = _Head(kind, num_layers, bidirectional).to(COMPILE_DEVICE).eval()
    x = metal_tensor(5, 3, 4)
    eager = model(x)
    compiled = lucid.compile(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CompileFallbackWarning)
        compiled(x)
        got = compiled(x)
    for name, g, e in zip(("output", "h_n"), got, eager, strict=True):
        assert g.tolist() == e.tolist(), name
    assert compiled.cache_info()["eager_only"]


@pytest.mark.parametrize("kind", _LAYERS)
def test_training_step_is_eager_bit_for_bit(kind: str) -> None:
    x = metal_tensor(5, 3, 4)
    runs: list[list[object]] = []
    for compiled in (False, True):
        model = _Head(kind).to(COMPILE_DEVICE)
        opt = optim.SGD(model.parameters(), lr=0.1)
        step = make_step(model, _loss) if compiled else None
        seen: list[object] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", CompileFallbackWarning)
            for _ in range(3):
                opt.zero_grad()
                loss = _loss(model(x)) if step is None else step(x)
                loss.backward()
                opt.step()
                seen.append(loss.item())
        seen += [p.tolist() for p in model.parameters()]
        runs.append(seen)
        assert step is None or step.eager_only
    assert runs[0] == runs[1]


class _OutputOnly(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        self.inner = _Head(kind)

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return self.inner(x)[0]


@pytest.mark.parametrize("kind", _LAYERS)
def test_compiled_step_names_the_layer_and_make_step(kind: str) -> None:
    # No eager call to fall back to, so it raises before touching a gradient.
    model = _OutputOnly(kind).to(COMPILE_DEVICE)
    with pytest.raises(RuntimeError, match=f"nn.{kind} is not compiled.*make_step"):
        compiled_step(model, metal_tensor(5, 3, 4), lambda out: out.sum())
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.usefixtures("inference")
@pytest.mark.parametrize("kind", _LAYERS)
def test_fallback_report_names_the_layer(
    kind: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Every fallback is printed under this; the warning is once per process.
    monkeypatch.setenv("LUCID_COMPILE_VERBOSE", "1")
    model = _Head(kind).to(COMPILE_DEVICE).eval()
    lucid.compile(model)(metal_tensor(5, 3, 4))
    assert f"nn.{kind} is not compiled" in capsys.readouterr().err
