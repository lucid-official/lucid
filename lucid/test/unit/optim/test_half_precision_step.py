"""A half-precision parameter's update is computed in float32 (LCD-1311).

In float16 itself ``eps=1e-8`` and the square of a small gradient are zero,
so an adaptive step on Metal divided zero by zero.  The reference here is the
same optimizer in float64 with the parameter, the gradient and the state
rounded to the half format after every step, which is what the state dtype
(the parameter's own) allows.
"""

import io

import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid.test._fixtures.devices import metal_available

_HALF = {"float16": (lucid.float16, 2.0**-10), "bfloat16": (lucid.bfloat16, 2.0**-7)}
_DEVICES = ["cpu"] + (["metal"] if metal_available() else [])
_START = [1.0, -0.5, 0.0]
_GRADS = [0.0, 1e-7, 1e-4, 1.0, 1e3]
_STEPS = 10

# (optimizer class name, keyword arguments)
_CASES: dict[str, tuple[str, dict[str, object]]] = {
    "sgd": ("SGD", {}),
    "sgd-momentum": ("SGD", {"momentum": 0.9, "weight_decay": 0.1}),
    "sgd-nesterov": ("SGD", {"momentum": 0.9, "nesterov": True}),
    "asgd": ("ASGD", {"t0": 2.0, "weight_decay": 0.1}),
    "adam": ("Adam", {}),
    "adam-amsgrad": ("Adam", {"amsgrad": True, "weight_decay": 0.1}),
    "adamw": ("AdamW", {}),
    "nadam": ("NAdam", {}),
    "radam": ("RAdam", {}),
    "adamax": ("Adamax", {}),
    "adagrad": ("Adagrad", {"initial_accumulator_value": 0.0}),
    "adadelta": ("Adadelta", {}),
    "rmsprop": ("RMSprop", {}),
    "rmsprop-centered-momentum": ("RMSprop", {"centered": True, "momentum": 0.9}),
    "rprop": ("Rprop", {}),
    "sparse-adam": ("SparseAdam", {}),
}


def _rounded(t: lucid.Tensor, dtype: lucid.dtype) -> lucid.Tensor:
    return t.to(dtype=dtype).to(dtype=lucid.float64)


def _make(case: str, dtype: lucid.dtype, device: str) -> tuple[nn.Parameter, optim.Optimizer]:
    name, kwargs = _CASES[case]
    p = nn.Parameter(lucid.tensor(_START, dtype=dtype, device=device))
    return p, getattr(optim, name)([p], lr=0.05, **kwargs)


def _grad(value: float, half: lucid.dtype, dtype: lucid.dtype, device: str) -> lucid.Tensor:
    g = lucid.full((len(_START),), value, dtype=half, device=device)
    return g.to(dtype=dtype)


def _run(case: str, half: lucid.dtype, device: str, value: float) -> nn.Parameter:
    p, opt = _make(case, half, device)
    for _ in range(_STEPS):
        p.grad = _grad(value, half, half, device)
        opt.step()
    return p


def _reference(case: str, half: lucid.dtype, value: float) -> lucid.Tensor:
    p, opt = _make(case, lucid.float64, "cpu")
    for _ in range(_STEPS):
        p.grad = _grad(value, half, lucid.float64, "cpu")
        opt.step()
        with lucid.no_grad():
            p.copy_(_rounded(p.detach(), half))
        entry = opt.state[p]
        for key, buf in list(entry.items()):
            if isinstance(buf, lucid.Tensor) and buf.shape == p.shape:
                entry[key] = _rounded(buf, half)
    return p.detach()


def _assert_close(got: lucid.Tensor, want: lucid.Tensor, eps: float) -> None:
    got = got.to(device="cpu", dtype=lucid.float64)
    want = want.to(device="cpu", dtype=lucid.float64)
    assert bool(lucid.isfinite(got).all()), got.tolist()
    bound = 2 * eps * want.abs() + 1e-6
    assert bool(((got - want).abs() <= bound).all()), (got.tolist(), want.tolist())


@pytest.mark.parametrize("value", _GRADS)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fmt", list(_HALF))
@pytest.mark.parametrize("case", list(_CASES))
def test_half_step_matches_float64(case: str, fmt: str, device: str, value: float) -> None:
    half, eps = _HALF[fmt]
    p = _run(case, half, device, value)
    assert p.dtype == half
    _assert_close(p.detach(), _reference(case, half, value), eps)


@pytest.mark.skipif(not metal_available(), reason="needs Metal")
@pytest.mark.parametrize("fmt", list(_HALF))
@pytest.mark.parametrize("case", list(_CASES))
def test_half_step_agrees_across_devices(case: str, fmt: str) -> None:
    half, eps = _HALF[fmt]
    runs = {}
    for device in ("cpu", "metal"):
        p, opt = _make(case, half, device)
        for k in range(_STEPS):
            values = lucid.tensor([[1e-4, -0.3, 0.02][(k + j) % 3] for j in range(3)])
            p.grad = values.to(device=device, dtype=half)
            opt.step()
        runs[device] = (p, opt.state[p])
    (cpu, cpu_state), (metal, metal_state) = runs["cpu"], runs["metal"]
    _assert_close(metal.detach(), cpu.detach(), eps)
    assert set(metal_state) == set(cpu_state)
    for key, buf in cpu_state.items():
        if isinstance(buf, lucid.Tensor) and buf.shape == cpu.shape:
            assert metal_state[key].dtype == buf.dtype == half, key
            _assert_close(metal_state[key], buf, eps)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fmt", list(_HALF))
@pytest.mark.parametrize("case", list(_CASES))
def test_half_state_dict_round_trip(case: str, fmt: str, device: str) -> None:
    half, _ = _HALF[fmt]
    p, opt = _make(case, half, device)

    def step(param: nn.Parameter, optimizer: optim.Optimizer) -> None:
        param.grad = lucid.full((3,), 0.25, dtype=half, device=device)
        optimizer.step()

    for _ in range(3):
        step(p, opt)
    held = io.BytesIO()
    lucid.save(opt.state_dict(), held)
    held.seek(0)
    q, again = _make(case, half, device)
    with lucid.no_grad():
        q.copy_(p.detach())
    again.load_state_dict(lucid.load(held, weights_only=False))
    step(p, opt)
    step(q, again)
    assert q.tolist() == p.tolist()
    for key, buf in again.state[q].items():
        if isinstance(buf, lucid.Tensor) and buf.shape == q.shape:
            assert buf.dtype == half, key
            assert buf.tolist() == opt.state[p][key].tolist(), key


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fmt", list(_HALF))
def test_half_model_trains_without_nan(fmt: str, device: str) -> None:
    half, _ = _HALF[fmt]
    lucid.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1))
    model.to(device=device, dtype=half)
    # A column of zeros in the input gives some weights a zero gradient.
    x = lucid.rand(16, 4)
    x[:, 0] = 0.0
    x = x.to(device=device, dtype=half)
    target = x.sum(dim=1, keepdim=True)
    opt = optim.Adam(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        loss = ((model(x) - target) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert all(bool(lucid.isfinite(w).all()) for w in model.parameters())
    assert losses[-1] < losses[0], losses


@pytest.mark.xfail(
    strict=True,
    reason="LCD-1311 leftover: a float16 square_avg underflows while grad_avg "
    "does not, so the centered variance is negative (CPU and reference alike)",
)
@pytest.mark.parametrize("device", _DEVICES)
def test_centered_rmsprop_small_alternating_gradients(device: str) -> None:
    p = nn.Parameter(lucid.tensor([0.25], dtype=lucid.float16, device=device))
    opt = optim.RMSprop([p], lr=0.05, centered=True)
    for k in range(6):
        value = [1e-4, 0.0, -1e-4][k % 3]
        p.grad = lucid.tensor([value], dtype=lucid.float16, device=device)
        opt.step()
    assert bool(lucid.isfinite(p.detach()).all())
