"""``load_state_dict(assign=True)`` puts the loaded tensor in place without a copy (LCD-1326).

It copied every tensor on the CPU, so a load held the model twice.  As in the reference, a
``Parameter`` in the state dict becomes the module's own object and any other tensor's storage
is shared; only a tensor that is not laid out in order is packed.  Training after such a load
gives what it gives after a copying one.
"""

import subprocess
import sys

import pytest

import lucid
import lucid.nn as nn
import lucid.optim as optim
from lucid._tensor.tensor import Tensor


def _model(device: str) -> nn.Sequential:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 6), nn.BatchNorm1d(6), nn.Linear(6, 3)).to(device)


def _row_slice(v: Tensor) -> Tensor:
    if v.ndim == 0:
        return v.clone()
    return lucid.cat([v + 1, v, v + 2], 0)[v.shape[0] : 2 * v.shape[0]]


def _transposed(v: Tensor) -> Tensor:
    return v.mT.clone().mT if v.ndim == 2 else v.clone()


def _parameter(v: Tensor) -> Tensor:
    return nn.Parameter(v.clone()) if v.is_floating_point() else v.clone()


_SOURCES = {
    "own": lambda v: v.clone(),
    "row_slice": _row_slice,
    "transposed": _transposed,
    "parameter": _parameter,
}


def _trained(device: str, state: dict[str, Tensor], assign: bool) -> dict[str, Tensor]:
    model = _model(device)
    model.load_state_dict(state, assign=assign)
    opt = optim.AdamW(model.parameters(), lr=1e-2)
    x = lucid.linspace(-1, 1, 48, device=device).reshape(8, 6)
    for _ in range(3):
        opt.zero_grad()
        (model(x) ** 2).mean().backward()
        opt.step()
    return model.state_dict()


@pytest.mark.parametrize("source", sorted(_SOURCES))
def test_training_after_an_adopting_load_equals_a_copying_one(device: str, source: str) -> None:
    start = {k: v.detach().clone() for k, v in _model(device).state_dict().items()}
    copied = _trained(device, {k: v.clone() for k, v in start.items()}, assign=False)
    adopted = _trained(device, {k: _SOURCES[source](v) for k, v in start.items()}, assign=True)
    for key, want in copied.items():
        assert lucid.equal(adopted[key], want), key


def test_a_plain_tensor_shares_its_storage(device: str) -> None:
    module = nn.BatchNorm1d(3).to(device)
    state = {k: v.detach().clone() for k, v in module.state_dict().items()}
    module.load_state_dict(state, assign=True)
    with lucid.no_grad():
        module.weight.mul_(3)
        module.running_mean.add_(5)
    assert state["weight"].tolist() == [3.0, 3.0, 3.0]
    assert state["running_mean"].tolist() == [5.0, 5.0, 5.0]


@pytest.mark.parametrize("frozen", [False, True])
def test_a_parameter_is_kept_as_the_same_object_with_the_modules_flag(
    device: str, frozen: bool
) -> None:
    module = nn.Linear(3, 2, bias=False, device=device)
    module.weight.requires_grad_(not frozen)
    given = nn.Parameter(lucid.ones(2, 3, device=device), requires_grad=frozen)
    module.load_state_dict({"weight": given}, assign=True)
    assert module.weight is given
    assert module.weight.requires_grad is not frozen


def test_an_unordered_source_is_packed(device: str) -> None:
    module = nn.Linear(4, 3, bias=False, device=device)
    source = lucid.arange(12.0, device=device).reshape(4, 3).mT
    module.load_state_dict({"weight": source}, assign=True)
    assert module.weight.is_contiguous()
    assert lucid.equal(module.weight, source)


# In a process of its own: a suite's footprint moves for reasons of its own.
_FOOTPRINT = """
import os, sys
import lucid, lucid.nn as nn
from lucid.nn.utils import skip_init
from lucid.test.audit._zoo_budget import footprint_gb
mb = lambda: footprint_gb(os.getpid()) * 1024
lucid.set_default_device(sys.argv[1])
start = mb()
kept = lucid.empty(4096, 8192), lucid.zeros(4096, 8192)
model = skip_init(nn.Linear, 8192, 4096, bias=False)
unwritten = mb() - start
state = {"weight": lucid.ones(4096, 8192)}
state["weight"].sum().item()
start = mb()
model.load_state_dict(state, assign=True)
assert model.weight[0, 0].item() == 1.0
print(unwritten, mb() - start)
assert kept[1].abs().sum().item() == 0.0
"""


@pytest.mark.requires_unsanitized_memory
def test_an_unwritten_model_and_an_adopting_load_take_no_memory(device: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", _FOOTPRINT, device], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr
    unwritten, loaded = map(float, done.stdout.split())
    # 128 MB a tensor; three unwritten ones, and one adopted.
    assert unwritten < 64, f"three unwritten tensors took {unwritten:.0f} MB"
    assert loaded < 64, f"an adopting load took {loaded:.0f} MB"
