"""A compiled step follows a parameter that is converted or resized (LCD-1317).

``module.to(dtype=...)`` rewrites the parameter in place of its old value, so
the plan, keyed by the parameter's identity alone, ran the old program into a
target of another dtype.
"""

import pytest

import lucid
import lucid.compile as compile_
import lucid.nn as nn
import lucid.optim as optim
from lucid.test._fixtures.devices import metal_available

pytestmark = pytest.mark.skipif(not metal_available(), reason="needs Metal")

_CASES: dict[str, tuple[str, dict[str, object]]] = {
    "sgd-momentum": ("SGD", {"momentum": 0.9}),
    "adam": ("Adam", {}),
    "nadam": ("NAdam", {}),
    "rmsprop-momentum": ("RMSprop", {"momentum": 0.9}),
    "sparse-adam": ("SparseAdam", {}),
    "asgd": ("ASGD", {}),
}
_DTYPES = [lucid.float32, lucid.float16, lucid.float32, lucid.bfloat16]


def _converted(case: str, mode: str) -> list[object]:
    name, kwargs = _CASES[case]
    model = nn.Linear(3, 2).to(device="metal")
    with lucid.no_grad():
        for p in model.parameters():
            p.copy_(lucid.ones_like(p) * 0.5)
    opt = getattr(optim, name)(model.parameters(), lr=0.05, **kwargs)
    if mode == "fused":
        step = compile_.fused_step(model, lambda out: (out * out).sum(), opt)
    elif mode == "compiled":
        opt = compile_.compile_optimizer(opt)
    seen: list[object] = []
    for dtype in _DTYPES:
        model.to(dtype=dtype)
        for _ in range(2):
            x = lucid.ones(4, 3, device="metal", dtype=dtype)
            if mode == "fused":
                step(x)
            else:
                opt.zero_grad()
                (model(x) ** 2).sum().backward()
                opt.step()
        seen.append((model.weight.dtype, model.weight.tolist(), model.bias.tolist()))
    return seen


@pytest.mark.parametrize("mode", ["compiled", "fused"])
@pytest.mark.parametrize("case", list(_CASES))
def test_step_after_dtype_change_is_eager(case: str, mode: str) -> None:
    assert _converted(case, mode) == _converted(case, "eager")


@pytest.mark.parametrize("name", ["SGD", "Adam", "RMSprop"])
def test_step_after_resize_is_eager(name: str) -> None:
    def run(compiled: bool) -> list[float]:
        p = nn.Parameter(lucid.ones(3, device="metal"))
        opt = getattr(optim, name)([p], lr=0.1)
        step = compile_.compile_optimizer(opt) if compiled else opt
        p.grad = lucid.ones(3, device="metal")
        step.step()
        p.data = lucid.ones(5, device="metal")
        p.grad = lucid.ones(5, device="metal")
        step.step()
        return p.tolist()

    assert run(True) == run(False)
