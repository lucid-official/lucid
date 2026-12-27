"""Diagnose the first compiled call of an OSF model (temporary branch)."""

from pathlib import Path

import pytest

import lucid
from lucid.peft import PeftType
from lucid.peft.tuners._base import _TUNERS
from lucid.test.unit.peft._tuner_recipes import RECIPES, span
from lucid.test.unit.peft.test_compile_follows_in_place_change import _allowed, _build

R = RECIPES[PeftType.OSF]
F = lucid.float32


def _diagnose(tmp_path: Path, tag: str, grad: bool = True) -> bool:
    with lucid.set_grad_enabled(grad):
        model = _build(R, tmp_path)
    with lucid.no_grad():
        compiled = lucid.compile(model)
        first = R.call(compiled, F, "metal")
        eager = R.call(model, F, "metal")
        off = span(first, eager)
        print(f"\n[{tag}] first off {off:.6g}")
        if off <= _allowed(first):
            return True
        print("  first", first.numpy().tolist())
        print("  eager", eager.numpy().tolist())
        print("  again", [f"{span(R.call(compiled, F, 'metal'), eager):.4g}" for _ in range(3)])
        print("  fresh compile", f"{span(R.call(lucid.compile(model), F, 'metal'), eager):.4g}")
        lucid.manual_seed(1)
        x = lucid.randn(3, 6, device="metal")
        print("  x kept", f"{span(lucid.compile(model)(x), model(x)):.4g}", "echo", f"{span(lucid.compile(lambda t: t * 1.0)(x), x):.4g}")
        net = model.base_model.model
        h = x
        for i, layer in enumerate(net):
            got, want = lucid.compile(layer)(h), layer(h)
            print(f"  layer {i} {type(layer).__name__}", f"{span(got, want):.4g}")
            if hasattr(layer, "osf_svd_params"):
                u, s, v = layer._trained("default")
                ui, si, vi = layer._osf_U_low_init["default"], layer._osf_S_low_init["default"], layer._osf_V_low_init["default"]
                parts = {
                    "base": lambda t: layer.base_layer(t),
                    "now": lambda t: ((t @ v.mT) * s) @ u.mT,
                    "before": lambda t: ((t @ vi.mT) * si) @ ui.mT,
                    "xv": lambda t: t @ v.mT,
                    "xvs": lambda t: (t @ v.mT) * s,
                    "xvi": lambda t: t @ vi.mT,
                    "diff": lambda t: ((t @ v.mT) * s) @ u.mT - ((t @ vi.mT) * si) @ ui.mT,
                    "sum": lambda t: layer.base_layer(t) + ((t @ v.mT) * s) @ u.mT,
                }
                for name, fn in parts.items():
                    print(f"    {name}", f"{span(lucid.compile(fn)(h), fn(h)):.4g}")
            h = want
        return False


def test_alone(tmp_path: Path) -> None:
    ok = _diagnose(tmp_path, "alone")
    ok2 = _diagnose(tmp_path, "alone again")
    ok3 = _diagnose(tmp_path, "built without grad", grad=False)
    assert ok and ok2 and ok3


@pytest.mark.parametrize("kind", list(_TUNERS), ids=lambda t: t.name)
def test_after(kind: PeftType, tmp_path: Path) -> None:
    recipe = RECIPES[kind]
    model = _build(recipe, tmp_path)
    with lucid.no_grad():
        compiled = lucid.compile(model)
        first = recipe.call(compiled, F, "metal")
        off = span(first, recipe.call(model, F, "metal"))
    (tmp_path / "o").mkdir()
    assert _diagnose(tmp_path / "o", f"after {kind.name}") and off <= _allowed(first)
