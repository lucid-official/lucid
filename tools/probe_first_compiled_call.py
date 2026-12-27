"""Repeat the first compiled call of small adapted models and compare it with eager."""

import sys
import tempfile
import time
import warnings
from pathlib import Path

import lucid
from lucid.peft import PeftType
from lucid.test.unit.peft._tuner_recipes import RECIPES, span
from lucid.test.unit.peft.test_compile_follows_in_place_change import _allowed, _build


def main() -> None:
    warnings.simplefilter("ignore")
    seconds, only = float(sys.argv[1]), sys.argv[2:]
    names = [PeftType[n] for n in only] or list(RECIPES)
    start, runs, bad = time.time(), 0, 0
    while time.time() - start < seconds:
        kind = names[runs % len(names)]
        recipe = RECIPES[kind]
        with tempfile.TemporaryDirectory() as scratch, lucid.no_grad():
            model = _build(recipe, Path(scratch))
            compiled = lucid.compile(model)
            first = recipe.call(compiled, lucid.float32, "metal")
            eager = recipe.call(model, lucid.float32, "metal")
            off = span(first, eager)
            if off > _allowed(eager):
                bad += 1
                again = [recipe.call(compiled, lucid.float32, "metal") for _ in range(3)]
                eager2 = recipe.call(model, lucid.float32, "metal")
                fresh = recipe.call(lucid.compile(model), lucid.float32, "metal")
                on_cpu = recipe.call(model.to("cpu"), lucid.float32, "cpu").to("metal")
                print(f"run {runs} {kind.name} BAD {off:.4g}")
                print("  compiled again - eager", [f"{span(a, eager2):.3g}" for a in again])
                print("  eager - eager", f"{span(eager, eager2):.3g}", "first - again", f"{span(first, again[0]):.3g}")
                print("  fresh compile - eager", f"{span(fresh, eager2):.3g}", "eager - cpu", f"{span(eager, on_cpu):.3g}")
                print("  first", first.numpy().tolist())
                print("  eager", eager.numpy().tolist(), flush=True)
        runs += 1
    print(f"runs {runs} bad {bad} in {time.time() - start:.0f} s", flush=True)


main()
