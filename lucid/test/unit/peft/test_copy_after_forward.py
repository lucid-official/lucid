"""A model that has run a forward can still be copied and pickled (LCD-1324)."""

import copy
import pickle
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import PeftModel, PeftType
from lucid.peft.tuners.xlora import XLoraModel
from lucid.test.unit.peft._tuner_recipes import RECIPES, Recipe, adapted, perturb


def _ran(recipe: Recipe, scratch: Path) -> PeftModel:
    lucid.manual_seed(0)
    _, model = adapted(recipe, lucid.float32, "cpu", scratch)
    perturb(model)
    return model.eval()


def _call(recipe: Recipe, model: nn.Module) -> lucid.Tensor:
    return recipe.call(model, lucid.float32, "cpu")


@pytest.mark.parametrize("peft_type", RECIPES, ids=lambda t: t.value)
def test_a_copy_answers_as_the_model_does(peft_type: PeftType, tmp_path: Path) -> None:
    recipe = RECIPES[peft_type]
    model = _ran(recipe, tmp_path)
    wanted = _call(recipe, model)  # with gradients: what the call leaves holds a graph
    for made in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        assert lucid.allclose(_call(recipe, made), wanted)


def test_xlora_scalings_are_copied_as_values(tmp_path: Path) -> None:
    recipe = RECIPES[PeftType.XLORA]
    model = _ran(recipe, tmp_path)
    host = model.base_model
    assert isinstance(host, XLoraModel)
    host.enable_scalings_logging()
    _call(recipe, model)
    latest = host.get_latest_scalings()
    assert latest is not None and latest.requires_grad  # the original keeps its graph

    made = copy.deepcopy(model).base_model
    assert isinstance(made, XLoraModel)
    copied = made.get_latest_scalings()
    assert copied is not None and not copied.requires_grad
    assert lucid.allclose(copied, latest)
    assert [lucid.allclose(a, b) for a, b in zip(made.get_scalings_log(), [latest])] == [True]
