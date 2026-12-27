"""The refusal of weights that do not exist says which ones do (LCD-1337)."""

import pytest

from lucid.models import create_model, list_models
from lucid.weights import list_pretrained


def test_a_family_with_weights_elsewhere_names_them() -> None:
    with pytest.raises(NotImplementedError) as refused:
        create_model("densenet_264", pretrained=True)
    message = str(refused.value)
    held = [name for name in list_models(family="densenet") if list_pretrained(name)]
    assert held and all(f"``{name}``" in message for name in held)
    assert "``densenet_264_cls``" not in message


def test_a_family_without_any_says_so() -> None:
    from lucid.models._registry import _REGISTRY

    bare = {
        entry.family
        for entry in _REGISTRY.values()
        if not any(list_pretrained(name) for name in list_models(family=entry.family))
    }
    refusals = []
    for family in sorted(bare):
        for name in list_models(family=family):
            try:
                create_model(name, pretrained=True)
            except NotImplementedError as error:
                refusals.append((family, str(error)))
            except Exception:  # not a factory that refuses through the helper
                pass
            break
    named = [(f, m) for f, m in refusals if "No pretrained weights are published" in m]
    assert named
    assert all(f"No model of the ``{f}`` family publishes weights" in m for f, m in named)
