"""A handle follows its module through ``deepcopy`` and pickling (LCD-1306)."""

import copy
import pickle
import subprocess
import sys
from collections.abc import Callable

import pytest

import lucid
import lucid.nn as nn
from lucid.nn.hooks import RemovableHandle


def _pre(module: nn.Module, args: object) -> None:
    del module, args


def _pre_kw(module: nn.Module, args: object, kwargs: object) -> None:
    del module, args, kwargs


def _post(module: nn.Module, args: object, output: object) -> None:
    del module, args, output


def _post_kw(module: nn.Module, args: object, kwargs: object, output: object) -> None:
    del module, args, kwargs, output


def _any(*args: object) -> None:
    del args


_REGISTER: dict[str, Callable[[nn.Module], RemovableHandle]] = {
    "forward_pre": lambda m: m.register_forward_pre_hook(_pre),
    "forward_pre_kwargs": lambda m: m.register_forward_pre_hook(_pre_kw, with_kwargs=True),
    "forward": lambda m: m.register_forward_hook(_post),
    "forward_kwargs_always": lambda m: m.register_forward_hook(
        _post_kw, with_kwargs=True, always_call=True
    ),
    "backward_pre": lambda m: m.register_full_backward_pre_hook(_any),
    "backward": lambda m: m.register_full_backward_hook(_any),
    "state_dict_pre": lambda m: m.register_state_dict_pre_hook(_any),
    "state_dict_post": lambda m: m.register_state_dict_post_hook(_any),
    "load_pre": lambda m: m.register_load_state_dict_pre_hook(_any),
    "load_post": lambda m: m.register_load_state_dict_post_hook(_any),
}


def _held(module: nn.Module) -> int:
    """Every hook entry and key the module holds."""
    return sum(len(value) for name, value in module.__dict__.items() if "_hooks" in name)


def _round_trip(value: object, how: str) -> object:
    return copy.deepcopy(value) if how == "deepcopy" else pickle.loads(pickle.dumps(value))


@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
@pytest.mark.parametrize("handle_first", [False, True], ids=["module-first", "handle-first"])
@pytest.mark.parametrize("name", list(_REGISTER))
def test_a_copied_handle_removes_the_copys_hook(name: str, handle_first: bool, how: str) -> None:
    model = nn.Linear(2, 2)
    handle = _REGISTER[name](model)
    held = _held(model)
    if handle_first:
        other_handle, other = _round_trip((handle, model), how)  # type: ignore[misc]
    else:
        other, other_handle = _round_trip((model, handle), how)  # type: ignore[misc]
    other_handle.remove()
    assert _held(other) == 0
    assert _held(model) == held
    other(lucid.zeros(1, 2))
    other.load_state_dict(other.state_dict())
    handle.remove()
    assert _held(model) == 0


@pytest.mark.parametrize("name", list(_REGISTER))
def test_a_handle_copied_alone_leaves_the_original(name: str) -> None:
    model = nn.Linear(2, 2)
    handle = _REGISTER[name](model)
    held = _held(model)
    copy.deepcopy(handle).remove()
    pickle.loads(pickle.dumps(handle)).remove()
    assert _held(model) == held


def test_a_handle_outliving_its_module_removes_nothing() -> None:
    handle = nn.Linear(2, 2).register_forward_pre_hook(_pre_kw, with_kwargs=True)
    handle.remove()
    handle.remove()


def test_a_handle_pickled_the_old_way_still_loads() -> None:
    hooks: dict[int, object] = {1: _pre}
    keys = {1}
    handle = pickle.loads(pickle.dumps(RemovableHandle(hooks, 1, (keys,))))
    handle.remove()
    assert not handle._hooks and not handle._extra_sets[0]


_SCRIPT = """
import pickle, sys
import lucid.nn as nn
def first(module, args): pass
def second(module, args): pass
if sys.argv[2] == "save":
    model = nn.Linear(2, 2)
    handle = model.register_forward_pre_hook(first)
    open(sys.argv[1], "wb").write(pickle.dumps((model, handle)))
else:
    model, handle = pickle.load(open(sys.argv[1], "rb"))
    model.register_forward_pre_hook(second)
    handle.remove()
    print([hook.__name__ for hook in model._forward_pre_hooks.values()])
"""


def test_a_loaded_hook_is_not_overwritten_by_a_new_one(tmp_path: object) -> None:
    path = f"{tmp_path}/model.pkl"
    for step in ("save", "load"):
        done = subprocess.run(
            [sys.executable, "-c", _SCRIPT, path, step], capture_output=True, text=True, check=True
        )
    assert done.stdout.strip() == "['second']"
