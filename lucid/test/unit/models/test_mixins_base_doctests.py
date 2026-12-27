"""The ``Examples`` blocks of the model base class and mixins run (LCD-1296).

The audit's documentation stage skips the zoo, so these are run here, in a
namespace of the same shape (the module's own names plus ``lucid``).
"""

import contextlib
import doctest
import importlib
import io

import pytest


@pytest.mark.slow
@pytest.mark.usefixtures("cpu_default")  # as a reader runs them: a fresh process, on the CPU
@pytest.mark.parametrize("module_name", ["lucid.models._base", "lucid.models._mixins"])
def test_examples_run(module_name: str) -> None:
    lucid = importlib.import_module("lucid")
    module = importlib.import_module(module_name)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured):
        result = doctest.testmod(
            module,
            optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE,
            extraglobs={"lucid": lucid},
            report=False,
        )
    assert result.failed == 0, f"{module_name}:\n{captured.getvalue()}"
