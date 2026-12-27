"""``tools/memguard.py exec`` stops its job and reports 137 (LCD-1335)."""

import os
import sys

import pytest

from tools import memguard


@pytest.mark.parametrize("group_refused", [False, True])
def test_a_job_over_a_limit_is_stopped_with_137(
    group_refused: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also where the system refuses the signal to the group and only single processes take one."""
    logged: list[str] = []
    monkeypatch.setattr(memguard, "log", logged.append)
    monkeypatch.setattr(memguard, "breach", lambda root, limit, min_disk: "over the limit")
    if group_refused:

        def refuse(pgid: int, sig: int) -> None:
            raise PermissionError(1, "Operation not permitted")

        monkeypatch.setattr(os, "killpg", refuse)

    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert memguard.cmd_exec(["--", *command]) == 137
    assert any("cannot signal the group" in line for line in logged) == group_refused
