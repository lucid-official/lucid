"""The rules stage: ``python -m tools.rules audit``, reported as a stage of the audit.

The rule audit is its own program, and stays one: it asks whether every rule
in ``tools/rules/registry`` is wired where it says and whether each check can
go red.  This stage runs it in a child process from the checkout's root,
repeats what it printed and keeps its exit convention, which is not the
audit's usual one: ``1`` is a finding, ``2`` a control that could not run,
and the second is never read as the first.

``tools/`` is not part of an installed wheel, so :func:`validate` refuses the
run by name there.
"""

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lucid.test.audit._console import Timer, fmt_duration

if TYPE_CHECKING:
    from lucid.test.audit._console import Console

_ENTRY = Path("tools", "rules", "__main__.py")
#: What the child interpreter is given; a test puts a stand-in here.
_COMMAND: tuple[str, ...] = ("-m", "tools.rules", "audit")
#: One line of the rule audit's report: a finding, or a control that did not run.
_FINDING = re.compile(r"^  (?:VIOLATION|UNMEASURED)\s", re.MULTILINE)


@dataclass(frozen=True)
class RulesResult:
    """What the rule audit said: how many findings, and whether it could judge."""

    findings: int
    unmeasured: bool


def validate(root: Path) -> str | None:
    """Why the stage cannot run in the checkout at ``root``, or ``None``."""
    if (root / _ENTRY).is_file():
        return None
    return (
        f"--rules runs tools/rules, and {root / _ENTRY} is not there: tools/ comes with "
        "a source checkout, not with an installed wheel"
    )


def run_rules_stage(console: Console, root: Path) -> RulesResult:
    """Run the rule audit of the checkout at ``root`` and repeat its report."""
    console.banner("Rules", "is every rule wired where it says, and can each check go red")
    console.always(console.paint("  python -m tools.rules audit (takes minutes)", "grey"))
    timer = Timer()
    done = subprocess.run(
        [sys.executable, *_COMMAND],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    for line in (done.stdout + done.stderr).splitlines():
        console.always(line)
    console.always(console.paint(f"  [{fmt_duration(timer.elapsed)}]", "grey"))
    findings = len(_FINDING.findall(done.stdout))
    # An uncaught exception exits 1 as well, and it is no finding about the rules.
    crashed = done.returncode == 1 and "Traceback (most recent call last)" in done.stderr
    unmeasured = crashed or done.returncode not in (0, 1)
    if done.returncode != 0:
        findings = max(findings, 1)
    return RulesResult(findings, unmeasured)


__all__ = ["RulesResult", "run_rules_stage", "validate"]
