"""A compiled call given a complex operand answers as eager does (LCD-1181).

MPSGraph aborted the process on ``cumsum``, ``sort``, ``topk`` and others
with a complex tensor, and answered ``clamp`` or a large ``tanh`` with other
values.  ``lucid/_C/compile/ComplexOperands.h`` now declares which lowerings
take one; every other trace runs eagerly.  The cases live in
:mod:`._complex_probes` and run in a child process, since a regression is an
abort.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import lucid

from lucid._C import engine as _C_engine
from lucid.compile import _tracing
from lucid.test.unit.compile import _complex_probes as probes

_ROOT = Path(lucid.__file__).resolve().parent.parent
_HEADER = _ROOT / "lucid" / "_C" / "compile" / "ComplexOperands.h"


def _declared() -> set[str]:
    source = _HEADER.read_text()
    table = source[source.index("kForward{") : source.index("};")]
    return set(re.findall(r'"(\w+)"', table))


def _run(jobs: list[str], **env: str) -> dict[str, str]:
    """Job → why it failed, for every job that did.

    All of them go to one child.  When it dies the job it had started is
    charged with the abort and a new child takes the rest.
    """
    failed: dict[str, str] = {}
    pending = list(jobs)
    while pending:
        child = subprocess.run(
            [sys.executable, "-m", probes.__name__, *pending],
            cwd=_ROOT,
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        running = None
        done: set[str] = set()
        for line in child.stdout.splitlines():
            if line.startswith("START "):
                running = line[6:]
            elif line.startswith("RES "):
                job, bad = json.loads(line[4:])
                done.add(job)
                running = None
                if bad:
                    failed[job] = bad
        if child.returncode != 0:
            assert running is not None, child.stderr[-2000:]
            failed[running] = f"the process died: {child.stderr[-300:]}"
            done.add(running)
        pending = [job for job in pending if job not in done]
    return failed


def test_every_declared_lowering_has_a_proof() -> None:
    assert _declared() == set(probes.PROOFS)


@pytest.mark.parametrize("kind", ["proof", "refused", "special", "fwd", "grad", "graph"])
def test_complex_operands_answer_as_eager(kind: str, device_gpu_only: str) -> None:
    jobs = [job for job in probes.jobs() if job.startswith(f"{kind}:")]
    assert jobs
    assert _run(jobs) == {}


def test_mpsgraph_autodiff_does_not_stand_in(device_gpu_only: str) -> None:
    jobs = [job for job in probes.jobs() if job.startswith("graph:")]
    jobs.remove("graph:off_path_compiled")  # autodiff refuses the whole graph
    assert _run(jobs, LUCID_MANUAL_VJP="0") == {}


_ATAN2_CALLS = {
    "atan2": lambda a, b: lucid.atan2(a, b),
    "arctan2": lambda a, b: lucid.arctan2(a, b),
    "method": lambda a, b: a.atan2(b),
    "inplace": lambda a, b: a.clone().atan2_(b),
}


@pytest.mark.parametrize("call", list(_ATAN2_CALLS))
def test_complex_atan2_is_refused_eager_and_recording(call: str, device: str) -> None:
    """The reference has no complex ``atan2``; the refusal comes before any trace node."""
    z = lucid.tensor([1 + 1j, -1 - 1j], dtype=lucid.complex64, device=device)
    fn = _ATAN2_CALLS[call]
    refusal = "atan2 does not accept complex64"
    with pytest.raises(_C_engine.NotImplementedError, match=refusal):
        fn(z, z)
    with lucid.no_grad(), _tracing() as tracer:
        with pytest.raises(_C_engine.NotImplementedError, match=refusal):
            fn(z, z)
    # the in-place form's own ``clone`` is the only thing recorded
    want = ["contiguous"] if call == "inplace" else []
    assert [node.name for node in tracer.graph.ops] == want


@pytest.mark.parametrize("other", [lucid.float32, lucid.int64], ids=["float", "int"])
def test_atan2_of_a_complex_and_a_real_operand_is_refused(other: lucid.dtype, device: str) -> None:
    z = lucid.tensor([1 + 1j], dtype=lucid.complex64, device=device)
    r = lucid.ones((1,), dtype=other, device=device)
    for a, b in ((z, r), (r, z)):
        with pytest.raises(_C_engine.NotImplementedError, match="atan2 does not accept complex"):
            lucid.atan2(a, b)
