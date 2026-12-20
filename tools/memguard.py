"""Memory guard for commands Claude Code runs on the MacBook.

The MacBook (16 GB) is for editing and small checks; heavy work belongs on the
Mac Studio.  An agent's sweep script once grew to a 44 GB footprint there and
pushed the machine deep into swap (2026-12-20).  This watchdog makes that
impossible instead of merely forbidden: every few seconds it reads each
process's memory footprint (``top``'s MEM column — compressed and swapped
pages included, which RSS hides), and a process over the limit whose ancestry
leads to a Claude Code binary is terminated (SIGTERM, then SIGKILL).  The
user's own programs are never touched: anything not started by a Claude
session is ignored.

It runs only on the MacBook (``hostname -s``), is started on demand by the
``agent_ws.py hook`` PreToolUse entry (one instance per machine, a pid file
guards against duplicates), and exits on its own once no Claude session is
left.  Every kill is logged to ``~/Library/Logs/lucid-memguard.log``.

Usage::

    python3 tools/memguard.py run        # the watchdog loop (normally spawned by the hook)
    python3 tools/memguard.py ensure     # start it in the background unless already running
    python3 tools/memguard.py status

Limit: ``LUCID_MEMGUARD_GB`` (default 4).  Poll interval: ``LUCID_MEMGUARD_SEC`` (default 3).
"""

import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

MACBOOK = "Chans-M1-Pro-MacBook-Pro"
PID_FILE = Path.home() / "Library" / "Caches" / "lucid" / "memguard.pid"
LOG_FILE = Path.home() / "Library" / "Logs" / "lucid-memguard.log"
CLAUDE_MARK = "/native-binary/claude"
_SIZE = re.compile(r"^(\d+(?:\.\d+)?)([BKMGT])\+?-?$")
_UNIT = {"B": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}


def limit_bytes() -> int:
    return int(float(os.environ.get("LUCID_MEMGUARD_GB", "4")) * (1 << 30))


def on_macbook() -> bool:
    return socket.gethostname().split(".")[0] == MACBOOK


def log(line: str) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as fh:
        fh.write(f"{time.strftime('%F %T')} {line}\n")


def process_table() -> dict[int, tuple[int, str]]:
    """pid -> (ppid, command) for every process."""
    out = subprocess.run(
        ["ps", "-Ao", "pid=,ppid=,command="], capture_output=True, text=True, check=False
    ).stdout
    table: dict[int, tuple[int, str]] = {}
    for row in out.splitlines():
        parts = row.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) > 2 else "")
    return table


def footprints(count: int = 25) -> list[tuple[int, int]]:
    """(pid, footprint bytes) for the largest processes, per ``top``."""
    out = subprocess.run(
        ["top", "-l", "1", "-o", "mem", "-n", str(count), "-stats", "pid,mem"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    rows: list[tuple[int, int]] = []
    for row in out.splitlines():
        parts = row.split()
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        m = _SIZE.match(parts[1])
        if m:
            rows.append((int(parts[0]), int(float(m.group(1)) * _UNIT[m.group(2)])))
    return rows


def claude_ancestor(pid: int, table: dict[int, tuple[int, str]]) -> int | None:
    """The Claude Code process this pid descends from, if any (itself excluded)."""
    seen: set[int] = set()
    cur = table.get(pid, (0, ""))[0]
    while cur > 1 and cur not in seen:
        seen.add(cur)
        ppid, cmd = table.get(cur, (0, ""))
        if CLAUDE_MARK in cmd.split(" ", 1)[0]:
            return cur
        cur = ppid
    return None


def any_claude(table: dict[int, tuple[int, str]]) -> bool:
    return any(CLAUDE_MARK in cmd.split(" ", 1)[0] for _, cmd in table.values())


def terminate(pid: int, size: int, cmd: str) -> None:
    gb = size / (1 << 30)
    log(f"KILL pid={pid} footprint={gb:.1f}G limit={limit_bytes() / (1 << 30):.0f}G cmd={cmd[:300]}")
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(10):
            time.sleep(0.5)
            os.kill(pid, 0)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError as exc:
        log(f"cannot kill pid={pid}: {exc}")


def sweep() -> bool:
    """One pass. Returns False once no Claude session is left."""
    table = process_table()
    if not any_claude(table):
        return False
    limit = limit_bytes()
    me = os.getpid()
    for pid, size in footprints():
        if size <= limit:
            break  # sorted by footprint, the rest are smaller
        if pid == me or pid not in table:
            continue
        cmd = table[pid][1]
        if CLAUDE_MARK in cmd.split(" ", 1)[0]:
            continue  # never kill a Claude session itself
        if claude_ancestor(pid, table) is not None:
            terminate(pid, size, cmd)
    return True


def running_pid() -> int | None:
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def cmd_run() -> int:
    if not on_macbook():
        return 0
    if (other := running_pid()) is not None and other != os.getpid():
        return 0
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()))
    interval = float(os.environ.get("LUCID_MEMGUARD_SEC", "3"))
    log(f"start pid={os.getpid()} limit={limit_bytes() / (1 << 30):.0f}G")
    try:
        while sweep():
            time.sleep(interval)
    finally:
        if running_pid() == os.getpid():
            PID_FILE.unlink(missing_ok=True)
        log(f"stop pid={os.getpid()} (no Claude session left)")
    return 0


def ensure() -> None:
    """Start the watchdog in the background unless it is already running."""
    if not on_macbook() or running_pid() is not None:
        return
    subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "run"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "run":
        return cmd_run()
    if cmd == "ensure":
        ensure()
        return 0
    pid = running_pid()
    print(f"memguard: {'running pid=' + str(pid) if pid else 'not running'}"
          f" · limit {limit_bytes() / (1 << 30):.0f}G · macbook={on_macbook()} · log {LOG_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
