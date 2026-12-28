"""Let ``coverage`` see what the compile recorder runs.

The recorder's work happens inside a ``sys.monitoring`` callback, and CPython hides what
a callback runs from every other tool, on that thread.  A coverage run then reports the
readers of outside state as untested (20% where 95% of the lines run).  While coverage
measures, the callback hands its work to a second thread and waits for it.
"""

import contextvars
import sys
import threading
from collections.abc import Callable
from queue import SimpleQueue
from types import CodeType, FrameType

from lucid._C import engine as _C_engine
from lucid.compile._core.recorder import Observer

__all__ = ["MeasuredObserver", "coverage_is_on"]

_PATIENCE = 60.0


def coverage_is_on() -> bool:
    """Whether ``coverage`` measures this process."""
    module = sys.modules.get("coverage")
    return module is not None and module.Coverage.current() is not None


class _Helper:
    """The thread the work is handed to, started at the first piece."""

    def __init__(self) -> None:
        self._work: SimpleQueue[Callable[[], None]] = SimpleQueue()
        self._done: SimpleQueue[BaseException | None] = SimpleQueue()
        self._thread: threading.Thread | None = None

    def _serve(self) -> None:
        while True:
            self._done.put(self._outcome())

    def _outcome(self) -> BaseException | None:
        # A frame of its own: nothing of one piece is held while waiting for the next.
        try:
            self._work.get()()
        except BaseException as why:
            return why
        return None

    def run(self, work: Callable[[], None]) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._serve, daemon=True)
            self._thread.start()
        self._work.put(work)
        why = self._done.get(timeout=_PATIENCE)
        if why is not None:
            raise why


_HELPER = _Helper()


class MeasuredObserver:
    """``observer``, told on the helper thread.

    Parameters
    ----------
    observer : Observer
        What the recorder was given.
    """

    def __init__(self, observer: Observer) -> None:
        self._observer = observer

    def saw(self, code: CodeType, frame: FrameType) -> None:
        """Hand the observer what started."""
        if _C_engine.compile.current_tracer() is None:
            # Whether a tracer is installed is the thread's own; the observer asks.
            self._observer.saw(code, frame)
            return
        context = contextvars.copy_context()
        _HELPER.run(lambda: context.run(self._observer.saw, code, frame))

    def __eq__(self, other: object) -> bool:
        """The recorder finds the observer it is told to stop by equality."""
        return other is self._observer or other is self

    __hash__ = object.__hash__
