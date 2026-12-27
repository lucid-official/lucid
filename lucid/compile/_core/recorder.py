"""
lucid.compile._core.recorder — which of the user's functions a trace really runs.

While a trace runs, :mod:`sys.monitoring` reports every Python function that
starts.  Library code (lucid, the standard library, ``site-packages``) is
switched off the first time it is seen, so what is left is the caller's: the
forward, its helpers, base classes, decorators, operator methods, properties,
hooks and ``loss_fn``.  Each is handed, with its frame, to the observers of the
thread it started on (:mod:`~lucid.compile._core.outer_state`).

A tool id of its own keeps it clear of a debugger, a profiler and coverage.
With none free, :func:`sys.setprofile` is used when nothing else holds it;
with neither, nothing can be recorded and :func:`unavailable` says so.

A thread the traced call starts is recorded with it.  A thread that was running
before (a pool's worker) is not.
"""

import os
import sys
import sysconfig
import threading
from contextlib import suppress
from types import CodeType, FrameType
from typing import Protocol

import lucid

__all__ = ["Observer", "is_library_file", "is_library_module", "start", "stop", "unavailable"]


class Observer(Protocol):
    """What a trace's record is handed.

    Any object with :meth:`saw` can be started on the recorder
    (:func:`start`) and is then told of each function of the caller's.
    """

    def saw(self, code: CodeType, frame: FrameType) -> None:
        """A function of the caller's started."""
        ...


_LUCID_DIR = os.path.dirname(os.path.abspath(lucid.__file__)) + os.sep
_TEST_DIR = _LUCID_DIR + "test" + os.sep
_STDLIB_DIR = sysconfig.get_paths()["stdlib"] + os.sep
_PACKAGES = (f"{os.sep}site-packages{os.sep}", f"{os.sep}dist-packages{os.sep}")

_EVENT = sys.monitoring.events.PY_START
# Ids no debugger, coverage tool, profiler or optimizer is given.
_IDS = (3, 4)


# What :func:`is_library_module` found, by name: asked on every call's key.
_LIBRARY: dict[str, bool] = {}


def is_library_file(path: str) -> bool:
    """Whether code from ``path`` is library code, which is not followed.

    Parameters
    ----------
    path : str
        A code object's or a module's file.

    Returns
    -------
    bool
        ``True`` for lucid (its tests aside), the standard library and
        installed packages.
    """
    if path.startswith("<frozen"):
        return True
    if path.startswith(_LUCID_DIR):
        return not path.startswith(_TEST_DIR)
    return path.startswith(_STDLIB_DIR) or any(part in path for part in _PACKAGES)


def is_library_module(name: object) -> bool:
    """Whether the module called ``name`` is library code.

    Parameters
    ----------
    name : object
        A module's ``__name__``.

    Returns
    -------
    bool
        ``False`` for anything not imported.
    """
    if not isinstance(name, str):
        return False
    known = _LIBRARY.get(name)
    if known is None:
        module = sys.modules.get(name)
        if module is None:
            return False
        path = getattr(module, "__file__", None)
        known = name in sys.builtin_module_names or (
            isinstance(path, str) and is_library_file(path)
        )
        _LIBRARY[name] = known
    return known


class _Session:
    """The observers of one thread's traces, innermost last."""

    def __init__(self) -> None:
        self.observers: list[Observer] = []
        #: The threads that ran when the outermost trace began.
        self.before: frozenset[int] = frozenset()


class _Recorder:
    """The process-wide hook, on while any thread has an observer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[int, _Session] = {}
        self._tool: int | None = None
        self._profiling = False

    def _claim(self) -> int | None:
        if self._tool is None:
            for tool in _IDS:
                if sys.monitoring.get_tool(tool) is None:
                    with suppress(ValueError):
                        sys.monitoring.use_tool_id(tool, "lucid.compile")
                        sys.monitoring.register_callback(tool, _EVENT, self._started)
                        self._tool = tool
                        break
        return self._tool

    def unavailable(self) -> str | None:
        """Why nothing can be recorded, or ``None``."""
        if self._claim() is not None or self._profiling or sys.getprofile() is None:
            return None
        return (
            "the sys.monitoring tool ids 3 and 4 are both taken and sys.setprofile "
            "holds another profiler, so what the call reads cannot be seen"
        )

    def _started(self, code: CodeType, _offset: int) -> object:
        if is_library_file(code.co_filename):
            return sys.monitoring.DISABLE
        self._tell(code, sys._getframe(1))
        return None

    def _profiled(self, frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and not is_library_file(frame.f_code.co_filename):
            self._tell(frame.f_code, frame)

    def _tell(self, code: CodeType, frame: FrameType) -> None:
        ident = threading.get_ident()
        session = self._sessions.get(ident)
        found = [session] if session is not None else []
        if session is None:
            # A thread started while a trace ran is part of that trace.
            found = [s for s in list(self._sessions.values()) if ident not in s.before]
        if not found:
            return
        # A library's generated methods have no file of their own.
        if code.co_filename == "<string>" and is_library_module(frame.f_globals.get("__name__")):
            return
        for each in found:
            for observer in tuple(each.observers):
                observer.saw(code, frame)

    def start(self, observer: Observer) -> None:
        """Hand ``observer`` what starts on this thread from now on."""
        ident = threading.get_ident()
        with self._lock:
            session = self._sessions.get(ident)
            if session is None:
                session = self._sessions[ident] = _Session()
                session.before = frozenset(t.ident for t in threading.enumerate() if t.ident)
            session.observers.append(observer)
            tool = self._claim()
            if tool is not None:
                sys.monitoring.set_events(tool, _EVENT)
            elif not self._profiling and sys.getprofile() is None:
                sys.setprofile(self._profiled)
                threading.setprofile(self._profiled)
                self._profiling = True

    def stop(self, observer: Observer) -> None:
        """Stop handing ``observer`` anything; a second call does nothing."""
        with self._lock:
            for ident, session in list(self._sessions.items()):
                if observer in session.observers:
                    session.observers.remove(observer)
                    if not session.observers:
                        del self._sessions[ident]
            if self._sessions:
                return
            if self._tool is not None:
                sys.monitoring.set_events(self._tool, 0)
            if self._profiling:
                sys.setprofile(None)
                threading.setprofile(None)
                self._profiling = False


_RECORDER = _Recorder()
start = _RECORDER.start
stop = _RECORDER.stop
unavailable = _RECORDER.unavailable
