"""The dtype and device a factory call falls back on, held by one object.

A factory call reads the default once per call, in the form the engine takes,
so :class:`FactoryDefaults` resolves each form when the default changes and
hands it out as a plain attribute.  Nothing else keeps a copy.
"""

import threading
from typing import Final, final

from lucid._C import engine as _C_engine
from lucid._device import device as _dev
from lucid._dtype import dtype, float32 as _f32, to_engine_dtype

#: ``dtype`` under a name that the attribute of :class:`FactoryDefaults` does not hide.
type _DType = dtype


@final
class FactoryDefaults:
    """The process-wide default dtype and device, in every form a reader needs.

    Attributes
    ----------
    dtype : lucid.dtype
        The default dtype.
    dtype_enum : engine.Dtype
        ``dtype`` as the engine takes it.
    float_is_f32 : bool
        Whether ``dtype`` is ``float32``, the dtype the engine's unary kernels
        promote a bool or integer operand to on their own.
    device_type : str
        ``"cpu"`` or ``"metal"``.
    device_enum : engine.Device
        ``device_type`` as the engine takes it.
    """

    __slots__ = ("_lock", "device_enum", "device_type", "dtype", "dtype_enum", "float_is_f32")

    dtype: _DType
    dtype_enum: _C_engine.Dtype
    float_is_f32: bool
    device_type: str
    device_enum: _C_engine.Device

    def __init__(self, default_dtype: _DType, default_device: _dev) -> None:
        """Start from ``default_dtype`` on ``default_device``."""
        self._lock = threading.Lock()
        self.set_dtype(default_dtype)
        self.set_device(default_device)

    def set_dtype(self, value: _DType) -> None:
        """Make ``value`` the default dtype, for every thread."""
        resolved = to_engine_dtype(value)
        with self._lock:
            self.dtype = value
            self.dtype_enum = resolved
            self.float_is_f32 = resolved == _C_engine.Dtype.F32

    def set_device(self, value: _dev) -> None:
        """Make ``value`` the default device, for every thread."""
        with self._lock:
            self.device_type = value.type
            self.device_enum = value._engine


#: The one instance.  Read its attributes at the call; do not copy them.
DEFAULTS: Final = FactoryDefaults(_f32, _dev("cpu"))


def set_default_dtype(d: dtype, /) -> None:
    """Set the dtype used by factory functions when none is supplied.

    Affects ``lucid.tensor``, ``lucid.zeros``, ``lucid.ones``,
    ``lucid.randn`` and every other constructor that defaults to
    ``dtype=None``.  Existing tensors are not converted.  Thread-safe; the
    change becomes visible to every thread on the next factory call.

    Parameters
    ----------
    d : lucid.dtype
        New default — typically :data:`lucid.float32` (the framework
        default) or :data:`lucid.float64` for higher-precision research
        runs.

    Raises
    ------
    TypeError
        If ``d`` is not a dtype.  Checked here rather than at first use:
        this writes process-wide state that every later factory call
        reads, so an unusable value has to be refused at the point it
        was passed.  Stored unchecked, it surfaced as a failure inside
        an unrelated ``lucid.tensor`` call an arbitrary distance away.
    """
    if not isinstance(d, dtype):
        raise TypeError(f"Default dtype must be a lucid.dtype, got {d!r}")
    DEFAULTS.set_dtype(d)


def get_default_dtype() -> dtype:
    """Return the dtype currently used by factory functions.

    Reads the same object the dispatch path consults — so a freshly
    constructed ``lucid.zeros(3)`` (with no explicit ``dtype``) lands
    on the value returned here.

    Returns
    -------
    lucid.dtype
        Current default dtype.  Initialised to :data:`lucid.float32`;
        mutated by :func:`set_default_dtype`.
    """
    return DEFAULTS.dtype


def set_default_device(device: _dev | str) -> None:
    """Set the device used by factory functions when none is supplied.

    Same scope as :func:`set_default_dtype` but for placement.
    Existing tensors are not moved; subsequent factory calls observe
    the new default on the next invocation.  Thread-safe.

    Parameters
    ----------
    device : lucid.device or str
        New default placement.  Either a :class:`~lucid._device.device`
        instance or a string like ``"cpu"`` / ``"metal"``.

    Raises
    ------
    TypeError
        If ``device`` is neither a device nor a string.
    ValueError
        If the string does not name a device.

    Notes
    -----
    Both are checked here rather than at first use.  The previous
    ``d if isinstance(d, str) else d.type`` accepted *any* object with a
    ``.type`` attribute — a tensor has one, and passing one stored a
    bound method as the process-wide default, after which every
    subsequent factory call failed with an unparseable device and no
    trace of where the value came from.
    """
    if isinstance(device, _dev):
        resolved = device
    elif isinstance(device, str):
        resolved = _dev(device)  # raises ValueError on an unknown name
    else:
        raise TypeError(f"Default device must be a lucid.device or str, got {device!r}")
    DEFAULTS.set_device(resolved)


def get_default_device() -> _dev:
    """Return the default device used by factory functions.

    Mirror of :func:`get_default_dtype` for placement.  The result is a
    :class:`~lucid._device.device`, so it round-trips through
    :func:`set_default_device` and can be passed straight to ``.to`` or a
    ``device=`` argument.

    Returns
    -------
    device
        ``device("cpu")`` or ``device("metal")``.  Initialised to the CPU;
        mutated by :func:`set_default_device`.

    Examples
    --------
    >>> import lucid
    >>> lucid.get_default_device()
    device('cpu')
    """
    return _dev(DEFAULTS.device_type)
