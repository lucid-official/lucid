"""The caller's ambient state that a trace records into its executable.

Scopes and process defaults that change what a forward computes without
being an argument of the call, so
:class:`~lucid.compile._core.signature.CacheKey` holds them.
"""

from lucid import _globals
from lucid._C import engine as _C_engine
from lucid._dtype import dtype


def _autocast_state() -> tuple[_C_engine.Dtype | None, _C_engine.Dtype | None]:
    """The caller's autocast dtype on the CPU and on Metal.

    Returns
    -------
    tuple of (Dtype or None, Dtype or None)
        ``None`` for a device with no active region.

    Notes
    -----
    Autocast is a per-device state.  Asked about no device in particular, a
    ``cpu`` region and a ``metal`` region of one dtype read the same and
    shared an executable (LCD-1259).
    """
    return (
        _C_engine.amp_active_dtype(_C_engine.Device.CPU),
        _C_engine.amp_active_dtype(_C_engine.Device.GPU),
    )


def _factory_defaults() -> tuple[dtype, str]:
    """The default dtype and device at the call site.

    Returns
    -------
    tuple of (dtype, str)
        What a factory in the forward that names neither (``lucid.ones(n)``)
        is built with, and so what a trace records.
    """
    return (_globals.get_default_dtype(), _globals._default_device_str)
