"""LCD-1156: ``lucid.finfo`` holds the exact IEEE constants, not decimal roundings.

The table used to hold 8-digit decimal strings: ``float16.tiny`` was ``6.1035e-5``
for ``2**-14 = 6.103515625e-05``, ``float32.max`` was ``3.4028235e38`` for
``3.4028234663852886e+38`` (a value *above* the largest finite float32), and the
same for ``eps``, ``min`` and ``bfloat16.max``.  Each rounds back to the right
number once stored in its own dtype -- which is why comparing it with a numpy
scalar passed -- but as the Python float a caller reads it is off by up to
2.6e-6 relative, and ``finfo.tiny == 2.0 ** -14`` was ``False``.  Only
``float64`` was exact.

The limits are now derived from each format's mantissa width and top exponent.
The expected values below are written out from the IEEE 754 / bfloat16
definitions, independently of that derivation; a second layer checks the
derivation's structure, and the parity layer checks the reference framework.
"""

import dataclasses
import math
import struct
import sys
from types import ModuleType

import pytest

import lucid
from lucid._dtype import _FINFO_FORMATS

# (bits, eps, max, tiny == smallest_normal, resolution)
_IEEE: dict[str, tuple[int, float, float, float, float]] = {
    "float64": (64, 2.220446049250313e-16, 1.7976931348623157e308, 2.2250738585072014e-308, 1e-15),
    "float32": (32, 1.1920928955078125e-07, 3.4028234663852886e38, 1.1754943508222875e-38, 1e-06),
    "float16": (16, 0.0009765625, 65504.0, 6.103515625e-05, 1e-03),
    "bfloat16": (16, 0.0078125, 3.3895313892515355e38, 1.1754943508222875e-38, 1e-02),
}
_DTYPES = list(_IEEE)


def _info(name: str) -> lucid.finfo:
    return lucid.finfo(getattr(lucid, name))


@pytest.mark.parametrize("name", _DTYPES)
class TestExactConstants:
    def test_every_field_is_the_ieee_constant(self, name: str) -> None:
        bits, eps, mx, tiny, res = _IEEE[name]
        info = _info(name)
        assert info.bits == bits
        assert info.eps == eps
        assert info.max == mx
        assert info.min == -mx
        assert info.tiny == tiny
        assert info.smallest_normal == tiny
        assert info.resolution == res
        assert info.dtype == name

    def test_smallest_normal_is_read_and_is_two_to_the_one_minus_emax(self, name: str) -> None:
        # The field the card names: nothing in the tree read it before this.
        info = _info(name)
        _, _, max_exponent, _ = _FINFO_FORMATS[name]
        assert info.smallest_normal == math.ldexp(1.0, 1 - max_exponent)
        assert info.smallest_normal == info.tiny

    def test_eps_is_the_gap_above_one_and_max_is_the_all_ones_mantissa(self, name: str) -> None:
        info = _info(name)
        _, mantissa_bits, max_exponent, _ = _FINFO_FORMATS[name]
        assert info.eps == math.ldexp(1.0, -mantissa_bits)
        assert info.max == math.ldexp(2.0 - info.eps, max_exponent)

    def test_every_limit_survives_a_round_trip_through_its_own_dtype(self, name: str) -> None:
        """A decimal rounding would come back as a different number; an exact limit cannot."""
        info = _info(name)
        dtype = getattr(lucid, name)
        for field in ("eps", "max", "min", "tiny", "smallest_normal"):
            value = getattr(info, field)
            assert lucid.tensor(value, dtype=dtype).item() == value, field

    def test_the_limits_are_symmetric_and_ordered(self, name: str) -> None:
        info = _info(name)
        assert info.min == -info.max
        assert 0.0 < info.tiny < info.eps < 1.0 < info.max


class TestRepresentableInTheFormat:
    """Independent of Lucid's own dtype machinery: pack each limit with the format's codec."""

    @pytest.mark.parametrize(("name", "code"), [("float32", "f"), ("float16", "e")])
    def test_a_struct_codec_returns_the_same_float(self, name: str, code: str) -> None:
        info = _info(name)
        for field in ("eps", "max", "min", "tiny"):
            value = getattr(info, field)
            (back,) = struct.unpack(f"<{code}", struct.pack(f"<{code}", value))
            assert back == value, (name, field)

    def test_bfloat16_limits_are_float32_values_with_a_zero_low_half(self) -> None:
        info = _info("bfloat16")
        for field in ("eps", "max", "min", "tiny"):
            value = getattr(info, field)
            (bits,) = struct.unpack("<I", struct.pack("<f", value))
            assert bits & 0xFFFF == 0, field
            (back,) = struct.unpack("<f", struct.pack("<I", bits))
            assert back == value, field

    def test_float64_is_the_interpreters_own_float(self) -> None:
        info = _info("float64")
        assert info.eps == sys.float_info.epsilon
        assert info.max == sys.float_info.max
        assert info.min == -sys.float_info.max
        assert info.tiny == sys.float_info.min


class TestComplexDtypesReportTheirComponentFormat:
    @pytest.mark.parametrize(
        ("cplx", "real"), [("complex64", "float32"), ("complex128", "float64")]
    )
    def test_a_complex_dtype_matches_its_real_part(self, cplx: str, real: str) -> None:
        assert lucid.finfo(getattr(lucid, cplx)) == _info(real)


@pytest.mark.parity
@pytest.mark.parametrize("name", _DTYPES)
def test_every_field_equals_the_references(name: str, ref: ModuleType) -> None:
    ours = _info(name)
    theirs = ref.finfo(getattr(ref, name))
    fields = [f.name for f in dataclasses.fields(lucid.finfo)]
    assert "smallest_normal" in fields
    for field in fields:
        assert getattr(ours, field) == getattr(theirs, field), (name, field)
