"""The dtype refusals the engine declares, read back for the tests that must agree with them.

An op's ``OpSchema`` names the dtypes it turns away and the class it raises for them
(``kernel``: ``NotImplementedError``, the reference has no kernel; ``guard``: ``DtypeMismatch``,
a check on the input dtype), and ``SchemaGuard`` enforces it for every caller (LCD-1020,
LCD-1026).  ``test_engine_bool_refusal_schema.py`` pins the declared set, op by op.  A test of
anything else that meets a refused dtype -- a replay matrix, a shadow-allocation parity sweep, an
autocast eligibility table -- asks :func:`engine_refusal` instead of listing the refused
(op, dtype) pairs again, so the policy has one literal and every other file follows it.

The one exception to "the registry says" is :data:`UNREGISTERED`: the ops that refuse without
publishing a schema (``var`` builds its own forward, ``frac`` and ``atan2`` are composed).  They are declared
here, once, and the registry pin imports them.
"""

import re
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Final

import pytest

import lucid
from lucid._C import engine as _C_engine

_D: Final = _C_engine.Dtype

#: The class each kind raises.  Both are ``RuntimeError``s, and the reference's callers catch one
#: without the other, so a test holds the exact class.
KIND_CLASS: Final[dict[str, type[RuntimeError]]] = {
    "kernel": _C_engine.NotImplementedError,
    "guard": _C_engine.DtypeMismatch,
}

_BOOL_AND_INTS: Final = frozenset({_D.Bool, _D.I8, _D.I16, _D.I32, _D.I64})

#: ``op -> (kind, cast hint, refused dtypes)`` for the ops that refuse and that no
#: ``LUCID_REGISTER_OP`` publishes, so the registry does not list them: ``var`` builds its own
#: forward and is reached through ``std`` and ``var`` only, ``frac`` and ``atan2`` are composed and
#: ask ``check_schema_dtype`` of a schema of their own that is never registered.
UNREGISTERED: Final[dict[str, tuple[str, str, frozenset[_C_engine.Dtype]]]] = {
    "var": ("guard", "a floating dtype, e.g. x.float()", _BOOL_AND_INTS),
    "frac": ("kernel", "a floating dtype, e.g. x.float()", _BOOL_AND_INTS | {_D.C64, _D.C128}),
    "atan2": ("kernel", "a floating dtype, e.g. x.float()", frozenset({_D.C64, _D.C128})),
}


#: The public names that run another engine op, whose schema words their refusal
#: (``std`` runs ``var``, ``softmin`` runs ``softmax``, the hard activations are spelled
#: ``hard_sigmoid`` / ``hard_swish`` in the engine).
ENGINE_OP: Final[dict[str, str]] = {
    "std": "var",
    "softmin": "softmax",
    "hardsigmoid": "hard_sigmoid",
    "hardswish": "hard_swish",
}


@dataclass(frozen=True)
class Refusal:
    """What the engine says for one (op, dtype): the class and the message it raises."""

    op: str
    kind: str
    dtype: str
    hint: str

    @property
    def error(self) -> type[RuntimeError]:
        return KIND_CLASS[self.kind]

    @property
    def message(self) -> str:
        return f"{self.op} does not accept {self.dtype} — cast to {self.hint}"

    def raises(self) -> AbstractContextManager[pytest.ExceptionInfo[RuntimeError]]:
        """``pytest.raises`` for this refusal: the declared class, the message naming op and dtype."""
        return pytest.raises(self.error, match=re.escape(self.message))


def engine_refusal(op: str, dtype: lucid.dtype) -> Refusal | None:
    """The refusal the engine declares for ``op`` on ``dtype``, or ``None`` if it answers.

    ``op`` is the engine's name for the operation, the one its error message words, or a
    public name :data:`ENGINE_OP` maps to it.
    """
    op = ENGINE_OP.get(op, op)
    schema = _C_engine.op_lookup(op)
    if schema is not None:
        rule = schema.refusal_for(dtype._engine)
    else:
        declared = UNREGISTERED.get(op)
        rule = None if declared is None or dtype._engine not in declared[2] else declared[:2]
    if rule is None:
        return None
    return Refusal(op, rule[0], dtype._name, rule[1])
