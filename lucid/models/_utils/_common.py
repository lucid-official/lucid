"""Cross-task shared utilities used by multiple model families.

These helpers are task-agnostic and may be imported by any model
regardless of its output task (classification, detection, segmentation …).
"""

import math
import random
from collections.abc import Collection, Iterator, Mapping, Sequence, Sized
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, Literal, TypeIs, cast, get_args, get_origin, get_type_hints

import lucid
import lucid.nn as nn
import lucid.optim as optim
import lucid.nn.functional as F
from lucid.models._utils._published import _published_beside

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from lucid._tensor.tensor import Tensor


def apply_overrides[C: DataclassInstance](cfg: C, overrides: Mapping[str, object]) -> C:
    """Merge a factory's ``**overrides`` into its frozen default config.

    Every registered factory takes untyped ``**overrides`` and folds them
    into a frozen dataclass config.  This is the one place that merge
    happens, so no factory has to launder the keyword mapping's type.

    Parameters
    ----------
    cfg : dataclass instance
        The factory's default config.
    overrides : Mapping[str, object]
        Field replacements.  An unknown key raises ``TypeError`` from
        :func:`dataclasses.replace`.

    Returns
    -------
    dataclass instance
        ``cfg`` itself when ``overrides`` is empty, otherwise a new config
        of the same type with the fields replaced.

    Examples
    --------
    >>> from dataclasses import dataclass
    >>> from lucid.models._utils._common import apply_overrides
    >>> @dataclass(frozen=True)
    ... class Cfg:
    ...     width: int = 8
    >>> base = Cfg()
    >>> apply_overrides(base, {}) is base
    True
    >>> apply_overrides(base, {"width": 16})
    Cfg(width=16)
    """
    return replace(cfg, **overrides) if overrides else cfg


def check_stage_lengths(owner: str, *, count: int | None = None, **per_stage: Sized) -> None:
    """Refuse per-stage config tuples that disagree on the stage count.

    A builder walks these fields together, one entry per stage.  Checked in
    the config, a short or long tuple is named where it was written rather
    than surfacing as a ``zip`` length error, or a head built for a stage
    that never ran, inside the model.

    Some builders lay out a set number of stages (the four residual stages
    of a ResNet) and index each field directly; ``count`` names that number.
    Without it a short tuple was a bare ``IndexError`` mid-build, and a long
    one was silently truncated, or read at ``[-1]`` for the head width,
    which then disagreed with the last stage actually built.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    count : int, optional
        The number of stages the network builds.  ``None`` (default) asks
        only that the fields agree with one another.
    **per_stage : Sized
        Each per-stage field by its config name.

    Raises
    ------
    ValueError
        When the fields do not all have the same length, or, given
        ``count``, when any of them does not hold exactly ``count`` entries.

    Examples
    --------
    >>> from lucid.models._utils._common import check_stage_lengths
    >>> check_stage_lengths("Cfg", depths=(1, 1), dims=(8, 16))
    >>> check_stage_lengths("Cfg", depths=(1, 1), dims=(8, 16, 32))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: depths, dims hold one entry per stage and must be the same length; got depths=2, dims=3
    >>> check_stage_lengths("Cfg", count=2, depths=(1, 1, 1))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: depths hold one entry per stage and the network has 2 stages; got depths=3
    """
    lengths = {name: len(value) for name, value in per_stage.items()}
    if count is None:
        if len(set(lengths.values())) <= 1:
            return
        rule = "must be the same length"
    else:
        if all(n == count for n in lengths.values()):
            return
        rule = f"the network has {count} stages"
    got = ", ".join(f"{name}={n}" for name, n in lengths.items())
    raise ValueError(
        f"{owner}: {', '.join(lengths)} hold one entry per stage and {rule}; got {got}"
    )


type _Numbers = float | Sequence[_Numbers]
type _MaybeNumbers = _Numbers | None


def _is_nested(value: _MaybeNumbers) -> TypeIs[Sequence[_Numbers]]:
    """Whether ``value`` is a sequence to walk into, not a number.

    ``str`` and ``bytes`` are sequences of themselves, so walking one never
    ends; they stay leaves and the bound comparison refuses them as a
    ``TypeError``.
    """
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _leaves(path: str, value: _MaybeNumbers) -> Iterator[tuple[str, float]]:
    """Each number inside ``value`` with the index path that reaches it.

    ``None`` is an optional field left unset (``stem_width=None``,
    ``pad_token_id=None``): it holds no number, so it yields nothing.
    """
    if value is None:
        return
    if _is_nested(value):
        for i, item in enumerate(value):
            yield from _leaves(f"{path}[{i}]", item)
    else:
        yield path, value


def _check_bound(owner: str, fields: Mapping[str, _MaybeNumbers], *, strict: bool) -> None:
    """Refuse, by field name, any scalar or (nested) sequence entry below the bound.

    ``nan`` fails both comparisons, so it is refused as below the bound; ``inf``
    passes them, so it is refused on its own: a size, ratio or epsilon of
    infinity is no value any builder can use.
    """
    word = "positive" if strict else "non-negative"
    for name, value in fields.items():
        for where, entry in _leaves(name, value):
            if not (entry > 0 if strict else entry >= 0):
                raise ValueError(f"{owner}: {where} must be {word}, got {entry}")
            if entry == math.inf:
                raise ValueError(f"{owner}: {where} must be finite, got {entry}")


def check_input_sides(owner: object, x: Tensor, *, minimum: int = 1, multiple: int = 1) -> None:
    """Refuse spatial sides a model's down-sampling cannot take, by name.

    Parameters
    ----------
    owner : object
        The model, or its name, for the message.
    x : Tensor
        ``(B, C, *sides)``.  Only the sides are read.
    minimum : int, default=1
        The smallest side the stack can take.
    multiple : int, default=1
        Every side must be a multiple of this.

    Raises
    ------
    ValueError
        For a side below ``minimum`` or not a multiple of ``multiple``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import check_input_sides
    >>> check_input_sides("net", lucid.zeros(1, 3, 32, 48), minimum=16, multiple=8)
    """
    sides = [int(s) for s in x.shape[2:]]
    if all(side >= minimum and side % multiple == 0 for side in sides):
        return
    name = owner if isinstance(owner, str) else type(owner).__name__
    rules: list[str] = []
    if minimum > 1:
        rules.append(f"of at least {minimum} px")
    if multiple > 1:
        rules.append(f"that are multiples of {multiple}")
    raise ValueError(f"{name} takes sides {' and '.join(rules)}; got {'x'.join(map(str, sides))}")


def unet_batch_time(
    owner: object, sample: Tensor, t: Tensor, channel_mult: tuple[int, ...]
) -> Tensor:
    """Refuse sides a U-Net cannot halve, and give ``t`` one entry per sample.

    Parameters
    ----------
    owner : object
        The model, or its name, for the message.
    sample : Tensor
        ``(B, C, H, W)``.
    t : Tensor
        Diffusion time, a scalar or ``(B,)``.
    channel_mult : tuple of int
        One width multiplier per resolution; all but the first level halve.

    Returns
    -------
    Tensor
        ``t`` as ``(B,)``.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import unet_batch_time
    >>> x = lucid.zeros(2, 3, 8, 8)
    >>> unet_batch_time("net", x, lucid.tensor(3), (1, 2, 2)).shape
    (2,)
    """
    check_input_sides(owner, sample, multiple=1 << (len(channel_mult) - 1))
    if t.ndim == 0:
        return t.reshape((1,)).expand((int(sample.shape[0]),))
    return t


def check_positive(owner: str, **fields: _MaybeNumbers) -> None:
    """Refuse a size, count, or channel width that is zero or negative.

    A zero-width layer builds without complaint (``Linear(8, 0)``,
    ``Conv2d(0, 8, 3)``) and only fails, or quietly produces an empty head,
    far from the value that caused it; a negative one reaches the engine as
    an opaque ``InvalidArgument``.  Checking the config field here names it
    where it was written.  A sequence field (``hidden_sizes``) is checked
    entry by entry, a nested one (per-branch ``depths``) at every level and
    named by its path (``depths[0][1]``).

    A scale factor (``width_mult``, ``depth_mult``) is refused on policy, not
    because the build fails: at ``0`` it builds, since the builders floor the
    channel and block counts, but the requested scale is silently ignored.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **fields : float or nested Sequence[float] or None
        Each value that must be positive, by its config name.  ``None`` (an
        optional field left unset) is skipped.

    Raises
    ------
    ValueError
        On the first field (or sequence entry) that is not ``> 0``, or is
        infinite.  ``nan`` is refused as not positive.

    Examples
    --------
    >>> from lucid.models._utils._common import check_positive
    >>> check_positive("Cfg", num_classes=10, widths=(8, 16))
    >>> check_positive("Cfg", num_classes=10, widths=(8, 0))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: widths[1] must be positive, got 0
    """
    _check_bound(owner, fields, strict=True)


def check_non_negative(owner: str, **fields: _MaybeNumbers) -> None:
    """Refuse a size, count, or floor that is negative; zero is allowed.

    For a field where ``0`` means "none" (a floor of ``0`` channels is no
    floor), so only a negative value is meaningless.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **fields : float or nested Sequence[float] or None
        Each value that must be at least zero, by its config name.  ``None``
        (an optional field left unset) is skipped.

    Raises
    ------
    ValueError
        On the first field (or sequence entry) that is below ``0``, or is
        infinite.  ``nan`` is refused as negative.

    Examples
    --------
    >>> from lucid.models._utils._common import check_non_negative
    >>> check_non_negative("Cfg", floor=0)
    >>> check_non_negative("Cfg", floor=-1)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: floor must be non-negative, got -1
    """
    _check_bound(owner, fields, strict=False)


def check_dropout(owner: str, **rates: _MaybeNumbers) -> None:
    """Refuse a dropout, drop-path or drop-block rate outside ``[0, 1)``.

    One rule for every probability of *discarding* activations in the zoo.
    ``1`` is out because the inverted-dropout rescale ``1 / (1 - p)`` has no
    value there (the engine kernel refuses it too) and the layer would zero
    the whole signal; a negative rate or one above ``1`` is no probability.
    A model whose config let those through failed at build time with the
    layer's own error, or ran with a rate the layer silently clamped.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **rates : float or nested Sequence[float] or None
        Each rate by its config name (``dropout``, ``drop_path_rate``,
        ``classifier_dropout``).  ``None`` (an optional rate left unset) is
        skipped.

    Raises
    ------
    ValueError
        On the first rate that is not in ``[0, 1)`` (``nan`` included).

    Examples
    --------
    >>> from lucid.models._utils._common import check_dropout
    >>> check_dropout("Cfg", dropout=0.1, classifier_dropout=None)
    >>> check_dropout("Cfg", dropout=1.0)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: dropout must be in [0, 1), got 1.0
    """
    for name, value in rates.items():
        for where, entry in _leaves(name, value):
            if not 0.0 <= entry < 1.0:
                raise ValueError(f"{owner}: {where} must be in [0, 1), got {entry}")


def _check_interval(
    owner: str, fields: Mapping[str, _MaybeNumbers], *, closed: bool, text: str
) -> None:
    """Refuse, by field name, any entry of ``fields`` outside the unit interval.

    ``closed`` keeps both ends (``[0, 1]``); otherwise both are excluded
    (``(0, 1)``).  ``nan`` and the infinities fall outside either way.
    """
    for name, value in fields.items():
        for where, entry in _leaves(name, value):
            if not (0.0 <= entry <= 1.0 if closed else 0.0 < entry < 1.0):
                raise ValueError(f"{owner}: {where} must be in {text}, got {entry}")


def check_probability(owner: str, **fields: _MaybeNumbers) -> None:
    """Refuse a fraction, threshold, or decay that is not in ``[0, 1]``.

    For a value the model reads as a share of something or a probability:
    an IoU or score threshold, a positive-sample fraction, a mask ratio, a
    discount, an EMA momentum.  Both ends are legitimate (``0`` keeps
    nothing, ``1`` keeps everything).  A value outside, or ``nan``, builds a
    model whose sampler never selects a box, whose EMA diverges, or whose
    loss weights a negative share, and it is found only at train time.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **fields : float or nested Sequence[float] or None
        Each value that must lie in ``[0, 1]``, by its config name.  A
        sequence (an ``(start, end)`` pair) is checked entry by entry.
        ``None`` (an optional field left unset) is skipped.

    Raises
    ------
    ValueError
        On the first entry outside ``[0, 1]`` (``nan`` and ``inf`` included).

    Examples
    --------
    >>> from lucid.models._utils._common import check_probability
    >>> check_probability("Cfg", iou_thresh=0.5, ema=(0.99, 1.0), unset=None)
    >>> check_probability("Cfg", iou_thresh=1.5)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: iou_thresh must be in [0, 1], got 1.5
    """
    _check_interval(owner, fields, closed=True, text="[0, 1]")


def check_open_probability(owner: str, **fields: _MaybeNumbers) -> None:
    """Refuse a probability whose end points make the model undefined: not in ``(0, 1)``.

    For a value that is passed through a logit or a log-odds, where ``0``
    and ``1`` map to ``-inf`` and ``+inf`` (a focal-loss prior
    ``-log((1 - p) / p)``).

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **fields : float or nested Sequence[float] or None
        Each value that must lie strictly inside ``(0, 1)``, by its config
        name.  ``None`` is skipped.

    Raises
    ------
    ValueError
        On the first entry that is not strictly between ``0`` and ``1``.

    Examples
    --------
    >>> from lucid.models._utils._common import check_open_probability
    >>> check_open_probability("Cfg", prior_prob=0.01)
    >>> check_open_probability("Cfg", prior_prob=0.0)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: prior_prob must be in (0, 1), got 0.0
    """
    _check_interval(owner, fields, closed=False, text="(0, 1)")


def check_finite(owner: str, **fields: _MaybeNumbers) -> None:
    """Refuse a real-valued field that is ``nan`` or infinite.

    For a field with no range of its own (a mean, a log-scale, an offset) where
    any real number is a legitimate setting, so the only values to refuse are
    the two that are not numbers a builder can use.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **fields : float or nested Sequence[float] or None
        Each value that may be any finite real, by its config name.  ``None``
        is skipped.

    Raises
    ------
    ValueError
        On the first entry that is ``nan``, ``inf`` or ``-inf``.

    Examples
    --------
    >>> from lucid.models._utils._common import check_finite
    >>> check_finite("Cfg", mean=-0.4)
    >>> check_finite("Cfg", mean=float("nan"))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: mean must be finite, got nan
    """
    for name, value in fields.items():
        for where, entry in _leaves(name, value):
            if not -math.inf < entry < math.inf:
                raise ValueError(f"{owner}: {where} must be finite, got {entry}")


class TokenIdRangeError(ValueError):
    """A special-token id outside the vocabulary it indexes.

    A :class:`ValueError`, so a caller that only wants the refusal is unchanged; one
    that can act on it (``resize_token_embeddings`` tells the caller which ids to
    move) reads :attr:`fields`.

    Parameters
    ----------
    message : str
        What :func:`check_token_ids` refused.
    fields : tuple[str, ...]
        The config names of every id that is out of range.
    """

    def __init__(self, message: str, fields: tuple[str, ...]) -> None:
        super().__init__(message)
        self.fields = fields


def check_token_ids(
    owner: str, vocab_size: int, *, from_end: Collection[str] = (), **ids: _Numbers | None
) -> None:
    """Refuse a special-token id that is not a row of the vocabulary.

    ``pad``, ``bos``, ``eos`` and ``decoder_start`` ids are looked up in an
    embedding, compared with sampled ids, or written into a generated
    sequence.  One outside ``[0, vocab_size)`` fails only at that lookup
    (on Metal an out-of-range row reads ``nan``), or never matches and so
    never stops a generation.  Checked here, it is refused where it was
    written.

    A negative id is legal where the model passes it to
    ``Embedding(padding_idx=...)``, which counts a negative index from the
    end of the table; those fields are named in ``from_end`` and held to
    ``[-vocab_size, vocab_size)`` instead.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    vocab_size : int
        The number of rows the ids index.  It is validated by the caller
        (``check_positive``); a non-positive value leaves every id out of
        range here.
    from_end : Collection[str], optional
        The id fields that may count from the end of the vocabulary.
    **ids : int, tuple of int or None
        Each id (or several) by its config name; ``None`` (no such token) is skipped.

    Raises
    ------
    TokenIdRangeError
        A :class:`ValueError` naming every id outside its range, so one fix can
        move them all.
    Examples
    --------
    >>> from lucid.models._utils._common import check_token_ids
    >>> check_token_ids("Cfg", 100, eos_token_id=99, pad_token_id=-1, from_end=("pad_token_id",))
    >>> check_token_ids("Cfg", 100, eos_token_id=100)
    Traceback (most recent call last):
        ...
    lucid.models._utils._common.TokenIdRangeError: Cfg: eos_token_id must be a token id in [0, 100), got 100
    >>> check_token_ids("Cfg", 10, bos_token_id=10, eos_token_id=12)
    Traceback (most recent call last):
        ...
    lucid.models._utils._common.TokenIdRangeError: Cfg: bos_token_id must be a token id in [0, 10), got 10; eos_token_id must be a token id in [0, 10), got 12
    """
    refused: dict[str, str] = {}
    for name, value in ids.items():
        low = -vocab_size if name in from_end else 0
        if not all(low <= i < vocab_size for _, i in _leaves(name, value)):
            refused[name] = f"{name} must be a token id in [{low}, {vocab_size}), got {value}"
    if refused:
        raise TokenIdRangeError(f"{owner}: " + "; ".join(refused.values()), tuple(refused))


def check_divisible(owner: str, name: str, value: int, by_name: str, by: int) -> None:
    """Refuse a width that does not split evenly across heads, groups, or patches.

    Attention reshapes ``dim`` into ``num_heads`` equal slices and a patch
    embedding tiles the image, so a remainder is a reshape error (or a
    silently cropped border) at the first forward rather than at build.

    Both sides must be positive.  ``value % 0`` is a raw ``ZeroDivisionError``
    and ``value % -1 == 0`` accepts anything, so a divisor that is not a size
    is refused here by name, whether or not the caller remembered to check it
    first; a width of ``0`` or below is no width to split.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    name : str
        The dividend's label, as a config field or a derived width.
    value : int
        The dividend's size.
    by_name : str
        The divisor's label.
    by : int
        The divisor's size.

    Raises
    ------
    ValueError
        When ``value`` or ``by`` is not positive, or ``value`` is not a
        multiple of ``by``.

    Examples
    --------
    >>> from lucid.models._utils._common import check_divisible
    >>> check_divisible("Cfg", "dim", 64, "num_heads", 8)
    >>> check_divisible("Cfg", "dim", 30, "num_heads", 4)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: dim (30) must be divisible by num_heads (4)
    >>> check_divisible("Cfg", "dim", 64, "num_heads", 0)
    Traceback (most recent call last):
        ...
    ValueError: Cfg: num_heads must be positive, got 0
    """
    check_positive(owner, **{by_name: by, name: value})
    if value % by != 0:
        raise ValueError(f"{owner}: {name} ({value}) must be divisible by {by_name} ({by})")


def check_stage_divisible(
    owner: str, name: str, values: Sequence[int], by_name: str, divisors: Sequence[int]
) -> None:
    """Refuse a per-stage width that does not split across its stage's heads.

    The per-stage form of :func:`check_divisible`: ``values[i]`` must be a
    multiple of ``divisors[i]`` for every stage.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    name : str
        The widths' config field.
    values : Sequence[int]
        One width per stage.
    by_name : str
        The divisors' config field.
    divisors : Sequence[int]
        One divisor per stage.  The two sequences must be the same length
        (see :func:`check_stage_lengths`).

    Raises
    ------
    ValueError
        On the first stage whose width or divisor is not positive, or whose
        width is not a multiple of its divisor.

    Examples
    --------
    >>> from lucid.models._utils._common import check_stage_divisible
    >>> check_stage_divisible("Cfg", "dims", (8, 16), "num_heads", (2, 4))
    >>> check_stage_divisible("Cfg", "dims", (8, 16), "num_heads", (2, 3))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: dims[1] (16) must be divisible by num_heads[1] (3)
    """
    for i, (value, by) in enumerate(zip(values, divisors, strict=True)):
        check_divisible(owner, f"{name}[{i}]", value, f"{by_name}[{i}]", by)


def check_residual_layers(owner: str, **layers: Sequence[int]) -> None:
    """Refuse a per-stage block count that is not four stages of at least one block.

    ResNet, ResNeXt, ResNeSt, SE-ResNet, SK-ResNet and the R-CNN / DETR /
    MaskFormer backbones all build exactly four residual stages and index
    ``[0..3]``.  A stage always emits its first block, so a ``0`` (or
    negative) entry is not an empty stage: it builds one block and the
    requested depth is silently ignored.  Every entry is therefore at least 1.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    **layers : Sequence[int]
        Each block-count field by its config name (``layers``,
        ``backbone_layers``).

    Raises
    ------
    ValueError
        When a field does not hold four entries, or an entry is not
        positive.

    Examples
    --------
    >>> from lucid.models._utils._common import check_residual_layers
    >>> check_residual_layers("Cfg", layers=(3, 4, 6, 3))
    >>> check_residual_layers("Cfg", layers=(3, 4, 6))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: layers hold one entry per stage and the network has 4 stages; got layers=3
    >>> check_residual_layers("Cfg", backbone_layers=(0, 1, 1, 1))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: backbone_layers[0] must be positive, got 0
    """
    check_stage_lengths(owner, count=4, **layers)
    check_positive(owner, **layers)


def check_choice(owner: str, name: str, value: object, choices: Sequence[object]) -> None:
    """Refuse a mode field whose value is not one the builder branches on.

    Builders pick between a few layouts with ``if cfg.x == "a" ... else``,
    so a misspelt value (``variant="smal"``) silently selects the ``else``
    layout instead of failing.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    name : str
        The field being checked.
    value : object
        Its value.
    choices : Sequence[object]
        The accepted values.  Derive them from the single place the builder
        reads them from (a ``Literal`` alias, a lookup table's keys) rather
        than restating them.

    Raises
    ------
    ValueError
        When ``value`` is not in ``choices``.

    Examples
    --------
    >>> from lucid.models._utils._common import check_choice
    >>> check_choice("Cfg", "variant", "large", ("large", "small"))
    >>> check_choice("Cfg", "variant", "smal", ("large", "small"))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: variant must be one of ('large', 'small'), got 'smal'
    """
    if value not in choices:
        raise ValueError(f"{owner}: {name} must be one of {tuple(choices)}, got {value!r}")


@cache
def declared_choices(config_class: type, name: str) -> tuple[str, ...]:
    """The strings the ``Literal`` annotation of ``config_class.name`` lists.

    A family that accepts fewer values than its base declares redeclares the field with a
    narrower ``Literal`` (``act_fn: SiLUActivation``), and the base class's one check reads
    the set from the concrete class: the annotation a reader and a type checker see is then
    the set the config enforces, and no family restates it in a ``check_choice`` of its own.

    Parameters
    ----------
    config_class : type
        The concrete config class, so a subclass's redeclaration wins over its base.
    name : str
        The field.

    Returns
    -------
    tuple[str, ...]
        The listed values, in declaration order.

    Raises
    ------
    TypeError
        If the field is not annotated with a ``Literal`` of strings — a plain ``str`` lists
        nothing to check against, so that is a bug in the config, not a value to refuse.

    Examples
    --------
    >>> from dataclasses import dataclass
    >>> from typing import Literal
    >>> @dataclass
    ... class Cfg:
    ...     mode: Literal["a", "b"] = "a"
    >>> declared_choices(Cfg, "mode")
    ('a', 'b')
    """
    hint = get_type_hints(config_class)[name]
    values = get_args(hint)
    if get_origin(hint) is not Literal or not all(isinstance(v, str) for v in values):
        raise TypeError(f"{config_class.__name__}.{name} must be annotated with a Literal of str")
    return tuple(str(v) for v in values)


def check_each_choice(
    owner: str, name: str, values: Sequence[object], choices: Sequence[object]
) -> None:
    """Refuse a per-stage mode tuple with an entry that is not an accepted value.

    The element-wise form of :func:`check_choice`, for a tuple holding one
    mode per stage (CSPNet's ``block_type``): the builder reads
    ``cfg.block_type[i]`` with the same ``if x == "a" ... else``, so a typo in
    one entry quietly builds that stage as the other layout.  The entry is
    named by its index.

    Parameters
    ----------
    owner : str
        The config class, named in the message.
    name : str
        The tuple field being checked.
    values : Sequence[object]
        Its entries, one per stage.
    choices : Sequence[object]
        The accepted values for every entry; derive them as for
        :func:`check_choice`.

    Raises
    ------
    ValueError
        On the first entry of ``values`` that is not in ``choices``.

    Examples
    --------
    >>> from lucid.models._utils._common import check_each_choice
    >>> check_each_choice("Cfg", "block_type", ("bottle", "dark"), ("bottle", "dark"))
    >>> check_each_choice("Cfg", "block_type", ("bottle", "darkk"), ("bottle", "dark"))
    Traceback (most recent call last):
        ...
    ValueError: Cfg: block_type[1] must be one of ('bottle', 'dark'), got 'darkk'
    """
    for i, value in enumerate(values):
        check_choice(owner, f"{name}[{i}]", value, choices)


def make_divisible(v: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round ``v`` to the nearest multiple of ``divisor``.

    The result is at least ``min_value`` (falls back to ``divisor`` when
    *None*).  The 0.9 × v guard prevents the value from being rounded
    down excessively — if the adjusted value is more than 10 % below ``v``
    an extra ``divisor`` is added.

    This is the canonical implementation used by MobileNet, EfficientNet,
    SE-ResNet, SK-ResNet, ResNeSt and any other family that needs channel
    counts aligned to a power-of-two-friendly grid.

    Parameters
    ----------
    v : float
        Raw (possibly non-integer) channel count to round.
    divisor : int, optional
        Alignment granularity.  Default ``8``.
    min_value : int, optional
        Hard lower bound on the result.  When ``None`` (default), falls
        back to ``divisor``.

    Returns
    -------
    int
        Channel count rounded to a multiple of ``divisor``, never below
        ``min_value`` / ``divisor``.

    Examples
    --------
    >>> from lucid.models._utils._common import make_divisible
    >>> make_divisible(33, divisor=8)
    32
    >>> make_divisible(35, divisor=8)
    32
    >>> make_divisible(3, divisor=8, min_value=8)
    8
    """
    min_val: int = min_value if min_value is not None else divisor
    new_v = max(min_val, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def transform_input_imagenet_to_tf(x: Tensor) -> Tensor:
    r"""Re-normalise ImageNet-standardised input into the ``(x-0.5)/0.5`` range.

    The Inception-v3 and GoogLeNet ImageNet checkpoints are ports of the
    original TensorFlow weights, which were trained on inputs scaled to
    :math:`[-1, 1]`.  Callers, however, feed ImageNet-standardised images —
    that is what the families' bundled preprocessing presets emit — so the
    channel statistics have to be converted inside the model:

    .. math::

        x'_c = x_c \cdot \frac{\sigma_c}{0.5} + \frac{\mu_c - 0.5}{0.5}

    with the usual ImageNet :math:`\mu = (0.485, 0.456, 0.406)` and
    :math:`\sigma = (0.229, 0.224, 0.225)`.  Skipping it leaves every channel
    off by a factor of ~2.2 in scale plus an offset, a large distribution
    shift for a BatchNorm network and a silent drop in top-1.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import (
    ...     transform_input_imagenet_to_tf,
    ... )
    >>> transform_input_imagenet_to_tf(lucid.zeros(1, 3, 4, 4)).shape
    (1, 3, 4, 4)

    Same shape, different normalisation: weights converted from a
    TensorFlow checkpoint expect inputs in [-1, 1] rather than the
    ImageNet mean and standard deviation the rest of the zoo uses.
    """
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    chans = [x[:, c : c + 1] * (std[c] / 0.5) + ((mean[c] - 0.5) / 0.5) for c in range(3)]
    return lucid.cat(chans, dim=1)


def init_cnn_fan_out(model: nn.Module, *, linear_std: float | None = None) -> None:
    r"""Reference CNN initialisation: He/MSRA fan-out convs, unit BN, small FC.

    ``kaiming_normal_(mode="fan_out", nonlinearity="relu")`` on every
    convolution, ones/zeros on every norm layer, and — when ``linear_std`` is
    given — ``N(0, linear_std²)`` with zero bias on every ``Linear`` (the
    MobileNet convention; leave it *None* to keep the framework default for
    fully-connected layers).

    Lucid's own ``Conv2d.reset_parameters`` falls back to
    ``kaiming_uniform(a=sqrt(5))``, which is a *different distribution with a
    different gain* — it is the generic framework default, not the one the
    ResNet/VGG/MobileNet line of papers trains with.  Starting from it changes
    the early-training trajectory of any from-scratch run.

    Parameters
    ----------
    model : nn.Module
        Module to initialise in place.  Every submodule is visited.
    linear_std : float or None, optional, keyword-only, default=None
        Standard deviation for ``Linear`` weights.  ``None`` leaves fully
        connected layers at the framework default; pass a value (0.01 in
        MobileNet) to draw them from ``N(0, linear_std^2)`` with zero bias.

    Returns
    -------
    None
        ``model`` is modified in place.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.models._utils._common import init_cnn_fan_out
    >>> layer = nn.Linear(4, 4)
    >>> init_cnn_fan_out(layer) is None
    True

    Rewrites the module's parameters where they sit and returns nothing,
    so it is called for its effect rather than assigned.
    """
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear) and linear_std is not None:
            nn.init.normal_(m.weight, mean=0.0, std=linear_std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def zero_init_last_bn(model: nn.Module, block_types: tuple[type, ...], attr: str = "bn3") -> None:
    r"""Zero the final BatchNorm gamma of every residual block.

    "Zero-initialize the last BN in each residual branch, so the block starts
    as an identity" (He et al., *Bag of Tricks*, and the reference ResNet's
    ``zero_init_residual``).  Improves early-training stability and is what the
    ``zero_init_residual`` config flag is supposed to switch on.

    Parameters
    ----------
    model : nn.Module
        Module to initialise in place.
    block_types : tuple of type
        Residual-block classes to match; a submodule is treated as a block
        when it is an instance of any of them.
    attr : str, optional, default="bn3"
        Attribute name of the block's final normalisation layer.  Blocks
        that do not carry it, or whose layer has no weight, are skipped.

    Returns
    -------
    None
        ``model`` is modified in place.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.models._utils._common import zero_init_last_bn
    >>> zero_init_last_bn(nn.Linear(4, 4), ()) is None
    True

    Zeroing the last norm of each residual block makes the block start
    as the identity, so a deep network begins as a shallow one and grows
    into its depth instead of fighting it.
    """
    for m in model.modules():
        if isinstance(m, block_types):
            bn = getattr(m, attr, None)
            if bn is not None and getattr(bn, "weight", None) is not None:
                nn.init.zeros_(bn.weight)


def init_transformer_trunc_normal(
    model: nn.Module, std: float = 0.02, *, init_tokens: bool = True, zero_head: str | None = None
) -> None:
    r"""Reference ViT-lineage initialisation: ``trunc_normal_(std)`` + zero bias.

    Every ``Linear`` (and ``Conv2d`` acting as a patch embedding) is drawn from
    a truncated normal at ``std``, biases are zeroed, and LayerNorms are left at
    unit weight / zero bias.  ViT, Swin, ConvNeXt, CvT, PVT, InceptionNeXt,
    EfficientFormer and MaxViT all specify this; without it they start from
    Lucid's generic ``kaiming_uniform(a=sqrt(5))``, whose scale is far larger
    and which the papers' LR schedules are not tuned for.

    Parameters
    ----------
    model : nn.Module
        Module to initialise in place.
    std : float, optional, default=0.02
        Standard deviation of the truncated normal.
    init_tokens : bool, optional, keyword-only, default=True
        Also draw bare ``Parameter`` tokens — class tokens, positional
        tables, distillation tokens — from the same distribution.  They are
        not owned by any layer, so the framework default never touches them
        and they would otherwise start at exact zeros.
    zero_head : str or None, optional, keyword-only, default=None
        Attribute name of a classification head to zero after
        initialisation, matching the papers' fine-tuning recipe.  ``None``
        leaves every head at its drawn value.

    Returns
    -------
    None
        ``model`` is modified in place.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.models._utils._common import (
    ...     init_transformer_trunc_normal,
    ... )
    >>> init_transformer_trunc_normal(nn.Linear(4, 4)) is None
    True

    Truncated rather than plain normal: the tail of an untruncated draw
    puts a few weights far enough out to dominate the first steps, which
    a transformer's residual path then carries all the way up.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    if init_tokens:
        # Class tokens and positional tables are bare Parameters, so the module
        # sweep above never reaches them.  Left at exact zeros (a common
        # oversight) a CLS token carries no signal to break symmetry with, and
        # every reference draws these from the same truncated normal.
        marks = ("cls_token", "class_token", "pos_embed", "position_embed", "dist_token")
        for name, prm in model.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if any(mk in leaf for mk in marks):
                nn.init.trunc_normal_(prm, std=std)

    if zero_head is not None:
        # ViT and its descendants zero the classification head so training
        # starts from a uniform posterior.
        for name, prm in model.named_parameters():
            if name.startswith(zero_head):
                nn.init.zeros_(prm)


def reject_unavailable_pretrained(factory_name: str, *, alternative: str = "") -> None:
    """Refuse ``pretrained=True`` where no weights exist for that factory.

    ``PretrainedModel.from_pretrained`` resolves a registered name by calling
    ``factory(pretrained=True)`` and returns whatever comes back — it never
    checks that weights were actually loaded.  A factory that accepts the flag
    and ignores it therefore hands back a randomly initialised model that the
    caller believes is pretrained, which is a worse failure than refusing:
    it is silent, and it surfaces as mysteriously poor accuracy rather than
    as an error.

    Parameters
    ----------
    factory_name : str
        Name used in the message, so the caller knows which call to change.
    alternative : str, optional
        A sibling factory that *does* publish weights, mentioned in the
        message when given.

    Examples
    --------
    >>> from lucid.models._utils._common import reject_unavailable_pretrained
    >>> reject_unavailable_pretrained("foo_backbone", alternative="foo_cls")
    Traceback (most recent call last):
        ...
    NotImplementedError: No pretrained weights are published for ``foo_backbone``; ``foo_backbone(pretrained=True)`` cannot be honoured.  Use ``foo_cls`` for the checkpointed variant.

    A registered factory's message also lists what its family does publish.

    Refusing beats handing back a randomly initialised model that claims
    to be pretrained, and naming the alternative saves the caller from
    guessing which entry does have weights.
    """
    hint = f"  Use ``{alternative}`` for the checkpointed variant." if alternative else ""
    raise NotImplementedError(
        f"No pretrained weights are published for ``{factory_name}``; "
        f"``{factory_name}(pretrained=True)`` cannot be honoured.{hint}"
        f"{_published_beside(factory_name)}"
    )


def update_averages(live: nn.Module, averages: Sequence[tuple[nn.Module, float]]) -> None:
    r"""Move each weight average one step toward the live network.

    :math:`\bar\theta \leftarrow d\,\bar\theta + (1 - d)\,\theta` for every
    ``(average, d)``, over parameters, under ``no_grad``.  An EMA teacher, a
    target encoder and a slow critic are all this update; this is the one
    place the zoo pairs an average's tensors with the live ones.

    Paired by name, not by position: a position holds only while no edit to
    either tree has moved it, and deleting a child and assigning it back
    moves it to the end of its registry — where two neighbours agree in
    shape, a positional pairing averages one into the other without an
    error.  Every average is written before one batched evaluation: the
    writes are lazy on Metal, an unread average would chain each step onto
    the last, and one evaluation per tensor costs a sync per tensor.

    Parameters
    ----------
    live : Module
        The network the optimiser trains.
    averages : sequence of (Module, float)
        Each average, with the weight ``d`` kept on its old value.

    Raises
    ------
    RuntimeError
        When an average's parameter names or shapes differ from the live
        network's, before anything is written.
    """
    sources = dict(live.named_parameters())
    pairs: list[tuple[Tensor, Tensor, float]] = []
    for average, decay in averages:
        targets = dict(average.named_parameters())
        if targets.keys() != sources.keys():
            missing = sorted(sources.keys() - targets.keys())
            extra = sorted(targets.keys() - sources.keys())
            raise RuntimeError(
                "a weight average must hold the live network's parameters by "
                f"name; missing from the average: {missing}, not in the live "
                f"network: {extra}"
            )
        for name, target in targets.items():
            if tuple(target.shape) != tuple(sources[name].shape):
                raise RuntimeError(
                    f"weight average {name!r} has shape {tuple(target.shape)}, "
                    f"the live parameter {tuple(sources[name].shape)}"
                )
            pairs.append((target, sources[name], decay))
    with lucid.no_grad():
        for slow, fast, keep in pairs:
            # `slow[:] = ...`, not `slow.data[:] = ...`: the latter writes
            # to a copy and silently does nothing.
            slow[:] = keep * slow + (1.0 - keep) * fast
    lucid.eval(*(slow for slow, _, _ in pairs))


# ── host reads ───────────────────────────────────────────────────────────────
#
# A model loop that decides something on the host (a score threshold, a
# timestep, a pyramid level) reads the tensor back *once* through these, never
# one element at a time: on Metal every ``t[i].item()`` is a device sync.


def _host_numbers(values: Tensor) -> list[int | float]:
    """Every element of ``values``, flattened, in one host transfer."""
    flat = values.reshape(-1).tolist()
    out: list[int | float] = []
    for value in flat if isinstance(flat, list) else [flat]:
        if not isinstance(value, (int, float)):
            raise TypeError(f"a {type(value).__name__} element is not a number")
        out.append(value)
    return out


def host_floats(values: Tensor) -> list[float]:
    """Every element of ``values``, flattened, in one host transfer.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import host_floats
    >>> host_floats(lucid.tensor([[0.5, 1.0], [2.0, 4.0]]))
    [0.5, 1.0, 2.0, 4.0]

    The values are the tensor's own, widened to Python floats exactly as
    ``float(t[i].item())`` would widen them.
    """
    return [float(value) for value in _host_numbers(values)]


def host_ints(values: Tensor) -> list[int]:
    """Every element of ``values``, flattened, as Python ints in one transfer.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import host_ints
    >>> host_ints(lucid.tensor([999, 499, 0]))
    [999, 499, 0]

    An integer tensor keeps every bit; a float one truncates toward zero, as
    ``int(t[i].item())`` does.
    """
    return [int(value) for value in _host_numbers(values)]


def host_rows(matrix: Tensor) -> list[list[float]]:
    """The rows of a 2-D ``matrix`` as Python floats, in one host transfer.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import host_rows
    >>> host_rows(lucid.tensor([[0.25, 0.75], [1.0, 0.0]]))
    [[0.25, 0.75], [1.0, 0.0]]

    Detection heads threshold every class column of the same score matrix;
    reading the rows once serves all of them.
    """
    if matrix.ndim != 2:
        raise ValueError(f"host_rows: expected a 2-D matrix, got {matrix.ndim}-D")
    count, width = int(matrix.shape[0]), int(matrix.shape[1])
    flat = host_floats(matrix)
    return [flat[row * width : (row + 1) * width] for row in range(count)]


def host_random() -> random.Random:
    """A host-side random stream seeded by one draw from Lucid's generator.

    Mask samplers make many small scalar draws, and how many depends on the
    draws themselves.  Drawing each from Lucid reads a tensor back per
    scalar — a sync when the default device is Metal.  One 63-bit draw on
    the CPU seeds a :class:`random.Random` instead, so
    :func:`lucid.manual_seed` still fixes every mask.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import host_random
    >>> _ = lucid.manual_seed(0)
    >>> first = host_random().random()
    >>> _ = lucid.manual_seed(0)
    >>> host_random().random() == first
    True
    """
    seed = lucid.randint(0, (1 << 63) - 1, (1,), device="cpu")
    return random.Random(int(seed.item()))


def truncated_svd_linear(layer: nn.Linear, rank: int) -> nn.Sequential:
    r"""Factorise a trained ``Linear`` into two smaller ones (Fast R-CNN §3.1).

    A layer :math:`W \in \mathbb{R}^{u \times v}` is replaced by its rank-``t``
    truncated SVD, :math:`W \approx U_t \Sigma_t V_t^{\top}`, split across two
    layers: the first applies :math:`\Sigma_t V_t^{\top}` with no bias, the
    second applies :math:`U_t` and carries the original bias.  Parameter
    count goes from :math:`uv` to :math:`t(u + v)`, so any
    :math:`t < uv / (u + v)` is a saving.

    §3.1 uses this on ``fc6``/``fc7`` to cut detection time — for a detector
    that spends most of its forward pass in the per-RoI fully-connected
    layers, "compressing them with truncated SVD reduces detection time by
    more than 30% with only a small drop in mAP".

    This is a **post-training** transformation: it approximates weights that
    already exist and is not something to train through.  It also changes
    the parameter layout, so the result no longer accepts the original
    checkpoint.

    Args:
        layer: A trained :class:`~lucid.nn.Linear`.
        rank:  ``t``.  Must lie in ``[1, min(u, v)]``; the upper end
            reproduces the layer exactly and saves nothing.

    Returns:
        A :class:`~lucid.nn.Sequential` of two ``Linear`` layers computing
        the same function up to the truncation error.

    Raises:
        ValueError: If ``rank`` is outside the representable range, since a
            silently clamped rank would return a layer that is either
            unexpectedly exact or unexpectedly degenerate.

    Examples
    --------
    >>> import lucid.nn as nn
    >>> from lucid.models._utils._common import truncated_svd_linear
    >>> compressed = truncated_svd_linear(nn.Linear(64, 32), rank=8)
    >>> len(compressed)
    2
    """
    out_features = int(layer.weight.shape[0])
    in_features = int(layer.weight.shape[1])
    limit = min(out_features, in_features)
    if not 1 <= rank <= limit:
        raise ValueError(
            f"rank must lie in [1, {limit}] for a {out_features}x{in_features} "
            f"layer; got {rank}.  Above {limit} the factorisation has no more "
            "singular values to keep, and the compression would silently be "
            "an exact copy."
        )

    with lucid.no_grad():
        u, s, vh = lucid.linalg.svd(layer.weight, full_matrices=False)

    first = nn.Linear(in_features, rank, bias=False)
    second = nn.Linear(rank, out_features, bias=layer.bias is not None)
    with lucid.no_grad():
        # Sigma folds into the first factor, so the second is a plain
        # projection and the bias stays where it was.
        first.weight[:] = vh[:rank] * s[:rank].reshape(-1, 1)
        second.weight[:] = u[:, :rank]
        if layer.bias is not None and second.bias is not None:
            second.bias[:] = layer.bias

    return nn.Sequential(first, second)


def fit_linear_svm(
    features: Tensor, labels: Tensor, *, c: float = 1e-3, steps: int = 200, lr: float = 0.01
) -> tuple[Tensor, Tensor]:
    r"""Fit one binary linear SVM by minimising hinge loss with L2.

    Solves

    .. math::

        \min_{w, b}\;\; \tfrac{1}{2}\lVert w \rVert^2
        + C \sum_i \max(0,\, 1 - y_i (w^{\top} x_i + b))

    by gradient descent.  R-CNN §2.3 trains one of these per class on
    features cached from a frozen network, taking positives from
    ground-truth boxes only and negatives from proposals below IoU 0.3.

    This is the optimisation, not the pipeline.  The paper's accuracy comes
    substantially from **hard negative mining** — repeatedly rescoring the
    negative pool and refitting on the highest-scoring mistakes — which
    needs the dataset, not just one feature matrix.  A caller reproducing
    R-CNN drives that loop and calls this at each round.

    Args:
        features: ``(N, D)`` feature matrix, one row per example.
        labels:   ``(N,)`` with ``+1`` for positives and ``-1`` for
            negatives.  Zeros are rejected rather than silently treated as
            negatives.
        c:        Penalty on the hinge term, the ``C`` above.
        steps:    Gradient steps.
        lr:       Learning rate.

    Returns:
        ``(w, b)`` — ``w`` of shape ``(D,)`` and ``b`` a scalar tensor.
        Score a new feature with ``x @ w + b``; positive means the class.

    Raises:
        ValueError: If ``labels`` holds anything other than +1 / -1, or if
            it contains only one sign — a single-class fit has no margin to
            maximise and would return an arbitrary separator.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import fit_linear_svm
    >>> x = lucid.tensor([[2.0, 0.0], [-2.0, 0.0]])
    >>> w, b = fit_linear_svm(x, lucid.tensor([1.0, -1.0]))
    >>> w.shape                       # one weight per feature, not a matrix
    (2,)
    >>> margins = (x * w).sum(dim=-1) + b
    >>> bool(margins.tolist()[0] > 0), bool(margins.tolist()[1] < 0)
    (True, True)
    """
    values = cast(list[float], labels.reshape(-1).tolist())
    if any(v not in (1.0, -1.0) for v in values):
        raise ValueError(
            "fit_linear_svm expects labels of exactly +1 and -1; got values "
            f"{sorted(set(values))[:5]}.  Zero-or-one labels are a common "
            "mix-up and would train against the wrong margin."
        )
    if len(set(values)) < 2:
        raise ValueError(
            "fit_linear_svm needs both positive and negative examples; the "
            f"labels are all {values[0]:+.0f}.  With one class there is no "
            "margin to maximise and the returned separator would be arbitrary."
        )

    d = int(features.shape[1])
    dev = features.device.type
    # Kept 2-D internally because ``matmul`` requires it; the caller gets the
    # flat ``(D,)`` vector they would write ``x @ w`` with.
    w = nn.Parameter(lucid.zeros(d, 1, device=dev))
    b = nn.Parameter(lucid.zeros(1, device=dev))
    opt = optim.SGD([w, b], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        scores = (features @ w).reshape(-1) + b
        hinge = F.relu(1.0 - labels * scores).sum()
        loss = 0.5 * (w * w).sum() + c * hinge
        loss.backward()
        opt.step()

    return w.detach().reshape(-1), b.detach().reshape(())


def mine_hard_negatives(
    positives: Tensor,
    negative_pool: Tensor,
    *,
    rounds: int = 5,
    keep_per_round: int = 1000,
    c: float = 1e-3,
    steps: int = 200,
    lr: float = 0.01,
) -> tuple[Tensor, Tensor, list[int]]:
    r"""Train one linear SVM by R-CNN's hard-negative mining loop (§2.3).

    Fitting on a random slice of the negatives wastes the budget: almost
    every background window is trivially separable, so the margin is set by
    a handful of near-misses that a random sample is unlikely to contain.
    The paper's answer is to keep the mistakes — score the whole negative
    pool with the current SVM, keep the highest-scoring (most wrong) ones,
    refit, repeat.  The working set only grows, so each round's separator is
    at least as constrained as the last.

    Args:
        positives:     ``(P, D)`` positive features.  R-CNN takes these from
            ground-truth boxes only, not from high-IoU proposals.
        negative_pool: ``(N, D)`` candidate negatives — proposals below the
            paper's IoU 0.3.
        rounds:        Mining iterations.
        keep_per_round: How many of the worst-scoring negatives to add each
            round.
        c:             Hinge penalty, forwarded to :func:`fit_linear_svm`.
        steps:         Gradient steps per refit.
        lr:            Learning rate per refit.

    Returns:
        ``(w, b, history)`` — the final separator and the working-set size
        after each round, which is the cheapest way to see the loop
        converge: it stops growing once no new negative scores above the
        margin.

    Raises:
        ValueError: If either set is empty.  A one-class fit has no margin,
            and returning an arbitrary separator would look like success.

    Notes:
        This is the optimisation loop over *cached* features.  Extracting
        them from a frozen network, and doing so over a whole dataset, is
        the caller's pipeline — the paper's stage 2 runs offline for exactly
        that reason.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models._utils._common import mine_hard_negatives
    >>> pos = lucid.randn(8, 4) + 3.0
    >>> neg = lucid.randn(200, 4) - 3.0
    >>> _ = lucid.manual_seed(0)
    >>> w, b, history = mine_hard_negatives(pos, neg, rounds=2)
    >>> history                       # working-set size, one entry per round
    [200]

    Two rounds were allowed and one was run: mining stops early when a
    round turns up no negative the current separator gets wrong, so the
    length of ``history`` reports what happened rather than what was
    asked for.
    """
    n_pos = int(positives.shape[0])
    n_neg = int(negative_pool.shape[0])
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "mine_hard_negatives needs both positives and negatives; got "
            f"{n_pos} and {n_neg}.  With one class there is no margin to "
            "maximise and the returned separator would be arbitrary."
        )

    dev = positives.device.type
    # Seed the working set so round 1 has something to be wrong about.
    working: list[int] = list(range(min(keep_per_round, n_neg)))
    history: list[int] = []
    w = lucid.zeros(int(positives.shape[1]), device=dev)
    b = lucid.zeros((), device=dev)

    for _ in range(rounds):
        idx = lucid.tensor(working, device=dev).long()
        feats = lucid.cat([positives, negative_pool[idx]], dim=0)
        labels = lucid.tensor([1.0] * n_pos + [-1.0] * len(working), device=dev)
        w, b = fit_linear_svm(feats, labels, c=c, steps=steps, lr=lr)
        history.append(len(working))

        # A negative scoring above -1 is inside the margin: the SVM either
        # calls it foreground or is not confident enough about it.
        scores = cast(list[float], ((negative_pool @ w.reshape(-1, 1)).reshape(-1) + b).tolist())
        seen = set(working)
        offenders = sorted(
            (i for i, v in enumerate(scores) if v > -1.0 and i not in seen),
            key=lambda i: -scores[i],
        )
        if not offenders:
            break
        working.extend(offenders[:keep_per_round])

    return w, b, history
