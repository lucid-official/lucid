"""Composable mixins for model families.

Tier-2 reusable behaviour — added only when ≥3 families would otherwise
duplicate the same logic.  Mixins carry no state (no ``__init__`` of
their own); they expose methods that operate on attributes the host class
is contracted to provide.
"""

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol, cast, runtime_checkable

import lucid
from lucid._C import engine as _C_engine
import lucid.nn as nn
import lucid.nn.functional as F

from lucid._scalar_args import _as_int
from lucid._tensor.tensor import Tensor
from lucid.utils.cache import Cache, DynamicCache, StaticCache
from lucid.models._base import PretrainedModel
from lucid.models._embeddings import WrappedProjection
from lucid.models._sampling import (
    _SamplingParams,
    _check_attention_mask,
    _check_prompt_ids,
    _generation_vocab_size,
    _select_next_ondevice,
)
from lucid.models._utils._classification import classification_loss
from lucid.models._utils._text import resolve_generation_length

if TYPE_CHECKING:
    from lucid.models._output import GenerationOutput, ImageClassificationOutput
    from lucid.models.generative._common._schedulers import DiffusionScheduler


@dataclass(frozen=True, slots=True)
class FeatureInfo:
    r"""Specification of one stage emitted by a feature-extracting backbone.

    Used by detection / segmentation heads that consume a *feature
    pyramid*: each entry describes the channel count and spatial
    down-sampling factor of one backbone stage relative to the input.

    Attributes
    ----------
    stage : int
        Zero-based stage index, in the order the backbone emits features
        (typically deepening from stage 0 toward higher receptive field).
    num_channels : int
        Channel count of the feature map at this stage.
    reduction : int
        Spatial down-sampling factor vs the network input — e.g. ``4``,
        ``8``, ``16``, ``32`` for the canonical CNN stage taps.

    Notes
    -----
    The layout is timm-compatible: detection heads that consume timm
    backbones drop in unchanged.  See :class:`BackboneMixin` for the
    protocol that produces a ``list[FeatureInfo]``.

    Examples
    --------
    >>> from lucid.models._mixins import FeatureInfo
    >>> info = FeatureInfo(stage=3, num_channels=512, reduction=32)
    >>> info.reduction
    32
    """

    stage: int
    num_channels: int
    reduction: int  # spatial down-sampling factor vs the input


class BackboneMixin(ABC):
    r"""Marker mixin for models usable as feature extractors.

    Detection and segmentation heads consume backbones through this small
    protocol: a ``forward_features(x)`` that emits the deepest stage's
    feature map, and a ``feature_info`` property enumerating every
    emitted stage's spec.  Implementing classes get a uniform interface
    that head builders (FPN, BiFPN, …) can target.

    Notes
    -----
    The mixin carries no state — it only declares two abstract slots.
    Subclasses MUST override:

    * :meth:`forward_features` — returns the final stage's feature map
      (and may stash intermediate stages on ``self`` for downstream
      use).
    * :attr:`feature_info` — returns a ``list[FeatureInfo]`` with one
      entry per stage the backbone exposes.

    Examples
    --------
    >>> import lucid
    >>> import lucid.nn as nn
    >>> from dataclasses import dataclass
    >>> from typing import ClassVar
    >>> from lucid.models import ModelConfig, PretrainedModel
    >>> from lucid.models._mixins import BackboneMixin, FeatureInfo
    >>> @dataclass(frozen=True)
    ... class TinyConfig(ModelConfig):
    ...     model_type: ClassVar[str] = "tiny"
    ...     hidden_size: int = 64
    >>> class TinyBackbone(PretrainedModel, BackboneMixin):
    ...     config_class: ClassVar[type[TinyConfig]] = TinyConfig
    ...     def __init__(self, config):
    ...         super().__init__(config)
    ...         self.stages = nn.Conv2d(3, config.hidden_size, 3, stride=4, padding=1)
    ...     def forward_features(self, x):
    ...         return self.stages(x)
    ...     @property
    ...     def feature_info(self):
    ...         return [FeatureInfo(stage=0, num_channels=64, reduction=4)]
    >>> backbone = TinyBackbone(TinyConfig()).eval()
    >>> backbone.forward_features(lucid.randn(1, 3, 32, 32)).shape
    (1, 64, 8, 8)

    ``feature_info`` is what a detector reads to size its neck, so the
    reduction it advertises has to be the stride the features actually
    came out at.

    >>> backbone.feature_info[0].reduction
    4
    """

    @abstractmethod
    def forward_features(self, x: Tensor) -> Tensor:
        r"""Run the backbone's feature-extraction pass.

        Parameters
        ----------
        x : Tensor
            Input image batch, shape ``(B, C, H, W)``.

        Returns
        -------
        Tensor
            Feature map at the deepest stage.  Concrete subclasses may
            additionally stash earlier stages on the instance so
            multi-stage consumers can fetch them.

        Examples
        --------
        The map returned is the one :attr:`feature_info` lists last, so a
        neck can size itself from that entry without running the model.

        >>> import lucid
        >>> from lucid.models import create_model
        >>> backbone = create_model("resnet_18").eval()
        >>> last = backbone.feature_info[-1]
        >>> last.num_channels, last.reduction
        (512, 32)
        >>> backbone.forward_features(lucid.randn((1, 3, 64, 96))).shape
        (1, 512, 2, 3)

        Each side is divided by the advertised ``reduction`` on its own, so
        a non-square input keeps its aspect ratio.
        """
        ...

    _feature_info: list[FeatureInfo]

    @property
    def feature_info(self) -> list[FeatureInfo]:
        r"""Return the per-stage feature pyramid specification."""
        return self._feature_info


def _child_module(root: nn.Module, parent: nn.Module, name: str, path: str) -> nn.Module:
    """The submodule ``name`` of ``parent``, or an ``AttributeError`` naming ``path`` on ``root``."""
    child = getattr(parent, name, None)
    if isinstance(child, nn.Module):
        return child
    raise AttributeError(
        f"{type(root).__name__} has no submodule at {path!r}; "
        f"fix the head path its class declares"
    )


def _is_wrapped(module: nn.Module) -> bool:
    """Whether ``module`` stands where a layer of the model was, holding it (an adapter's doing)."""
    return isinstance(module, WrappedProjection) or hasattr(module, "get_base_layer")


def _head_copies(module: nn.Module, path: str) -> list[tuple[nn.Module, str]]:
    """``(holder, name)`` of each full copy a wrapper on the head at ``path`` holds.

    A module trained in full (``modules_to_save``) keeps the original and a trained
    copy per adapter, and all of them are replaced.  An adapter layer on the head
    holds weights shaped for the old head, which a new head would silently drop.

    Raises
    ------
    NotImplementedError
        The wrapper holds adapter weights rather than copies of the head.
    """
    # A LoRA layer says which of its parts have a row per class only when it is plain; any
    # other adapter method does not say at all.  Either way it is not a set of copies.
    # (By its own children: a wrapper forwards the attributes of what it runs.)
    if isinstance(module, WrappedProjection) and "base_layer" not in module._modules:
        return [(holder, name) for holder, name, _ in module._lucid_vocab_linears()]
    kind = type(module)
    layer = f"{kind.__module__.removeprefix('lucid.peft.tuners.').partition('.')[0]}.{kind.__name__}"
    raise NotImplementedError(
        f"reset_classifier: the head at {path!r} carries adapter weights "
        f"({layer}), which a new head would drop; call merge_and_unload() "
        f"or unload() first, or reset the head before get_peft_model and name it in "
        f"modules_to_save instead of target_modules"
    )


def _locate_class_heads(
    root: nn.Module, parent: nn.Module, names: list[str], path: str
) -> list[tuple[nn.Module, str, nn.Linear, bool]]:
    """Resolve a dotted head path to every ``(owner, name, Linear, is_copy)`` behind it.

    Containers keep their children under their position (``"0"``, ``"1"``),
    so a path walks a ``ModuleList`` the same way it walks an attribute.  A
    path that ends on a ``Sequential`` stands for the last ``Linear`` inside
    it: the head of a ``[Dropout, Linear]`` or a multi-layer classifier is
    the projection to the classes, not the layers before it.  A wrapper met on
    the way holds more than one such head (``is_copy``).
    """
    name, *rest = names
    target = _child_module(root, parent, name, path)
    if _is_wrapped(target):
        return [
            (owner, key, head, True)
            for holder, copy in _head_copies(target, path)
            for owner, key, head, _ in _locate_class_heads(root, holder, [copy, *rest], path)
        ]
    if rest:
        return _locate_class_heads(root, target, rest, path)
    if isinstance(target, nn.Linear):
        return [(parent, name, target, False)]
    if isinstance(target, nn.Sequential):
        for child_name, child in reversed(list(target.named_children())):
            if isinstance(child, nn.Linear) or _is_wrapped(child):
                return _locate_class_heads(root, target, [child_name], path)
        raise RuntimeError(f"reset_classifier: no Linear layer found in {path!r}")
    raise NotImplementedError(f"reset_classifier not implemented for {type(target).__name__}")


def _renewed_linear(old: nn.Linear, num_classes: int) -> nn.Linear:
    """A freshly initialised ``Linear`` standing in for ``old``, with ``num_classes`` outputs.

    It is built where ``old`` lives: same device, same dtype, same bias and
    train/eval mode.  A model already moved with ``.half()`` /
    ``.to("metal")`` would otherwise get a float32 CPU head and fail its next
    forward on a dtype or device mismatch.
    """
    new = nn.Linear(
        old.in_features,
        num_classes,
        bias=old.bias is not None,
        device=old.weight.device,
        dtype=old.weight.dtype,
    )
    return new.train(old.training)


def _reset_class_heads(model: PretrainedModel, paths: tuple[str, ...], num_classes: int) -> None:
    """Replace the ``Linear`` at each of ``paths`` and move ``model.config`` to ``num_classes``.

    Every replacement and the new config are built first and installed after, so
    a path that names nothing, or a config that refuses the width, leaves the
    model as it was.  The copies of a wrapped head start equal, as the copies a
    wrapper makes do, and each keeps its ``requires_grad``.
    """
    plan = model._planned_configs(num_classes=num_classes)
    swaps = []
    for path in paths:
        first: nn.Linear | None = None
        for owner, name, old, is_copy in _locate_class_heads(model, model, path.split("."), path):
            new = _renewed_linear(old, num_classes)
            if is_copy:
                first = new if first is None else first
                _start_from(new, first, old)
            swaps.append((owner, name, new))
    for owner, name, head in swaps:
        owner.register_module(name, head)
    model._install_configs(plan)


def _start_from(new: nn.Linear, first: nn.Linear, old: nn.Linear) -> None:
    """Give ``new`` the values of ``first`` and the freezing of ``old``."""
    with lucid.no_grad():
        new.weight.copy_(first.weight)
        if new.bias is not None and first.bias is not None:
            new.bias.copy_(first.bias)
    new.weight.requires_grad = old.weight.requires_grad
    if new.bias is not None and old.bias is not None:
        new.bias.requires_grad = old.bias.requires_grad


class ClassificationHeadMixin:
    r"""Standard Linear classification head + transfer-learning helper.

    Adds two methods to any classifier subclass: :meth:`_build_classifier`
    constructs a ``Linear`` (optionally wrapped in a ``Dropout``)
    according to the config, and :meth:`reset_classifier` swaps in a
    freshly-initialised Linear with a new ``num_classes`` for transfer
    learning.

    Notes
    -----
    The contract: subclasses must call ``self._build_classifier(...)``
    inside their ``__init__`` *after* ``super().__init__(config)`` so the
    backbone is in place before the head is attached.

    The host class exposes ``self.classifier`` as either a plain
    ``nn.Linear`` (no dropout configured) or an ``nn.Sequential`` of
    ``[Dropout, Linear]``; :meth:`reset_classifier` handles both shapes.

    The host is a :class:`PretrainedModel` whose config carries ``num_classes``;
    :meth:`reset_classifier` keeps that field in step with the head.

    A family whose head lives elsewhere, or is more than one ``Linear``,
    declares where in ``_class_heads`` — dotted paths from the model to each
    ``Linear`` whose width is ``config.num_classes`` (``("head",)`` for ViT,
    ``("head", "head_dist")`` for a model with a distillation head,
    ``("head.0", "head.1")`` for a ``ModuleList`` of heads).  A head that
    exists only under some config, such as an auxiliary classifier, adds its
    path by overriding :meth:`_class_head_paths`.  Nothing else about the
    swap is the family's to repeat.

    Examples
    --------
    >>> import lucid
    >>> import lucid.nn as nn
    >>> from dataclasses import dataclass
    >>> from typing import ClassVar
    >>> from lucid.models import ModelConfig, PretrainedModel
    >>> from lucid.models._mixins import ClassificationHeadMixin
    >>> @dataclass(frozen=True)
    ... class TinyConfig(ModelConfig):
    ...     model_type: ClassVar[str] = "tiny"
    ...     hidden_size: int = 64
    ...     num_classes: int = 1000
    ...     dropout: float = 0.0
    >>> class TinyClassifier(PretrainedModel, ClassificationHeadMixin):
    ...     config_class: ClassVar[type[TinyConfig]] = TinyConfig
    ...     def __init__(self, config):
    ...         super().__init__(config)
    ...         self.pool = nn.AdaptiveAvgPool2d(1)
    ...         self._build_classifier(
    ...             config.hidden_size, config.num_classes, dropout=config.dropout
    ...         )
    ...     def forward(self, x):
    ...         return self.classifier(self.pool(x).reshape(x.shape[0], -1))
    >>> model = TinyClassifier(TinyConfig()).eval()
    >>> model(lucid.randn(2, 64, 7, 7)).shape
    (2, 1000)

    Transfer learning swaps the head and leaves the body where it is.  The
    new head takes the old one's dtype and device, and the config follows it,
    so a model already cast with ``.half()`` keeps working and a saved copy
    reloads at the new width.

    >>> model.reset_classifier(num_classes=10)
    >>> model(lucid.randn(2, 64, 7, 7)).shape
    (2, 10)
    >>> model.config.num_classes
    10
    """

    classifier: nn.Linear | nn.Sequential
    #: Dotted paths to every ``Linear`` sized by ``config.num_classes``.
    _class_heads: ClassVar[tuple[str, ...]] = ("classifier",)

    def _build_classifier(
        self, in_features: int, num_classes: int, *, dropout: float = 0.0
    ) -> None:
        r"""Install the classification head on ``self.classifier``.

        Parameters
        ----------
        in_features : int
            Channel count entering the head (backbone pooled-feature
            dimension).
        num_classes : int
            Output class count.
        dropout : float, optional, keyword-only, default=0.0
            Drop probability.  When positive, the head becomes
            ``Sequential(Dropout(p), Linear(in, out))``; when zero, just a
            bare ``Linear``.

        Notes
        -----
        Called from the subclass ``__init__`` after the backbone is
        constructed.  Idempotent: calling twice replaces the previous
        head.
        """
        if dropout > 0.0:
            self.classifier = nn.Sequential(
                nn.Dropout(dropout), nn.Linear(in_features, num_classes)
            )
        else:
            self.classifier = nn.Linear(in_features, num_classes)

    def _class_head_paths(self) -> tuple[str, ...]:
        r"""Dotted paths to the ``Linear`` layers :meth:`reset_classifier` replaces.

        ``_class_heads`` for the family.  Override to add a head that exists
        only under some configs, such as an auxiliary classifier.
        """
        return type(self)._class_heads

    def reset_classifier(self, num_classes: int) -> None:
        r"""Replace the classification head with a freshly initialised one.

        Parameters
        ----------
        num_classes : int
            New output dimensionality.  ``in_features`` is preserved from
            the current head.

        Raises
        ------
        ValueError
            If ``num_classes`` is not positive.
        RuntimeError
            If the head is a ``Sequential`` containing no ``Linear``.
        NotImplementedError
            If the head is some other custom module type, or carries adapter
            weights (it was in an adapter's ``target_modules``).
        AttributeError
            If a path the family declares in ``_class_heads`` names no
            submodule.

        Notes
        -----
        Used during transfer learning — typically called immediately
        after :meth:`from_pretrained` to adapt a 1000-class ImageNet head
        to a downstream task with a different label set.

        The new head is built with the dtype, device and train/eval mode of
        the head it replaces, so the model keeps working after ``.half()``,
        ``.to(lucid.bfloat16)`` or ``.to("metal")``.  ``config.num_classes``
        is updated too: ``save_pretrained`` then ``from_pretrained`` rebuilds
        the model at the new width instead of failing on a size mismatch.
        Every new head is built before anything is changed, so a refusal
        leaves the model as it was.

        A head in ``modules_to_save`` of a ``lucid.peft`` model is replaced in
        the original and in every adapter's copy.

        Examples
        --------
        >>> from lucid.models import create_model
        >>> model = create_model("lenet_5_cls")
        >>> model.reset_classifier(num_classes=3)
        >>> model(lucid.randn(1, 1, 32, 32)).logits.shape, model.config.num_classes
        ((1, 3), 3)
        """
        num_classes = _as_int("reset_classifier", "num_classes", num_classes)
        if num_classes < 1:
            raise ValueError(f"reset_classifier: num_classes must be positive, got {num_classes}")
        if not isinstance(self, PretrainedModel):
            raise TypeError(
                f"{type(self).__name__} mixes in ClassificationHeadMixin but is not a PretrainedModel"
            )
        _reset_class_heads(self, self._class_head_paths(), num_classes)

    def _classify(
        self, features: Tensor, labels: Tensor | None = None, *, label_smoothing: float = 0.0
    ) -> ImageClassificationOutput:
        r"""Project ``features`` through ``self.classifier`` and compute the optional loss."""
        from lucid.models._output import ImageClassificationOutput

        logits: Tensor = self.classifier(features)
        loss: Tensor | None = None
        if labels is not None:
            loss = classification_loss(logits, labels, label_smoothing=label_smoothing)
        return ImageClassificationOutput(logits=logits, loss=loss)


# ─────────────────────────────────────────────────────────────────────────────
# MaskedLMMixin — per-token loss for masked / token-level heads
# ─────────────────────────────────────────────────────────────────────────────


class MaskedLMMixin:
    r"""Per-token loss helpers for masked-LM and token-classification heads.

    Encoder text families (BERT, RoFormer, …) all reduce a ``(B, T, V)``
    logit tensor against ``(B, T)`` labels with the same recipe: flatten
    the sequence axis into the batch axis, then run
    :func:`lucid.nn.functional.cross_entropy` with ``ignore_index=-100``.
    Centralising the call here removes a 3-line stanza repeated across
    every ``ForMaskedLM`` / ``ForTokenClassification`` class.

    A token classifier takes its objective from
    :func:`~lucid.models._utils._classification.classification_loss`, so one
    output unit is a per-token regression; a masked LM is always
    cross-entropy over the vocabulary.

    Notes
    -----
    The mixin is stateless, its methods are all static —
    inheriting from it is purely a documentation / discoverability
    convenience; the same effect is obtained by calling
    ``MaskedLMMixin.compute_lm_loss(...)`` directly.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models import create_model
    >>> model = create_model("bert_base_mlm").eval()
    >>> input_ids = lucid.zeros(1, 16, dtype=lucid.int64)
    >>> out = model(input_ids)
    >>> out.logits.shape              # (B, T, vocab)
    (1, 16, 30522)

    ``compute_lm_loss`` is only reached when labels are supplied, so a
    forward without them leaves the loss empty rather than zero.

    >>> out.loss is None
    True
    """

    @staticmethod
    def _compute_token_classification_loss(
        logits: Tensor, labels: Tensor, *, ignore_index: int = -100
    ) -> Tensor:
        """``(B, T, C)`` logits against ``(B, T)`` labels, by the number of units ``C``."""
        B, T, C = logits.shape
        return classification_loss(
            logits.reshape(B * T, C),
            labels.reshape(B * T),
            cast_indices=True,
            ignore_index=ignore_index,
        )

    @staticmethod
    def compute_lm_loss(logits: Tensor, labels: Tensor, *, ignore_index: int = -100) -> Tensor:
        r"""Compute per-token cross-entropy loss for an LM head.

        Parameters
        ----------
        logits : Tensor
            ``(B, T, V)`` per-token logits.
        labels : Tensor
            ``(B, T)`` int target token ids.  Entries equal to
            ``ignore_index`` contribute zero loss and zero gradient.
        ignore_index : int, optional, keyword-only, default=-100
            Token id to skip during reduction.  Convention from the wider
            ML ecosystem: ``-100`` marks non-masked positions in MLM and
            padding tokens in token classification.

        Returns
        -------
        Tensor
            Scalar loss tensor (mean over the contributing positions).

        Notes
        -----
        Implementation: flatten ``logits`` to ``(B*T, V)`` and ``labels``
        to ``(B*T,)``, cast labels to ``long``, then call
        :func:`lucid.nn.functional.cross_entropy`.  No probabilistic
        reweighting; the loss is a plain mean over non-ignored positions.

        Examples
        --------
        >>> logits = lucid.randn(2, 10, 32000)
        >>> labels = lucid.randint(0, 32000, (2, 10))
        >>> loss = MaskedLMMixin.compute_lm_loss(logits, labels)
        >>> loss.shape
        ()
        """
        B, T, V = logits.shape
        return F.cross_entropy(
            logits.reshape(B * T, V), labels.reshape(B * T).long(), ignore_index=ignore_index
        )


def _extract_last_logits(outputs: object) -> Tensor:
    """Return ``outputs[:, -1, :]`` (or ``outputs.logits[:, -1, :]``)."""
    logits = cast(Tensor, outputs.logits if hasattr(outputs, "logits") else outputs)
    return logits[:, -1, :]


def _forward_takes(forward: Callable[..., object], name: str) -> bool:
    """Whether ``forward`` can be called with the keyword ``name`` (named, or through ``**kwargs``)."""
    params = inspect.signature(forward).parameters.values()
    return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


class _GenerationMask:
    """The padding mask of a causal generation in progress, and the positions it implies.

    Without a mask it is inert -- no keywords, nothing to grow -- so the decode
    loop calls it the same way either way.

    A batch of prompts of different lengths is left-padded to one width.  Two
    things then differ from an unpadded run, and this class owns both: the
    pad columns have to stay masked for every step (one more kept column per
    generated token), and a row's positions have to count from its first real
    token rather than from the pad -- ``cumsum(mask) - 1``, so a padded row sees
    the positions its prompt would have alone, and a masked slot is given 0 (the
    reference's fill).  Positions are only produced for a host whose ``forward``
    takes ``position_ids``; any other host keeps its own cache-offset positions.

    Parameters
    ----------
    host : nn.Module
        The model being generated from.
    input_ids : Tensor
        ``(B, T)`` prompt the mask belongs to.
    attention_mask : Tensor or None
        ``(B, T)`` mask of any dtype, a value above 0.5 for a real token and
        below it for padding -- as ``forward`` reads one; ``None`` for a batch
        with no padding.
    compiled : bool, optional, keyword-only
        The generation runs the compiled decode step, whose one fixed input
        signature has no room for a mask that grows.

    Raises
    ------
    TypeError
        ``host.forward`` takes no ``attention_mask`` to give it to.
    ValueError
        ``attention_mask`` is not ``(B, T)`` like ``input_ids``, or lives on
        another device.
    NotImplementedError
        A mask is given with ``compiled``.
    """

    __slots__ = ("_mask", "_with_positions")

    def __init__(
        self,
        host: nn.Module,
        input_ids: Tensor,
        attention_mask: Tensor | None,
        *,
        compiled: bool = False,
    ) -> None:
        self._mask: Tensor | None = None
        self._with_positions: bool = False
        if attention_mask is None:
            return
        if compiled:
            raise NotImplementedError(
                "generate(): attention_mask is not supported with "
                'cache_implementation="compiled" -- the compiled decode step has one '
                'fixed input signature; use "dynamic" or "static"'
            )
        _check_attention_mask("input_ids", input_ids, attention_mask)
        if not _forward_takes(host.forward, "attention_mask"):
            raise TypeError(
                f"generate(): {type(host).__name__}.forward takes no attention_mask, "
                f"so the padding cannot be masked"
            )
        self._mask = (attention_mask.float() > 0.5).long()
        self._with_positions = _forward_takes(host.forward, "position_ids")

    def forward_kwargs(self, new_tokens: int | None = None) -> dict[str, Tensor]:
        """The mask (and positions) for a forward over the last ``new_tokens`` columns, all when ``None``.

        The mask always spans every column seen so far -- with a KV cache the
        keys cover the cached history as well as the new tokens.
        """
        if self._mask is None:
            return {}
        kwargs: dict[str, Tensor] = {"attention_mask": self._mask}
        if self._with_positions:
            positions = lucid.where(self._mask == 0, 0, self._mask.cumsum(dim=-1) - 1)
            kwargs["position_ids"] = positions if new_tokens is None else positions[:, -new_tokens:]
        return kwargs

    def append_kept(self) -> None:
        """Add the column of the token just generated, which is always a real one."""
        if self._mask is None:
            return
        B = int(self._mask.shape[0])
        kept = lucid.ones((B, 1), dtype=self._mask.dtype, device=self._mask.device.type)
        self._mask = lucid.cat([self._mask, kept], dim=1)


def _generation_token_ids(
    cfg: object, eos_token_id: int | Collection[int] | Tensor | None, pad_token_id: int | None
) -> tuple[int | Collection[int] | Tensor | None, int | None]:
    """``(eos, pad)`` with the host's config filling in what the call left out."""
    if eos_token_id is None:
        eos_token_id = getattr(cfg, "eos_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(cfg, "pad_token_id", None)
    return eos_token_id, pad_token_id


@runtime_checkable
class _CacheRowAdder(Protocol):
    """A forward pre-hook that puts rows of its own in front of what a decoder is fed.

    The rows take slots of the key/value cache and positions, ahead of the prompt's.
    A hook says so here, so the zoo needs no name from the package that installed it.
    """

    def _lucid_added_cache_rows(self) -> int: ...


def _added_cache_rows(model: nn.Module) -> int:
    """How many rows the hooks in ``model``'s tree now add in front of what it is fed.

    Asked on every generation: the answer follows the adapter in use (0 for a plain
    model, or with adapters off).
    """
    # One hook can sit on several modules (the copies of a module trained in full): count it once.
    hooks: list[object] = list(
        {id(h): h for m in model.modules() for h in m._forward_pre_hooks.values()}.values()
    )
    return sum(h._lucid_added_cache_rows() for h in hooks if isinstance(h, _CacheRowAdder))


def _validate_static_cache_bounds(
    cfg: object, max_cache_len: int | None, stop_len: int, added_rows: int
) -> None:
    """Verify the positions fed fit inside ``max_position_embeddings`` and ``max_cache_len``.

    The last token generated is never fed back, so ``stop_len - 1`` positions are
    written, after the ``added_rows`` an adapter puts in front.  The rows take positions
    of the model; ``max_cache_len`` counts the sequence only, so they are not held against
    it.  ``cfg=None`` checks ``max_cache_len`` alone.
    """
    fed = stop_len - 1
    max_pos = getattr(cfg, "max_position_embeddings", None) if cfg else None
    if max_pos is not None and fed + added_rows > int(max_pos):
        extra = f" after the adapter's {added_rows} virtual tokens" if added_rows else ""
        raise ValueError(
            f"generate(): target length {stop_len} feeds {fed} positions{extra}, more than the "
            f"model's max_position_embeddings {int(max_pos)}"
        )
    if max_cache_len is not None and int(max_cache_len) < fed:
        raise ValueError(
            f"generate(): max_cache_len={int(max_cache_len)} is smaller than the {fed} "
            f"positions fed for a target length of {stop_len} (prompt + generated)"
        )


def _setup_causal_cache(
    model: nn.Module,
    use_cache: bool,
    cache_implementation: str,
    max_cache_len: int | None,
    stop_len: int,
    cfg: object,
) -> tuple[Cache | None, Callable[[Tensor, Tensor], Tensor] | None]:
    """Build ``(past_key_values, compiled_step)`` for causal generation; a static cache must fit."""
    if not use_cache:
        return None, None
    if cache_implementation not in ("static", "compiled"):
        return DynamicCache(), None
    added_rows = _added_cache_rows(model)
    _validate_static_cache_bounds(cfg, max_cache_len, stop_len, added_rows)
    # The sequence's slots (by default one more than is fed) and the adapter's.  Never past
    # the model's positions: the compiled step's causal mask is built to them.
    capacity = (stop_len if max_cache_len is None else max_cache_len) + added_rows
    max_positions = getattr(cfg, "max_position_embeddings", None)
    past = StaticCache(
        max_cache_len=capacity if max_positions is None else min(capacity, max_positions)
    )
    if cache_implementation != "compiled":
        return past, None
    from lucid.compile._entry.decode_step import compiled_decode_step

    def _decode_fwd(tok: Tensor, cp: Tensor) -> Tensor:
        return _extract_last_logits(
            model(tok, use_cache=True, past_key_values=past, cache_position=cp)
        )

    return past, compiled_decode_step(_decode_fwd, past)


class _CausalDecoder:
    """The forward of each step of a causal generation, under whatever cache and padding it runs with.

    What changes over a generation lives here -- the KV cache (dropped if the
    host cannot take one), the compiled decode step, the growing padding mask --
    so ``generate`` itself is only the token loop.
    """

    __slots__ = ("_model", "_padding", "_past", "_compiled", "_prefill_length")

    def __init__(
        self,
        model: nn.Module,
        padding: _GenerationMask,
        past: Cache | None,
        compiled_step: Callable[[Tensor, Tensor], Tensor] | None,
        prompt_length: int,
    ) -> None:
        self._model = model
        self._padding = padding
        self._past = past
        self._compiled = compiled_step
        #: Positions taken before the first new token: the adapter's rows and the prompt.
        self._prefill_length = _added_cache_rows(model) + prompt_length

    def next_logits(self, step: int, model_input: Tensor, out_tokens: list[Tensor]) -> Tensor:
        """``(B, vocab)`` logits for the token after ``out_tokens``.

        ``model_input`` is the prompt at step 0 and the one new token after; a
        host with no cache is shown the whole prefix every time instead.
        """
        if step > 0:
            self._padding.append_kept()  # the last step's token is in ``out_tokens`` now
        if self._compiled is not None and step > 0:
            position = lucid.tensor(
                [self._prefill_length + step - 1], device=model_input.device.type
            ).long()
            return self._compiled(model_input, position)
        if self._past is None:
            prefix = lucid.stack(out_tokens, dim=1)
            return _extract_last_logits(self._model(prefix, **self._padding.forward_kwargs()))
        try:
            outputs = self._model(
                model_input,
                use_cache=True,
                past_key_values=self._past,
                **self._padding.forward_kwargs(int(model_input.shape[1])),
            )
        except TypeError as exc:
            if isinstance(exc, _C_engine.LucidError):
                raise
            self._past = self._compiled = None
            prefix = lucid.stack(out_tokens, dim=1)
            outputs = self._model(prefix, **self._padding.forward_kwargs())
        return _extract_last_logits(outputs)


# ─────────────────────────────────────────────────────────────────────────────
# CausalLMMixin — autoregressive text sampling
# ─────────────────────────────────────────────────────────────────────────────


class CausalLMMixin:
    r"""Decoder-only autoregressive sampling for causal LM heads.

    The generation counterpart of :class:`MaskedLMMixin` (the two canonical LM
    objectives: causal vs masked).  This drives **autoregressive token-by-token**
    text generation — distinct from :class:`DiffusionMixin`, which runs an
    iterative denoising loop for image-generation models.

    Provides :meth:`generate` — greedy or stochastic next-token sampling
    with temperature, top-k, top-p (nucleus), and repetition-penalty
    knobs.  Per-sequence stopping at ``eos_token_id`` is honoured.

    Concrete subclasses must:

    * Inherit from :class:`lucid.models.PretrainedModel`.
    * Define ``forward(input_ids, ...)`` returning a
      :class:`lucid.models.CausalLMOutput` with ``logits`` of shape
      ``(B, T, vocab_size)``.
    * Expose a ``config`` attribute carrying ``vocab_size`` /
      ``pad_token_id`` / ``bos_token_id`` / ``eos_token_id`` (fields
      :class:`lucid.models.text.LanguageModelConfig` defines).
    * Take ``attention_mask`` in ``forward`` to accept one in :meth:`generate`
      (refused otherwise), and ``position_ids`` to have a left-padded row
      positioned from its first real token.

    Notes
    -----
    By default (:code:`use_cache=True`), :meth:`generate` threads a
    key/value cache through ``forward`` so each step only encodes the newly
    sampled token:

    * ``cache_implementation="dynamic"`` (default) uses
      :class:`~lucid.utils.cache.DynamicCache` (grows by concatenation).
    * ``cache_implementation="static"`` uses a pre-allocated
      :class:`~lucid.utils.cache.StaticCache` updated in place at
      ``cache_position``.
    * ``cache_implementation="compiled"`` pairs
      :class:`~lucid.utils.cache.StaticCache` with
      :func:`~lucid.compile._entry.decode_step.compiled_decode_step`,
      compiling the single-token decode forward once into a reused
      :class:`MPSGraphExecutable` after an eager prompt prefill.

    Examples
    --------
    >>> import lucid
    >>> from lucid.models import create_model
    >>> model = create_model("gpt2_small_lm").eval()
    >>> prompt = lucid.zeros(1, 3, dtype=lucid.int64)
    >>> out = model.generate(prompt, max_new_tokens=10)
    >>> out.shape                     # the prompt, then what was written
    (1, 13)
    """

    @lucid.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        max_length: int = 20,
        max_new_tokens: int | None = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        pad_token_id: int | None = None,
        eos_token_id: int | Collection[int] | Tensor | None = None,
        use_cache: bool = True,
        cache_implementation: str = "dynamic",
        max_cache_len: int | None = None,
    ) -> Tensor:
        r"""Autoregressively extend ``input_ids`` until a stop condition.

        Parameters
        ----------
        input_ids : Tensor
            ``(B, T_prompt)`` int prompt tokens.
        attention_mask : Tensor or None, optional, keyword-only
            ``(B, T_prompt)`` mask, a value above 0.5 for a real token and below it
            for padding, for a left-padded batch of unequal prompts.  It grows a kept
            column per generated token; a host whose ``forward`` takes ``position_ids``
            positions each row by ``cumsum(mask) - 1`` (a pad slot at 0).  Not
            supported with ``cache_implementation="compiled"``.
        max_length : int, optional, keyword-only, default=20
            Total sequence length cap (prompt + generated).  Ignored when
            ``max_new_tokens`` is supplied.
        max_new_tokens : int or None, optional, keyword-only
            Cap on the number of *new* tokens to generate, additive over
            the prompt length.  Takes precedence over ``max_length``.
        do_sample : bool, optional, keyword-only, default=False
            ``False`` → greedy argmax decoding; ``True`` → stochastic
            sampling honouring ``temperature`` / ``top_k`` / ``top_p``.
        temperature : float, optional, keyword-only, default=1.0
            Logit divisor before softmax, strictly positive.  ``< 1`` sharpens, ``> 1``
            flattens.  Ignored (and not checked) under greedy decoding.
        top_k : int or None, optional, keyword-only
            Keep only the K highest-probability tokens before sampling.
            ``None`` or ``0`` disables, otherwise a positive integer.
        top_p : float or None, optional, keyword-only
            Nucleus sampling — keep the smallest token set whose cumulative
            probability ≥ ``top_p``, in ``[0, 1]``.  ``None`` or ``1.0`` disables.
        repetition_penalty : float, optional, keyword-only, default=1.0
            Multiply the logit of every previously generated token by ``1 / penalty`` (and by
            ``penalty`` if the logit is negative); strictly positive.  ``1.0`` → no effect;
            ``> 1`` discourages repetition.  Pad ids of a left-padded prompt count as generated
            tokens (``attention_mask`` is not consulted), as in the reference.
        pad_token_id : int or None, optional, keyword-only
            Pads finished sequences.  Defaults to ``config.pad_token_id``, then the
            first end token (warned for a batch with no ``attention_mask``), then ``0``.
        eos_token_id : int, collection of int, Tensor or None, optional, keyword-only
            A row stops once it emits this id, or any of a list, tuple, set or 1-D
            integer tensor.  Defaults to ``config.eos_token_id``.
        use_cache : bool, optional, keyword-only, default=True
            Use a KV cache so each step only encodes the new token (O(T²)
            generation) instead of re-running the whole prefix (O(T³)).  Falls
            back to re-encoding automatically when the host model has no cache.
        cache_implementation : str, optional, keyword-only, default="dynamic"
            ``"dynamic"`` → :class:`~lucid.utils.cache.DynamicCache` (grows by
            concatenation); ``"static"`` →
            :class:`~lucid.utils.cache.StaticCache` (fixed pre-allocated buffer
            written in place at ``cache_position``, attending over only the filled
            prefix); ``"compiled"`` → :class:`~lucid.utils.cache.StaticCache`
            driven by
            :func:`~lucid.compile._entry.decode_step.compiled_decode_step`
            (prefills the prompt eagerly, then compiles the single-token decode
            step once into a reused :class:`MPSGraphExecutable`).
        max_cache_len : int or None, optional, keyword-only
            Buffer capacity for ``cache_implementation="static"`` or
            ``"compiled"``; defaults to the total target length (prompt +
            generated).  An over-sized buffer is free in eager ``"static"``
            mode — attention narrows to the filled prefix regardless.  It counts
            the sequence only: a prompt adapter's virtual tokens get slots on top
            (they still count against the model's positions).

        Returns
        -------
        Tensor
            ``(B, T_final)`` int tensor where ``T_final`` ≤ ``max_length``
            (or ``T_prompt + max_new_tokens``).  Sequences that hit
            ``eos_token_id`` early are right-padded with ``pad_token_id``.

        Raises
        ------
        ValueError
            ``input_ids`` not ``(B, T >= 1)``, a mask of another shape or device, a
            prompt that fills ``max_length``, a negative ``max_new_tokens``, an empty
            or out-of-vocabulary token id, a static cache too small, a sampling argument
            out of range or an unknown ``cache_implementation`` -- before any work.
        TypeError
            Non-integer ``input_ids`` or token ids, or ``forward`` takes no ``attention_mask``.
        NotImplementedError
            If ``attention_mask`` is given with ``cache_implementation="compiled"``.

        Notes
        -----
        Decorated with :func:`lucid.no_grad` — generation never builds an
        autograd graph.  Each step:

        1. Materialise the current prefix as ``(B, T_cur)``.
        2. Run a forward pass; take logits at the last position.
        3. Apply repetition penalty.
        4. Greedy argmax, or apply temperature / top-k / top-p and
           inverse-CDF sample one token per row.
        5. Replace finished rows' tokens with ``pad_token_id``.

        Loop breaks early when every row has emitted EOS.

        Examples
        --------
        >>> model = AutoModelForCausalLM.from_pretrained("gpt")  # doctest: +SKIP
        >>> tokens = lucid.tensor([[1, 2, 3]]).long()
        >>> out = model.generate(tokens, max_new_tokens=5)  # doctest: +SKIP
        >>> out.shape  # doctest: +SKIP
        (1, 8)
        """
        cfg = getattr(self, "config", None)
        eos_token_id, pad_token_id = _generation_token_ids(cfg, eos_token_id, pad_token_id)
        _check_prompt_ids("input_ids", input_ids)

        B, T_prompt = (int(d) for d in input_ids.shape)

        # Built first: a bad argument is refused even when nothing is generated.
        dev = input_ids.device.type
        sampling = _SamplingParams(
            do_sample=do_sample, temperature=temperature, top_k=top_k, top_p=top_p, dev=dev,
            repetition_penalty=repetition_penalty, eos_token_id=eos_token_id,
            pad_token_id=pad_token_id, cache_implementation=cache_implementation,
            vocab_size=_generation_vocab_size(cfg),
            pad_warning_depth=6 if B > 1 and attention_mask is None else None,  # to the caller
        )  # fmt: skip

        model = cast(nn.Module, self)
        padding = _GenerationMask(
            model,
            input_ids,
            attention_mask,
            compiled=use_cache and cache_implementation == "compiled",
        )

        stop_len = resolve_generation_length(max_length, max_new_tokens, T_prompt)
        if stop_len <= T_prompt:
            return input_ids

        finished: Tensor = lucid.zeros((B,), device=dev).bool()
        out_tokens: list[Tensor] = [input_ids[:, t] for t in range(T_prompt)]

        past, compiled_step = _setup_causal_cache(
            model, use_cache, cache_implementation, max_cache_len, stop_len, cfg
        )
        decoder = _CausalDecoder(model, padding, past, compiled_step, T_prompt)
        model_input = input_ids

        for step in range(stop_len - T_prompt):
            last_logits = decoder.next_logits(step, model_input, out_tokens)
            finished = _select_next_ondevice(last_logits, out_tokens, finished, sampling)
            if sampling.stops_early(finished):
                break
            model_input = out_tokens[-1].reshape(B, 1)

        return lucid.stack(out_tokens, dim=1).long()


# ─────────────────────────────────────────────────────────────────────────────
# DiffusionMixin — image-generation sampling loop
# ─────────────────────────────────────────────────────────────────────────────


class DiffusionMixin:
    r"""Reverse-process sampling loop for diffusion-family generative models.

    Concrete subclasses must:

    * Inherit from :class:`lucid.models.PretrainedModel`.
    * Define ``forward(sample, timestep, ...) -> DiffusionModelOutput``
      that returns the network's prediction at the supplied timestep.
    * Expose a ``config`` attribute carrying ``sample_size`` /
      ``in_channels`` (fields :class:`DiffusionModelConfig` defines) — or
      explicitly pass ``generator_shape`` to :meth:`generate`.

    The mixin then provides :meth:`generate` — a vanilla reverse-process
    loop parametrised by an externally-supplied
    :class:`DiffusionScheduler`.  Sampler choice (DDPM, DDIM, …) is thus
    a runtime knob rather than baked into the model class.

    Notes
    -----
    The mixin is stateless.  All hyper-parameters (number of inference
    steps, image shape, batch size) flow through :meth:`generate`'s
    keyword arguments; the model class itself stays sampler-agnostic.

    Examples
    --------
    >>> from lucid.models import create_model
    >>> from lucid.models.generative import DDPMScheduler
    >>> model = create_model(  # a tiny override of the paper's CIFAR-10 model
    ...     "ddpm_cifar_gen", base_channels=8, channel_mult=(1, 2), num_res_blocks=1,
    ...     attention_resolutions=(16,), num_train_timesteps=10, resnet_groups=4,
    ... ).eval()
    >>> scheduler = DDPMScheduler(num_train_timesteps=10)
    >>> out = model.generate(scheduler, n_samples=4, num_inference_steps=2)
    >>> out.samples.shape
    (4, 3, 32, 32)
    """

    @lucid.no_grad()
    def generate(
        self,
        scheduler: DiffusionScheduler,
        *,
        n_samples: int = 1,
        num_inference_steps: int | None = None,
        generator_shape: tuple[int, ...] | None = None,
        return_intermediates: bool = False,
        device: str | None = None,
    ) -> GenerationOutput:
        r"""Sample ``n_samples`` images via the reverse diffusion process.

        Parameters
        ----------
        scheduler : DiffusionScheduler
            Already-constructed scheduler (DDPM, DDIM, etc.).  Encapsulates
            the noise schedule and the per-step update rule.
        n_samples : int, optional, keyword-only, default=1
            Batch size of the generated output.
        num_inference_steps : int or None, optional, keyword-only
            If ``None``, the scheduler's ``timesteps`` are used as-is;
            otherwise ``scheduler.set_timesteps(num_inference_steps, ...)``
            is called first to (re)build the timestep schedule.
        generator_shape : tuple[int, ...] or None, optional, keyword-only
            Per-sample tensor shape, ``(C, H, W)``.  When omitted,
            defaults to ``(in_channels, H, W)`` derived from
            ``self.config``.
        return_intermediates : bool, optional, keyword-only, default=False
            If ``True``, every per-step sample is recorded and returned
            in :attr:`GenerationOutput.intermediates`.
        device : str or None, optional, keyword-only, default=None
            Device to allocate the initial Gaussian noise, the timestep
            batch and the scheduler's timesteps on.  ``None`` follows the
            model's own parameters, so ``model.to("metal").generate(...)``
            samples on Metal; an explicit value still wins.

        Returns
        -------
        GenerationOutput
            ``.samples`` is the final ``(n_samples, C, H, W)`` batch;
            ``.intermediates`` is populated when ``return_intermediates``
            is ``True``.

        Raises
        ------
        RuntimeError
            If ``generator_shape`` is ``None`` and the model lacks a
            ``config`` with ``sample_size`` / ``in_channels`` fields.

        Notes
        -----
        Decorated with :func:`lucid.no_grad` — sampling never builds an
        autograd graph.  Standard reverse-process loop:

        1. Draw :math:`x_T \sim \mathcal{N}(0, I)`.
        2. For each ``t`` in ``scheduler.timesteps`` (descending):
           run the model forward, then apply
           ``scheduler.step(model_pred, t, x_t)`` to obtain :math:`x_{t-1}`.

        Examples
        --------
        >>> model = AutoModelForImageGeneration.from_pretrained("ddpm_cifar_gen")  # doctest: +SKIP
        >>> scheduler = DDPMScheduler(num_train_timesteps=1000)  # doctest: +SKIP
        >>> out = model.generate(scheduler, n_samples=4, num_inference_steps=50,
        ...                      device="cpu")  # doctest: +SKIP
        >>> out.samples.shape  # doctest: +SKIP
        (4, 3, 32, 32)
        """
        from lucid.models._output import GenerationOutput
        from lucid.models._utils import _generative
        from lucid.models._utils._common import host_ints

        module = cast(nn.Module, self)
        # A hard "cpu" default drew the noise off-device for any model that
        # had been moved to Metal, so the first forward raised.
        device = _generative.resolve_generation_device(module, device)

        if num_inference_steps is not None:
            scheduler.set_timesteps(num_inference_steps, device=device)

        # Resolve image shape from the config when caller doesn't override.
        if generator_shape is None:
            cfg = getattr(self, "config", None)
            if cfg is None:
                raise RuntimeError(
                    "DiffusionMixin.generate needs either generator_shape or a "
                    "model.config with sample_size / in_channels fields."
                )
            sample_size = getattr(cfg, "sample_size", None)
            in_channels = getattr(cfg, "in_channels", None)
            if sample_size is None or in_channels is None:
                raise RuntimeError("model.config must provide sample_size and in_channels")
            if isinstance(sample_size, tuple):
                H, W = int(sample_size[0]), int(sample_size[1])
            else:
                H = W = int(sample_size)
            generator_shape = (int(in_channels), H, W)

        sample = _generative.start_noise(module, (n_samples, *generator_shape), device)

        intermediates: list[Tensor] = []
        # Schedulers keep their timesteps on the sampling device; read them
        # back once rather than syncing on every step.
        for t_int in host_ints(scheduler.timesteps):
            t_batch = lucid.tensor([t_int] * n_samples, device=device).long()
            output = module(sample, t_batch)
            model_pred = output.sample if hasattr(output, "sample") else output
            sample = scheduler.step(cast(Tensor, model_pred), t_int, sample)
            if return_intermediates:
                intermediates.append(sample)

        return GenerationOutput(
            samples=sample, intermediates=tuple(intermediates) if return_intermediates else None
        )


# Re-import for the inner ``Scheduler`` forward reference above — the
# scheduler module imports lucid.nn.functional which transitively pulls in
# this mixin module, so we must keep the import lazy (inside generate).
