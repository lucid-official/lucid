"""Auto classes — task-aware generic model / config loaders.

Each ``AutoModelFor{Task}`` is a thin shell that delegates to the registry,
filtered by ``_task``.  The filter is the whole mechanism: a backbone and the
head built on it are *separate* registry entries under separate names, so
``AutoModel`` resolves ``resnet_50`` to ``ResNet`` and
``AutoModelForImageClassification`` resolves ``resnet_50_cls`` to
``ResNetForImageClassification``.  Asking one Auto type for the other's name
is refused rather than coerced, and the refusal names the entry that fits.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, TYPE_CHECKING

from lucid.models._checkpoint import Checkpoint, Family, load_registered, unknown_source
from lucid.models._config_file import is_hub_document, load_hub, read_document, require_known_fields

if TYPE_CHECKING:
    from lucid.models._base import ModelConfig, PretrainedModel


class _BaseAutoClass:
    r"""Internal mixin shared by every public ``AutoModelFor*`` shell.

    Concrete subclasses set a single class variable, ``_task``, naming the
    task tag (``"image-classification"``, ``"language-modeling"``, …).  The shared
    :meth:`from_pretrained` implementation then resolves a registered model
    name (or a local directory) through the registry and verifies that the
    registry entry's declared task matches ``_task``.

    Attributes
    ----------
    _task : ClassVar[str]
        Task tag every subclass must override.  Used to gate registry
        lookups so that, for example, ``AutoModelForLanguageModeling``
        refuses to return an image-classification head.

    Notes
    -----
    This class is **not** part of the public API — instantiating it raises
    ``EnvironmentError`` and even subclasses are not meant to be
    constructed.  Use the documented ``AutoModelFor*.from_pretrained(...)``
    class method instead.
    """

    _task: ClassVar[str]

    def __init__(self) -> None:
        raise EnvironmentError(
            f"{type(self).__name__} cannot be instantiated. "
            f"Use {type(self).__name__}.from_pretrained(...)."
        )

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str,
        *,
        strict: bool = True,
        ignore_mismatched_sizes: bool = False,
        **config_overrides: object,
    ) -> PretrainedModel:
        r"""Resolve a name or local checkpoint directory and return a model.

        Two input modes are supported:

        1. **Registered model name** (e.g. ``"resnet_50"``) — looked up in
           the global registry.  The registry entry's ``_task`` must equal
           ``cls._task``; otherwise a :class:`ValueError` is raised.  The
           factory is then invoked with ``pretrained=True``.
        2. **Local directory** containing ``config.json`` and either
           ``model.safetensors`` or ``weights.lucid``.  The directory is
           dispatched to :func:`_load_from_directory`, which parses
           ``model_type`` from the config and finds the matching registry
           entry under the requested task; a hub folder is built by the
           factory publishing its weights, which must be of that task.

        Parameters
        ----------
        name_or_path : str
            Either a registered model name (case-insensitive, ``-`` and
            ``_`` interchangeable) or a path to a directory written by
            :meth:`PretrainedModel.save_pretrained`.
        strict : bool, optional, keyword-only, default=True
            Refuse keys missing or unexpected (a backbone/task-model head excepted),
            else warn.  No effect on a registered name without ``config_overrides``.
        ignore_mismatched_sizes : bool, optional, keyword-only, default=False
            A weight whose shape differs from the checkpoint's is an error; with
            ``True`` it keeps the initialisation the model was built with instead, and
            a warning names it -- a transfer head (``num_classes=10``) loads every
            other weight and starts fresh.
        **config_overrides : object
            Config fields to change before the model is built.  Only fields of the
            resolved model's config are accepted; an unknown one raises ``TypeError``.

        Returns
        -------
        PretrainedModel
            A fully constructed concrete subclass with weights loaded.

        Raises
        ------
        ValueError
            If the name is unknown, or the registered task does not match
            ``cls._task``.
        FileNotFoundError
            If a local directory is supplied but ``config.json`` /
            ``weights`` files are absent.
        RuntimeError
            If the checkpoint does not fit the model; the message gives the count and
            the first few weights of each kind of mismatch.
        TypeError
            If ``config_overrides`` names a field the config does not have.

        Notes
        -----
        The lookup is performed by :func:`_registry_lookup` and uses
        ``_normalize`` so case and hyphen / underscore differences are
        ignored.  When a near-match is found, the error message includes
        up to three Levenshtein-near suggestions.

        Examples
        --------
        >>> from lucid.models import AutoModelForImageClassification
        >>> model = AutoModelForImageClassification.from_pretrained(  # doctest: +SKIP
        ...     "resnet_50_cls"
        ... )
        >>> type(model).__name__  # doctest: +SKIP
        'ResNetForImageClassification'
        """
        from lucid.models._registry import _registry_lookup, is_model

        path = Path(name_or_path)
        if path.is_dir():
            return _load_from_directory(
                cls._task,
                path,
                strict=strict,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
                config_overrides=config_overrides,
            )

        if not is_model(name_or_path):
            raise unknown_source(name_or_path)

        entry = _registry_lookup(name_or_path, task=cls._task)
        return load_registered(
            entry.factory,
            name_or_path,
            config_overrides,
            strict=strict,
            ignore_mismatched_sizes=ignore_mismatched_sizes,
        )


def _load_from_directory(
    task: str,
    path: Path,
    *,
    strict: bool,
    ignore_mismatched_sizes: bool,
    config_overrides: Mapping[str, object],
) -> PretrainedModel:
    r"""Reconstruct a model from a ``config.json`` + weights directory.

    Two-step strategy:

    1. Parse ``model_type`` from ``config.json`` to identify the family.
    2. Find the registry entry whose ``(task, model_type)`` match and whose
       class is one of the saved ``architectures`` (see
       :func:`lucid.models._registry._registry_resolve_saved`).  A directory
       without ``architectures`` takes the first entry for the pair.

    Parameters
    ----------
    task : str
        Task tag the caller's Auto class requires (e.g.
        ``"image-classification"``).
    path : pathlib.Path
        Directory containing ``config.json`` and a weights file.
    strict : bool, keyword-only
        Whether missing and unexpected keys are errors.
    ignore_mismatched_sizes : bool, keyword-only
        Keep the fresh initialisation of a weight whose shape differs from the
        checkpoint's, instead of failing.
    config_overrides : Mapping[str, object], keyword-only
        Fields of the saved config to change before the model is built.

    Returns
    -------
    PretrainedModel
        A fresh model populated with the on-disk state dict.

    Raises
    ------
    FileNotFoundError
        If ``config.json`` or neither weights file (``model.safetensors``
        or ``weights.lucid``) exist under ``path``.
    ValueError
        If ``config.json`` is malformed, ``model_type`` is missing, or no
        registered entry matches the ``(task, model_type)`` pair.
    TypeError
        If the matching model class fails to declare ``config_class`` or
        the weights file does not contain a state-dict.

    Notes
    -----
    ``model.safetensors`` is preferred over ``weights.lucid``.
    """
    checkpoint = Checkpoint.open(path)
    if is_hub_document(checkpoint.document):
        return checkpoint.load_for_task(
            task, config_overrides, strict=strict, ignore_mismatched_sizes=ignore_mismatched_sizes
        )
    model_type = checkpoint.document.get("model_type")
    if not isinstance(model_type, str):
        raise TypeError(f"{checkpoint.config_file} must declare 'model_type' (string)")
    return checkpoint.load_into(
        _saved_class(task, model_type, checkpoint.architectures),
        config_overrides,
        strict=strict,
        ignore_mismatched_sizes=ignore_mismatched_sizes,
    )


def _saved_class(
    task: str, model_type: str, architectures: Sequence[str] | None
) -> type[PretrainedModel]:
    """The class an Auto class of ``task`` builds for a saved directory.

    A task model's directory holds its family's backbone, so the backbone's Auto
    class takes it and leaves the head out, with a warning.
    """
    from lucid.models._registry import _registry_resolve_saved

    family = Family.of(model_type)
    if (
        task == "base"
        and family.backbone is not None
        and family.saved_task(architectures) is not None
    ):
        return family.backbone
    entry = _registry_resolve_saved(task, model_type, architectures)
    if entry.model_class is not None:
        # Fast path: instantiate directly — no factory call needed.
        return entry.model_class
    # Fallback: call factory once to discover the concrete class, then
    # rebuild with the saved config so dimensions match the checkpoint.
    return type(entry.factory(pretrained=False))


class AutoConfig:
    r"""Generic config loader — return the :class:`ModelConfig` for any name.

    Use this when you only need the hyper-parameter dataclass for a
    registered model, without paying the cost of allocating its weights.
    Typical applications: introspecting layer widths, building parity
    tests, or feeding the config into a custom training loop.

    Notes
    -----
    :class:`AutoConfig` is not instantiable — call
    :meth:`AutoConfig.from_pretrained` directly.  Resolution has two
    fast paths:

    1. If the registry entry carries a ``default_config`` (recommended
       for all Phase 1+ registrations), that config object is returned
       immediately — zero model construction.
    2. Otherwise, the factory is invoked with ``pretrained=False`` and the
       returned model's ``.config`` is read; no checkpoint is downloaded.

    Local directories are also accepted: ``config.json`` is parsed and a
    matching ``ModelConfig`` subclass is reconstructed via
    :meth:`ModelConfig.from_dict`.  For a folder downloaded from the
    ``lucid-dl`` hub it is the config the publishing factory builds for
    the folder's weight tag, as ``pretrained=True`` would.

    Examples
    --------
    >>> from lucid.models import AutoConfig
    >>> cfg = AutoConfig.from_pretrained("resnet_50")
    >>> cfg.model_type
    'resnet'
    >>> cfg.num_classes
    1000
    """

    def __init__(self) -> None:
        raise EnvironmentError(
            "AutoConfig cannot be instantiated. Use AutoConfig.from_pretrained(...)."
        )

    @classmethod
    def from_pretrained(cls, name_or_path: str) -> ModelConfig:
        r"""Return the :class:`ModelConfig` for ``name_or_path``.

        Parameters
        ----------
        name_or_path : str
            Registered model name (e.g. ``"vit_base_16"``) or a directory
            saved by :meth:`PretrainedModel.save_pretrained`.

        Returns
        -------
        ModelConfig
            The default configuration dataclass for that family (no
            weights are downloaded or instantiated).

        Raises
        ------
        ValueError
            If the name is unknown to the registry.
        FileNotFoundError
            If a directory path is supplied but ``config.json`` is absent.

        Notes
        -----
        Resolution order:

        1. ``default_config`` fast path — O(1) when the registry entry
           pre-declared one at ``@register_model`` time.
        2. Factory fallback — invokes the factory with ``pretrained=False``
           and reads ``.config`` off the resulting model.  Still allocates
           parameters, but no checkpoint download.

        Examples
        --------
        >>> from lucid.models import AutoConfig
        >>> cfg = AutoConfig.from_pretrained("bert_base")
        >>> cfg.hidden_size
        768
        """
        from lucid.models._registry import _REGISTRY, _normalize, is_model

        path = Path(name_or_path)
        if path.is_dir():
            return _load_config_from_directory(path)

        if not is_model(name_or_path):
            raise unknown_source(name_or_path)

        # Fast path: default_config pre-registered, no model instantiation.
        entry = _REGISTRY.get(_normalize(name_or_path))
        if entry is not None and entry.default_config is not None:
            return entry.default_config

        # Fallback: build the model (pretrained=False) and return its config.
        from lucid.models._registry import model_entrypoint

        model = model_entrypoint(name_or_path)(pretrained=False)
        return model.config


def _load_config_from_directory(path: Path) -> ModelConfig:
    r"""Reconstruct a :class:`ModelConfig` from a ``config.json`` directory.

    Parameters
    ----------
    path : pathlib.Path
        Directory containing a ``config.json`` produced by
        :meth:`ModelConfig.save`.

    Returns
    -------
    ModelConfig
        Concrete config subclass matching the on-disk ``model_type``.

    Raises
    ------
    FileNotFoundError
        If ``config.json`` is absent.
    ValueError
        If the JSON is malformed, ``model_type`` is missing, or no
        registered entry matches the declared ``model_type``.
    TypeError
        If the matching model class has no ``config_class`` attribute.

    Notes
    -----
    Fast path uses ``default_config`` from the registry entry to discover
    the config class without instantiating the model.  Fallback calls the
    factory with ``pretrained=False`` once just to identify the config
    class, then re-parses the saved JSON through ``from_dict``.
    """
    from lucid.models._registry import _REGISTRY

    cfg_file = path / "config.json"
    cfg_dict = read_document(cfg_file)
    if is_hub_document(cfg_dict):
        return load_hub(cfg_dict, cfg_file)[1].config
    model_type = cfg_dict.get("model_type")
    if not isinstance(model_type, str):
        raise TypeError(f"{cfg_file} must declare 'model_type' (string)")

    # Fast path: find an entry with a matching model_type and use its
    # default_config if present.
    for entry in _REGISTRY.values():
        if entry.model_type == model_type and entry.default_config is not None:
            require_known_fields(cfg_dict, type(entry.default_config), cfg_file)
            return type(entry.default_config).from_dict(cfg_dict)

    # Fallback: call factory to get the config class, then parse.
    matching = [e for e in _REGISTRY.values() if e.model_type == model_type]
    if not matching:
        raise ValueError(f"No model registered for model_type={model_type!r}")
    template = matching[0].factory(pretrained=False)
    cc_dir = type(template).config_class
    if cc_dir is None:
        raise TypeError(f"{type(template).__name__} must set config_class before loading")
    require_known_fields(cfg_dict, cc_dir, cfg_file)
    return cc_dir.from_dict(cfg_dict)


class AutoModel(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads the *backbone* of any family.

    "Backbone" means the family base class with no task head attached
    (e.g. ``ResNet``, not ``ResNetForImageClassification``).  Use this
    when you want raw feature outputs or intend to attach a custom head
    on top.

    Notes
    -----
    A directory saved from a task model of a family with a backbone loads as that
    backbone: the head is left out, and a warning names it.

    Each registered model carries a ``_task`` tag; this class filters on
    ``_task == "base"``.  A given name can resolve to different classes
    under different ``AutoModelFor*`` shells — for example,
    ``AutoModel`` resolves to the bare backbone (``ResNet``) whereas
    ``AutoModelForImageClassification.from_pretrained("resnet_50_cls")``
    returns ``ResNetForImageClassification``.  The two are separate
    registry entries, and only the classifier has published weights.

    Examples
    --------
    A classifier's backbone is not published on its own — the weights
    were trained with the head and are kept with it — so asking for one
    is refused, and the refusal names the factory that has them rather
    than handing back a model that is "pretrained" and random.

    >>> from lucid.models import AutoModel
    >>> AutoModel.from_pretrained("resnet_50")
    Traceback (most recent call last):
        ...
    NotImplementedError: No pretrained weights are published for ``resnet_50``; ``resnet_50(pretrained=True)`` cannot be honoured.  Use ``resnet_50_cls`` for the checkpointed variant.  Weights are published for ...

    Families whose backbone *is* checkpointed load through the same call;
    ``gpt`` is one. For an architecture without weights, build it
    directly instead:

    >>> import lucid
    >>> from lucid.models import create_model
    >>> backbone = create_model("resnet_50").eval()
    >>> type(backbone).__name__
    'ResNet'
    >>> backbone(lucid.randn(1, 3, 224, 224)).last_hidden_state.shape
    (1, 2048, 7, 7)
    """

    _task: ClassVar[str] = "base"


class AutoModelForImageClassification(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a registered image classifier.

    The Auto* family lets you write framework-agnostic code that picks
    the right model at runtime — given a model name string, Lucid looks
    up the registry, verifies the model's declared task matches, and
    returns the concrete subclass with weights loaded.

    Notes
    -----
    Each registered model declares a class-level
    ``_task: ClassVar[str]``.  This Auto class restricts lookups to
    entries tagged ``"image-classification"`` and raises
    :class:`ValueError` on mismatch — preventing accidental loads of a
    detection backbone or a language model as a classifier.

    The returned object is a concrete subclass such as
    ``ResNetForImageClassification`` or ``ViTForImageClassification``;
    its ``forward(images)`` returns an :class:`ImageClassificationOutput`
    with ``logits`` of shape ``(B, num_classes)``.

    Examples
    --------
    >>> from lucid.models import AutoModelForImageClassification
    >>> model = AutoModelForImageClassification.from_pretrained("resnet_50_cls")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'ResNetForImageClassification'
    >>> import lucid
    >>> out = model(lucid.randn(1, 3, 224, 224))  # doctest: +SKIP
    >>> out.logits.shape  # doctest: +SKIP
    (1, 1000)
    """

    _task: ClassVar[str] = "image-classification"


class AutoModelForObjectDetection(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a registered object detector.

    Resolves names like ``"faster_rcnn"`` / ``"detr_resnet50"`` /
    ``"yolo_v3"`` to their concrete ``{Family}ForObjectDetection``
    subclass.

    Notes
    -----
    The detector forward returns an :class:`ObjectDetectionOutput` with
    ``logits`` (class scores per proposal / query) and ``pred_boxes``
    (predicted box coordinates).  Two-stage detectors additionally
    populate ``proposals`` so postprocessing can be reconstructed from
    the output alone.

    Examples
    --------
    >>> from lucid.models import AutoModelForObjectDetection
    >>> model = AutoModelForObjectDetection.from_pretrained("detr_resnet50")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'DETRForObjectDetection'
    """

    _task: ClassVar[str] = "object-detection"


class AutoModelForSemanticSegmentation(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a semantic-segmentation model.

    Resolves names like ``"fcn_resnet50"`` / ``"unet"`` /
    ``"maskformer_resnet50"`` to their concrete
    ``{Family}ForSemanticSegmentation`` subclass.

    Notes
    -----
    The forward returns a :class:`SemanticSegmentationOutput` whose
    ``logits`` carry per-pixel class scores of shape
    ``(B, num_classes, H, W)``.

    Examples
    --------
    >>> from lucid.models import AutoModelForSemanticSegmentation
    >>> model = AutoModelForSemanticSegmentation.from_pretrained("fcn_resnet50")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'FCNForSemanticSegmentation'
    """

    _task: ClassVar[str] = "semantic-segmentation"


class AutoModelForLanguageModeling(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a language model.

    Covers the masked, causal and sequence-to-sequence objectives, which
    were three tasks until they were recognised as one — each trains a
    language model, and what differs is which positions are visible when
    a token is predicted.

    Notes
    -----
    The three objectives keep their own output types
    (:class:`MaskedLMOutput`, :class:`CausalLMOutput`,
    :class:`Seq2SeqLMOutput`), and **the forward signatures are not
    interchangeable** — an encoder-decoder model requires
    ``decoder_input_ids`` as a second positional argument where a causal
    model takes only ``input_ids``.  This class resolves a name to a
    class; it does not promise you can call two of them the same way.
    See :mod:`lucid.models._tasks`.

    Examples
    --------
    >>> from lucid.models import AutoModelForLanguageModeling
    >>> model = AutoModelForLanguageModeling.from_pretrained("gpt_lm")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'GPTLMHeadModel'
    """

    _task: ClassVar[str] = "language-modeling"


class AutoModelForSequenceClassification(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a sentence-level classifier.

    Resolves to ``{Family}ForSequenceClassification`` for GLUE / sentiment
    / NLI fine-tunes across BERT / GPT / GPT-2 / RoFormer / Transformer.

    Notes
    -----
    The forward returns an output whose ``logits`` are shaped
    ``(B, num_labels)``.  Each backbone wraps a pooled representation
    (CLS for BERT-style, last non-pad token for GPT-style) through a
    Linear classifier head.

    Examples
    --------
    >>> from lucid.models import AutoModelForSequenceClassification
    >>> model = AutoModelForSequenceClassification.from_pretrained("bert_base_cls")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'BERTForSequenceClassification'
    """

    _task: ClassVar[str] = "sequence-classification"


class AutoModelForTokenClassification(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a per-token classifier.

    Resolves to ``{Family}ForTokenClassification`` for NER / POS-tagging
    fine-tunes across BERT / RoFormer / Transformer.

    Notes
    -----
    The forward returns ``logits`` of shape ``(B, T, num_labels)`` and is
    trained against ``(B, T)`` label tensors: cross-entropy per token, or
    mean squared error when ``num_labels`` is 1, over the positions whose
    label is not ``-100``.

    Examples
    --------
    >>> from lucid.models import AutoModelForTokenClassification
    >>> model = AutoModelForTokenClassification.from_pretrained("bert_base_token_cls")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'BERTForTokenClassification'
    """

    _task: ClassVar[str] = "token-classification"


class AutoModelForImageGeneration(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads an image-generation model.

    Resolves names like ``"vae_gen"`` / ``"ddpm_cifar_gen"`` /
    ``"ncsn_cifar_gen"`` to their concrete ``{Family}ForImageGeneration``
    subclass — VAE / DDPM / NCSN today, future flow models tomorrow.

    Notes
    -----
    All ``ForImageGeneration`` subclasses expose a ``generate(...)``
    method (via :class:`DiffusionMixin` for diffusion models, or a
    family-specific method for VAEs).  See
    :class:`GenerationOutput` for the structure of the returned samples.

    Examples
    --------
    >>> from lucid.models import AutoModelForImageGeneration
    >>> model = AutoModelForImageGeneration.from_pretrained("ddpm_cifar_gen")  # doctest: +SKIP
    >>> type(model).__name__  # doctest: +SKIP
    'DDPMForImageGeneration'
    """

    _task: ClassVar[str] = "image-generation"


class AutoModelForWorldModeling(_BaseAutoClass):
    r"""Auto-dispatching wrapper that loads a world model.

    Resolves names like ``"planet_world_model"`` to their concrete
    ``{Family}ForWorldModeling`` subclass.

    A world model here is a *latent dynamics* model: it consumes a
    trajectory of observations and actions and predicts how the latent
    state evolves, rather than mapping one input to one label.  Its
    forward therefore takes two sequences, not a single tensor.

    Notes
    -----
    All ``ForWorldModeling`` subclasses expose ``observe(...)`` — filter a
    trajectory into posterior states — and ``imagine(...)`` — roll the
    dynamics forward from a state with no observations at all.  The second
    is what planning and policy learning are built on: it is a forward pass
    over the model's own parameters, with no environment involved.

    Examples
    --------
    Only ``diamond_world_model`` has published weights; the PlaNet and
    Dreamer entries are architectures without checkpoints, so asking for
    one is refused rather than answered with random parameters.

    >>> from lucid.models import AutoModelForWorldModeling
    >>> AutoModelForWorldModeling.from_pretrained("planet_world_model")
    Traceback (most recent call last):
        ...
    NotImplementedError: No pretrained weights are published for ``planet_world_model``; ``planet_world_model(pretrained=True)`` cannot be honoured.  No model of the ``planet`` family publishes weights.

    Build one directly to work with the architecture itself:

    >>> from lucid.models import create_model
    >>> model = create_model("planet_world_model")
    >>> type(model).__name__
    'PlaNetForWorldModeling'
    """

    _task: ClassVar[str] = "world-modeling"
