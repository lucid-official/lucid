"""``PrefixTuningConfig``: the shared prompt fields plus the optional projection."""

from dataclasses import dataclass
from typing import ClassVar

from lucid.peft._config import PeftType, PromptLearningConfig, _Check, _check_bool, _optional_count


def _zero_or_none(name: str, value: object) -> str | None:
    if value is None or value == "zero":
        return value
    raise ValueError(f"`{name}` must be 'zero' or None, got {value!r}")


@dataclass
class PrefixTuningConfig(PromptLearningConfig, peft_type=PeftType.PREFIX_TUNING):
    r"""How :func:`lucid.peft.get_peft_model` adapts a model with prefix tuning.

    Prefix tuning (Li and Liang, 2021, arXiv:2101.00190) learns
    ``num_virtual_tokens`` key and value vectors for **every** attention layer
    and puts them in front of that layer's own, so the whole network can attend
    to them: ``num_virtual_tokens * 2 * num_layers * token_dim`` numbers.  With
    ``prefix_projection`` the vectors are produced from a smaller embedding by a
    two-layer MLP while training, which the paper found steadier; the file
    still stores the finished vectors.  An encoder-decoder model gets the prefix
    on the decoder's self-attention, so ``num_layers`` left out is the deeper
    stack's layer count when the config declares ``num_decoder_layers`` (Notes).

    Field names, their order, defaults and ``adapter_config.json`` are the reference adapter
    library's.

    Parameters
    ----------
    task_type, peft_type, auto_mapping, peft_version, base_model_name_or_path, revision, inference_mode
        As in :class:`~lucid.peft.PeftConfig`.
    num_virtual_tokens, token_dim, num_transformer_submodules, num_attention_heads, num_layers, modules_to_save
        As in :class:`~lucid.peft.PromptLearningConfig`, except that ``token_dim`` is the width of
        the model's attention — ``num_attention_heads`` times the head width its config declares
        (``head_dim``, ``num_key_value_heads``) — which is the hidden size for most models and not
        for one whose heads are wider (T5-3B, T5-11B).  Left out, it is read that way; given, it
        must agree with a declared attention, or ``ValueError`` names both widths.  (The reference
        library reads the hidden size, and fails on such a model unless ``token_dim`` is set to
        this width, the config derived here.)
    init_weights : {"zero"} or None, default=None
        ``"zero"`` starts the prefix at zeros (the output layer of the
        projection, when there is one) so the keys and values it adds are null.
    encoder_hidden_size : int, optional
        Width of the projection MLP's hidden layer; ``token_dim`` when omitted.
    prefix_projection : bool, default=False
        Produce the prefix through the projection MLP while training.

    Raises
    ------
    TypeError
        A field holds a value of the wrong type.

    Notes
    -----
    On an encoder-decoder the rows are shared out over the layers as the reference
    does it: of the :math:`L = ` ``num_layers`` pairs of key and value blocks,
    decoder layer :math:`j` reads pair :math:`2j \bmod L`.  For an even
    :math:`L` half the trained blocks are therefore never read.  Adapters this
    library saved up to 3.17.0 gave layer :math:`j` pair :math:`j` and keep it
    (:meth:`~lucid.peft.PeftModel.set_prefix_layer_order`).

    Examples
    --------
    >>> from lucid.peft import PrefixTuningConfig
    >>> config = PrefixTuningConfig(num_virtual_tokens=4, prefix_projection=True)
    >>> config.peft_type, config.prefix_projection
    (<PeftType.PREFIX_TUNING: 'PREFIX_TUNING'>, True)
    """

    _field_checks: ClassVar[dict[str, _Check]] = {
        "encoder_hidden_size": _optional_count,
        "prefix_projection": _check_bool,
        "init_weights": _zero_or_none,
    }

    init_weights: str | None = None
    encoder_hidden_size: int | None = None
    prefix_projection: bool = False
