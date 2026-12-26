"""``CPTEmbedding``: the prompt of context-aware prompt tuning — token embeddings plus a bounded trainable delta."""

import math
from typing import ClassVar, Self, override

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid._tensor.tensor import Tensor
from lucid.nn.parameter import Parameter
from lucid.peft._config import PromptLearningConfig
from lucid.peft.tuners._ratio import _over_norm
from lucid.peft.tuners._support import _with_loss
from lucid.peft.tuners._prompt._encoder import _Injection, _PromptEncoder
from lucid.peft.tuners.cpt._config import CPTConfig
from lucid.peft.tuners.cpt._loss import _cpt_loss

#: The radius of a row that must not move: the projection leaves it at (almost) zero.
_MIN_EPSILON = 1e-10
#: Token types (modulo 4) whose delta trains: a template, an input, an output template.
_TRAINABLE_TYPES = (1, 2, 3)
_TEMPLATE_TYPES = (1, 3)
_INPUT_TYPE = 2
#: The width the epsilons are quoted for; they scale with the square root of the model's.
_REFERENCE_WIDTH = 2048


class CPTEmbedding(_PromptEncoder):
    r"""The prompt of CPT: frozen token embeddings plus a trainable delta kept near zero.

    Built to train it holds ``embedding`` (the model's embeddings of ``cpt_token_ids``, frozen)
    and ``delta_embedding`` (zeros).  Each call first projects every delta row onto the ball of
    radius :math:`\epsilon_t` — the input or template epsilon of its token type, times
    :math:`\sqrt{d/2048}` — writing the result back into the parameter (the optimiser steps from
    the projected value, as the reference's does), then returns ``embedding + delta``.  Only the
    deltas of types 1 to 3 (templates and inputs) receive a gradient.  Built for
    ``inference_mode`` it holds ``embedding`` alone, whose rows are the finished prompt.

    Parameters
    ----------
    config : CPTConfig
        The token ids and types, the epsilons, and ``token_dim`` set.
    word_embeddings : nn.Module
        The model's token table; its rows for ``cpt_token_ids`` start the prompt.

    Attributes
    ----------
    embedding : nn.Embedding
        ``(num_virtual_tokens, token_dim)``, never trained.
    delta_embedding : nn.Embedding or None
        The trainable offset; ``None`` for an inference adapter.

    Raises
    ------
    TypeError
        A trainable prompt is built from a table that is not an ``nn.Embedding``.

    Examples
    --------
    >>> import lucid
    >>> import lucid.nn as nn
    >>> from lucid.peft import CPTConfig
    >>> from lucid.peft.tuners.cpt import CPTEmbedding
    >>> config = CPTConfig(cpt_token_ids=[1, 2], cpt_tokens_type_mask=[2, 4], token_dim=8,
    ...                    task_type="CAUSAL_LM")
    >>> prompt = CPTEmbedding(config, nn.Embedding(5, 8))
    >>> prompt(lucid.arange(2).long()).shape
    (2, 8)
    >>> [p.requires_grad for p in prompt.parameters()]
    [False, True]
    """

    injection: ClassVar[_Injection] = _Injection.EMBEDDINGS

    delta_embedding: nn.Embedding | None
    update_mask: Tensor
    epsilon: Tensor

    def __init__(self, config: CPTConfig, word_embeddings: nn.Module | None) -> None:
        """Build the frozen embeddings (from ``word_embeddings``) and, to train, the zero delta."""
        super().__init__()
        self.config = config
        assert config.cpt_token_ids is not None and config.cpt_tokens_type_mask is not None
        assert config.token_dim is not None
        count = len(config.cpt_token_ids)
        self.embedding = nn.Embedding(count, config.token_dim)
        self.embedding.requires_grad_(False)
        self.delta_embedding = None
        if not config.inference_mode:
            if not isinstance(word_embeddings, nn.Embedding):
                raise TypeError("a CPT prompt starts from the model's nn.Embedding token table")
            ids = lucid.tensor(
                config.cpt_token_ids, dtype=lucid.int64, device=word_embeddings.weight.device.type
            )
            with lucid.no_grad():
                rows = word_embeddings(ids)
            self.embedding.weight = Parameter(rows.detach().clone().float(), requires_grad=False)
            self.delta_embedding = nn.Embedding(count, config.token_dim)
            with lucid.no_grad():
                self.delta_embedding.weight.copy_(lucid.zeros_like(self.delta_embedding.weight))
        self.set_updated_tokens()
        self.register_buffer("epsilon", self.get_epsilon(), persistent=False)

    def set_updated_tokens(self) -> None:
        """Mark the prompt rows whose delta trains, from the config's token types.

        Types 1 to 3 (modulo 4) are a template, an input and an output template; their rows of
        ``delta_embedding`` receive a gradient.  Outputs (type 4) and padding (type 0) do not.
        The mark is ``update_mask``, ``(num_virtual_tokens, 1)`` of zeros and ones, rebuilt from
        the config on each call.

        Examples
        --------
        >>> import lucid.nn as nn
        >>> from lucid.peft import CPTConfig
        >>> from lucid.peft.tuners.cpt import CPTEmbedding
        >>> config = CPTConfig(cpt_token_ids=[1, 2], cpt_tokens_type_mask=[2, 4], token_dim=8,
        ...                    task_type="CAUSAL_LM")
        >>> prompt = CPTEmbedding(config, nn.Embedding(5, 8))
        >>> prompt.set_updated_tokens()
        >>> prompt.update_mask.tolist()
        [[1.0], [0.0]]
        """
        config = self.config
        assert config.cpt_tokens_type_mask is not None
        update = [float(t > 0 and t % 4 in _TRAINABLE_TYPES) for t in config.cpt_tokens_type_mask]
        mask = lucid.tensor(update, dtype=lucid.float32, device=self.embedding.weight.device.type)
        self.register_buffer("update_mask", mask.reshape(-1, 1), persistent=False)

    def get_epsilon(self) -> Tensor:
        r"""The radius of each prompt row's ball: how far its delta may move.

        ``opt_projection_format_epsilon`` for a template token and ``opt_projection_epsilon``
        for an input token, each times :math:`\sqrt{d/2048}`; the other rows get a radius of
        almost zero.

        Returns
        -------
        Tensor
            ``(num_virtual_tokens,)``, on the prompt's device.

        Examples
        --------
        >>> import lucid.nn as nn
        >>> from lucid.peft import CPTConfig
        >>> from lucid.peft.tuners.cpt import CPTEmbedding
        >>> config = CPTConfig(cpt_token_ids=[1, 2], cpt_tokens_type_mask=[2, 4], token_dim=2048,
        ...                    opt_projection_epsilon=0.5, task_type="CAUSAL_LM")
        >>> CPTEmbedding(config, nn.Embedding(5, 2048)).get_epsilon()[0].item()
        0.5
        """
        config = self.config
        assert config.token_dim is not None and config.cpt_tokens_type_mask is not None
        scale = math.sqrt(config.token_dim / _REFERENCE_WIDTH)
        radii: list[float] = []
        for kind in config.cpt_tokens_type_mask:
            if kind > 0 and kind % 4 in _TEMPLATE_TYPES:
                radii.append(config.opt_projection_format_epsilon * scale)
            elif kind > 0 and kind % 4 == _INPUT_TYPE:
                radii.append(config.opt_projection_epsilon * scale)
            else:
                radii.append(_MIN_EPSILON)
        device = self.embedding.weight.device.type
        return lucid.tensor(radii, dtype=lucid.float32, device=device)

    def get_projection(self) -> Tensor:
        r"""The delta rows pulled back inside their balls (the parameter is not written).

        Each row :math:`\delta_t` times :math:`\epsilon_t / \max(\lVert\delta_t\rVert, \epsilon_t)`:
        a row inside its ball, a zero row included, is returned unchanged, one outside is
        rescaled to the radius.  :meth:`project`, which the forward calls, writes the result into
        ``delta_embedding``.  Computed without gradient.

        Returns
        -------
        Tensor
            ``(num_virtual_tokens, token_dim)``.

        Raises
        ------
        RuntimeError
            The adapter was built for inference and has no delta.

        Examples
        --------
        >>> import lucid.nn as nn
        >>> from lucid.peft import CPTConfig
        >>> from lucid.peft.tuners.cpt import CPTEmbedding
        >>> config = CPTConfig(cpt_token_ids=[1], token_dim=8, task_type="CAUSAL_LM")
        >>> CPTEmbedding(config, nn.Embedding(5, 8)).get_projection().shape
        (1, 8)
        """
        delta = self.delta_embedding
        if delta is None:
            raise RuntimeError("an inference CPT prompt has no delta_embedding to project")
        with lucid.no_grad():
            weight = delta.weight
            radius = self.epsilon.reshape(-1, 1)
            norm = (weight * weight).sum(dim=1, keepdim=True).sqrt()
            return weight * _over_norm(radius, lucid.maximum(norm, radius))

    @staticmethod
    def calculate_loss(
        base_model_output: object, labels: Tensor, cpt_type_mask: Tensor, config: CPTConfig
    ) -> object:
        r"""CPT's loss: next-token cross-entropy over the labelled positions, optionally decayed.

        ``labels`` and ``cpt_type_mask`` cover the whole call, the prompt's positions first; a
        position that is not an output token is ``-100`` in ``labels``.  Under
        ``config.opt_weighted_loss_type="decay"`` each earlier output segment of a row is weighted
        by a further ``config.opt_loss_decay_factor``.  The sum is divided by the number of
        labelled positions.

        Parameters
        ----------
        base_model_output : object
            What the model returned, with ``logits`` of shape ``(batch, positions, vocab)``.
        labels : Tensor
            ``(batch, positions)`` token ids, ``-100`` where no label is.
        cpt_type_mask : Tensor
            ``(batch, positions)`` token types.
        config : CPTConfig
            Read for the loss weighting.

        Returns
        -------
        object
            ``base_model_output`` with the scalar loss as its ``loss``: a copy for a dataclass
            (the library's outputs are frozen), otherwise the object itself.

        Raises
        ------
        TypeError
            ``base_model_output`` has no ``logits`` Tensor.
        ValueError
            The shapes of the three disagree, or no position is labelled (a refusal of this
            library's; a mean over no positions is not a number).

        Examples
        --------
        >>> import lucid
        >>> from types import SimpleNamespace
        >>> from lucid.peft import CPTConfig
        >>> from lucid.peft.tuners.cpt import CPTEmbedding
        >>> config = CPTConfig(cpt_token_ids=[1], task_type="CAUSAL_LM")
        >>> output = SimpleNamespace(logits=lucid.zeros(1, 3, 4))
        >>> labels = lucid.tensor([[-100, 2, 3]], dtype=lucid.int64)
        >>> types = lucid.tensor([[1, 4, 4]], dtype=lucid.int64)
        >>> round(CPTEmbedding.calculate_loss(output, labels, types, config).loss.item(), 4)
        1.3863
        """
        logits = getattr(base_model_output, "logits", None)
        if not isinstance(logits, Tensor):
            raise TypeError("CPT needs a model output with `logits`")
        labels, cpt_type_mask = labels.to(logits.device), cpt_type_mask.to(logits.device)
        sizes = tuple(logits.shape[:2])
        if tuple(labels.shape) != sizes or tuple(cpt_type_mask.shape) != sizes:
            raise ValueError(
                f"labels {tuple(labels.shape)} and cpt_type_mask {tuple(cpt_type_mask.shape)} "
                f"must be the (batch, positions) of the logits {tuple(logits.shape)}"
            )
        return _with_loss(base_model_output, _cpt_loss(logits, labels, cpt_type_mask, config))

    @override
    def requires_grad_(self, requires_grad: bool = True) -> Self:
        """Train (or freeze) the delta; the embeddings it offsets stay frozen."""
        super().requires_grad_(requires_grad)
        self.embedding.requires_grad_(False)
        return self

    @classmethod
    @override
    def from_config(cls, config: PromptLearningConfig, word_embeddings: nn.Module | None) -> Self:
        """The prompt for ``config``, started from ``word_embeddings``."""
        assert isinstance(config, CPTConfig)
        return cls(config, word_embeddings)

    @property
    @override
    def stores_prompt(self) -> bool:
        """``True`` for an inference adapter, whose ``embedding`` rows are the prompt."""
        return self.delta_embedding is None

    def project(self) -> None:
        """Pull every delta row back inside its ball and write that into the parameter."""
        delta = self.delta_embedding
        if delta is None:
            return
        with lucid.no_grad():
            delta.weight.copy_(self.get_projection())

    @override
    def forward(self, indices: Tensor) -> Tensor:
        """The prompt rows ``embedding + delta`` of the virtual-token ids ``indices``."""
        base: Tensor = self.embedding(indices)
        delta = self.delta_embedding
        if delta is None:
            return base
        self.project()
        masked = delta.weight * self.update_mask
        return base + F.embedding(indices, masked)
