"""What a prompt-learning method learns: the module that turns virtual-token ids into a prompt."""

import enum
from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar, Literal, Self

import lucid
import lucid.nn as nn
from lucid._tensor.tensor import Tensor
from lucid.peft._config import PeftConfig, PeftType, PromptLearningConfig, TaskType


class _Injection(enum.StrEnum):
    """Where a method's prompt enters the model."""

    #: As rows in front of the input embeddings (prompt tuning, p-tuning).
    EMBEDDINGS = "embeddings"
    #: As keys and values in front of every attention layer's (prefix tuning).
    KEY_VALUES = "key_values"


#: Which row block each layer of an encoder-decoder's decoder reads from a prefix of ``L`` layers
#: (``2 x L`` blocks of rows, keys and values alternating): ``"reference"``, the reference's, gives
#: layer ``j`` block ``2j mod L``; ``"per_layer"``, that of the adapters this library saved up to
#: 3.17.0, gives it block ``j``.
type _LayerOrder = Literal["reference", "per_layer"]


def _shares_decoder_layers(config: PeftConfig) -> bool:
    """Whether ``config``'s prompt is a prefix that the reference shares out over a decoder's layers.

    An encoder-decoder's prefix of two submodules.  The task says which layout the model is hooked
    in; the count alone does not, as a single stack may carry it too.
    """
    return (
        isinstance(config, PromptLearningConfig)
        and config.peft_type == PeftType.PREFIX_TUNING
        and config.task_type == TaskType.SEQ_2_SEQ_LM
        and config.num_transformer_submodules != 1
    )


class _PromptEncoder(nn.Module, ABC):
    """The learned part of one prompt-learning adapter.

    A subclass owns an ``embedding`` of one row per virtual token and
    whatever maps its rows to the prompt (nothing, a projection, an MLP or
    LSTM).  Built for a trainable adapter it holds the whole map; built for
    an adapter that is only used (``inference_mode``) it holds ``embedding``
    alone, whose rows *are* the prompt — which is also what an adapter file
    stores, so a file written from a trainable adapter holds the mapped
    prompt and loads into the inference form.
    """

    #: Where this method's prompt enters the model.
    injection: ClassVar[_Injection]
    #: Whether the prompt depends on the task each batch row belongs to (``task_ids``).
    per_task: ClassVar[bool] = False
    #: How the prefix is shared out over the layers.  The tuner sets ``"reference"`` where
    #: :func:`_shares_decoder_layers` holds; an encoder pickled without it predates that order.
    layer_order: _LayerOrder = "per_layer"
    #: The tensors an adapter file holds, by the encoder's own key and the file's: the prompt
    #: always, and whatever else the method keeps beside it.
    stored: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"embedding.weight": "prompt_embeddings"}
    )

    embedding: nn.Embedding

    @classmethod
    @abstractmethod
    def from_config(cls, config: PromptLearningConfig, word_embeddings: nn.Module | None) -> Self:
        """The encoder for ``config``; ``word_embeddings`` is the model's token table, when the method reads it."""

    @property
    @abstractmethod
    def stores_prompt(self) -> bool:
        """Whether ``embedding.weight`` is the prompt itself (nothing maps it)."""

    @property
    def num_embeddings(self) -> int:
        """How many virtual tokens the encoder produces."""
        return int(self.embedding.num_embeddings)

    def indices(self) -> Tensor:
        """The virtual-token ids ``(1, num_embeddings)`` the encoder is called with."""
        ids = lucid.arange(self.num_embeddings, device=self.embedding.weight.device.type)
        return ids.long().reshape(1, self.num_embeddings)

    def prompts(self, batch: int, tasks: Tensor | None) -> Tensor:
        """The prompt of each of ``batch`` rows: ``(batch, num_embeddings, width)``.

        ``tasks`` is the task of each row, which a ``per_task`` encoder needs and the others
        do not read.
        """
        del tasks  # one prompt for every row
        prompt: Tensor = self(self.indices()).repeat(batch, 1, 1)
        return prompt

    def prompt_embeddings(self) -> Tensor:
        """The prompt as an adapter file stores it: ``(rows, width)``, one row per virtual token.

        A per-task encoder's is the shared prompt its tasks scale, which is what the file holds.
        """
        if self.per_task:
            shared: Tensor = self.embedding(self.indices())[0]
            return shared.detach()
        prompt: Tensor = self(self.indices())[0]
        return prompt.detach()
