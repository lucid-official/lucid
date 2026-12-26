"""Names of the task heads a model carries, by what they predict (private).

A head is the module that maps the trunk's hidden states to a task's output.
Two things need to know it by name: the wrapper of the task, which trains it
beside the adapter (``modules_to_save``), and a prompt in front of the input,
which has to cut its own rows off the head's input again.
"""

import re
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final

#: A classification head: ``classifier`` in most families, ``score`` in the causal ones, and the
#: ``pre_classifier`` that goes with a classifier.
CLASSIFIER_HEADS: Final = ("classifier", "score", "pre_classifier")
#: A span head: one start and one end logit per position.
SPAN_HEADS: Final = ("qa_outputs",)

#: A head that joined the list after adapters had been saved without it: a load adds it only
#: if the file holds its weights, so such an adapter computes what it did.
_ADDED_SINCE: Final = "pre_classifier"
#: While an adapter is being loaded, whether its file holds that head; ``None`` otherwise.
_FILE_HOLDS_IT: ContextVar[bool | None] = ContextVar("_FILE_HOLDS_IT", default=None)


@contextmanager
def _reading_heads(keys: Iterable[str]) -> Iterator[None]:
    """Load the adapter file of these ``keys`` without making up a head it does not hold."""
    # A layer or an ``nn.Sequential`` of them; ``pre_classifier.lora_A.weight`` is not the head.
    pattern = re.compile(rf"(?:^|\.){_ADDED_SINCE}(?:\.\d+)*\.weight$")
    token = _FILE_HOLDS_IT.set(any(pattern.search(key) for key in keys))
    try:
        yield
    finally:
        _FILE_HOLDS_IT.reset(token)


def _offered(heads: tuple[str, ...]) -> tuple[str, ...]:
    """``heads`` as a wrapper adds them now: all, or without the one the loaded file lacks."""
    if _FILE_HOLDS_IT.get() is not False:
        return heads
    return tuple(head for head in heads if head != _ADDED_SINCE)
