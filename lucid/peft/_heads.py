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

#: While an adapter is being loaded, the heads its file holds; ``None`` otherwise.
_HEADS_IN_FILE: ContextVar[frozenset[str] | None] = ContextVar("_HEADS_IN_FILE", default=None)


@contextmanager
def _reading_heads(keys: Iterable[str]) -> Iterator[None]:
    """Offer only the task heads the adapter file of these ``keys`` holds the weights of.

    A file says which modules it trains in full; a head this release knows by one more
    name than the release that wrote the file is not made up for it.
    """
    pattern = re.compile(
        rf"(?:^|\.)({'|'.join((*CLASSIFIER_HEADS, *SPAN_HEADS))})"
        r"(?:\.dense|\.out_proj)?\.weight$"
    )
    found = frozenset(match[1] for key in keys if (match := pattern.search(key)))
    token = _HEADS_IN_FILE.set(found)
    try:
        yield
    finally:
        _HEADS_IN_FILE.reset(token)


def _offered(heads: tuple[str, ...]) -> tuple[str, ...]:
    """``heads`` as a wrapper adds them now: all, or those the file being loaded holds."""
    held = _HEADS_IN_FILE.get()
    return heads if held is None else tuple(head for head in heads if head in held)
