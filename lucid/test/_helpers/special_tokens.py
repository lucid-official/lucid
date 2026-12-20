"""Special-token overrides for a text model built on a shrunk vocabulary.

A text config holds ``bos`` / ``eos`` / ``pad`` ids to its vocabulary
(``check_token_ids``).  GPT-2 publishes ``bos = eos = 50256``, the last row of
its 50257-token table, so a test that shrinks ``vocab_size`` to 32 or 64 has no
such row and says so.
"""

from collections.abc import Mapping

#: GPT-2 with no ``bos`` / ``eos``.  ``eos_token_id=None`` is also what the old
#: default amounted to: ``generate`` stops a row on a sampled ``eos``, and an id
#: past the table is never sampled.  Merge it into the overrides of a
#: ``gpt2_*`` factory (``{**_SIZES, **NO_SPECIAL_TOKENS}``); the other text
#: families already default both to ``None``, T5 (``eos = 1``) apart.
NO_SPECIAL_TOKENS: Mapping[str, None] = {"bos_token_id": None, "eos_token_id": None}
