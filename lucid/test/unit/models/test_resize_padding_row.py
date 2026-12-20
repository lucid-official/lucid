"""A resized token table pads the row its config says, as a rebuild from that config would (LCD-1158).

``nn.Embedding(padding_idx=-1)`` is the table's last row, so a negative pad id means a different
row once the table has another size.  ``resize_token_embeddings`` used to copy ``padding_idx`` from
the old table (kept while it was still a row), which lost the from-the-end meaning: BERT with
``vocab_size=40, pad_token_id=-1`` padded row 39 before a shrink to 30, nothing after it (a rebuild
from the resized config pads row 29), and still row 39 after a grow to 50 (a rebuild: 49).  The pad
row was then neither zero nor gradient-masked.  A moved pad id (``pad_token_id=`` on the call) had
the same fault, at any size: with no new size the id went to the configs alone and the table kept
padding the old row.

The pad id lives in the config, so the owner is ``PretrainedModel._resized_padding``: the table's
padding row is the config's field resolved against the NEW row count, the rule the constructor
uses.  This file holds every family with a token table to it:

* ``padding_idx`` of the resized table is the one a model rebuilt from the resized config has,
  for a negative and a positive pad id, growing, shrinking, and rounding up (``pad_to_multiple_of``);
* the pad row is zero where the table makes it (past the old table), and every row the old table had
  keeps its values, a checkpoint's own pad row included;
* the gradient mask is the rebuild's: one train step leaves the pad row's gradient zero and no
  other row's;
* a family whose table has no padding row (GPT-2, T5) still has none, pad id or not;
* the three declarations a family keeps about the pad id -- the constructor, ``_token_padding_id``,
  the config's ``signed_token_ids`` -- cannot drift apart.
"""

import pytest

import lucid
import lucid.nn as nn
from lucid.models import PretrainedModel, create_model
from lucid.models._registry import _REGISTRY
from lucid.models.text.t5 import T5ForSeq2SeqLM

_V, _H = 40, 16
_SMALL = dict(
    vocab_size=_V,
    hidden_size=_H,
    num_hidden_layers=1,
    num_attention_heads=2,
    intermediate_size=32,
    max_position_embeddings=64,
)
_NO_IDS = dict(bos_token_id=None, eos_token_id=None)
# family -> overrides that shrink one of its factories (H11), and the id fields it needs unset.
_FAMILIES: dict[str, dict[str, object]] = {
    "bert": dict(_SMALL, **_NO_IDS),
    "roformer": dict(_SMALL, **_NO_IDS),
    "gpt2": dict(_SMALL, **_NO_IDS),
    "t5": dict(_SMALL, num_decoder_layers=1, head_dim=8, eos_token_id=None),
    "gpt": dict(_SMALL, **_NO_IDS),
    "transformer": dict(_SMALL, num_decoder_layers=1, **_NO_IDS),
}
#: family -> (a trunk factory, a wrapper factory): the wrapper holds the trunk's table, so a
#: resize through it has to plan two configs and still read the owner's.
_FACTORIES = {
    "bert": ("bert_base", "bert_base_mlm"),
    "roformer": ("roformer", "roformer_mlm"),
    "gpt2": ("gpt2_small", "gpt2_small_lm"),
    "t5": ("t5_small", "t5_small_seq2seq"),
}
#: Families whose table is built with ``padding_idx=config.pad_token_id`` (a negative id counts
#: from the end), and the ids they take.
_PADDED = {"bert", "roformer"}
_SIGNED_IDS = [-1, -3, 0, 5]
_UNSIGNED_IDS = [0, 5]

_GROW, _SHRINK = _V + 10, _V - 10


def _build(factory: str, **overrides: object) -> PretrainedModel:
    return create_model(factory, **{**_FAMILIES[_REGISTRY[factory].family], **overrides}).eval()


def _table(model: PretrainedModel) -> nn.Embedding:
    table = model.get_input_embeddings()
    assert isinstance(table, nn.Embedding)
    return table


def _rebuilt_table(model: PretrainedModel) -> nn.Embedding:
    """The table of a model built fresh from ``model``'s config: what the config says it is."""
    return _table(type(model)(model.config))


def _row(table: nn.Embedding, row: int) -> list[float]:
    return [float(v) for v in table.weight[row].tolist()]


def _zero_grad_rows(model: PretrainedModel, rows: int) -> set[int]:
    """Rows of the token table that one backward leaves with a zero gradient, every row looked up."""
    lucid.manual_seed(0)
    model.train()
    ids = lucid.arange(rows, dtype=lucid.int64).reshape(1, rows)
    if isinstance(model, T5ForSeq2SeqLM):
        loss = model(ids, labels=ids).loss
    else:
        hidden = model(ids).last_hidden_state
        loss = (hidden * lucid.randn(*hidden.shape)).sum()
    assert loss is not None
    model.zero_grad()
    loss.backward()
    grad = _table(model).weight.grad
    assert grad is not None
    return {r for r in range(rows) if float(grad[r].abs().sum().item()) == 0.0}


def _resolved(pad: int | None, rows: int) -> int | None:
    """What ``nn.Embedding(rows, padding_idx=pad)`` pads: a negative index counts from the end."""
    return pad if pad is None or pad >= 0 else pad + rows


_CASES = [
    (family, factory, pad)
    for family, ids in (
        ("bert", _SIGNED_IDS),
        ("roformer", _SIGNED_IDS),
        ("gpt2", _UNSIGNED_IDS),
        ("t5", _UNSIGNED_IDS),
    )
    for factory in _FACTORIES[family]
    for pad in ids
]
_CASE_IDS = [f"{factory}-pad{pad}" for _, factory, pad in _CASES]
_SIZES = pytest.mark.parametrize(
    ("new_n", "multiple"),
    [(_GROW, None), (_SHRINK, None), (None, 16), (_SHRINK, 16)],
    ids=["grow", "shrink", "round-up", "shrink-round-up"],
)


# ── the padding row is the rebuild's ───────────────────────────────────────────


@_SIZES
@pytest.mark.parametrize(("family", "factory", "pad"), _CASES, ids=_CASE_IDS)
def test_a_resized_table_pads_the_row_a_rebuild_from_its_config_pads(
    family: str, factory: str, pad: int, new_n: int | None, multiple: int | None
) -> None:
    model = _build(factory, pad_token_id=pad)

    table = model.resize_token_embeddings(new_n, pad_to_multiple_of=multiple)

    rows = table.num_embeddings
    assert model.config.vocab_size == rows
    assert table.padding_idx == _rebuilt_table(model).padding_idx
    assert table.padding_idx == (_resolved(pad, rows) if family in _PADDED else None)


@pytest.mark.parametrize("pad", _SIGNED_IDS)
def test_the_card_case_bert_minus_one_follows_the_last_row(pad: int) -> None:
    """``pad_token_id=-1``, 40 rows: row 39 before, 29 after a shrink to 30, 49 after a grow to 50."""
    model = _build("bert_base", pad_token_id=pad)
    assert _table(model).padding_idx == _resolved(pad, _V)
    shrunk = model.resize_token_embeddings(_V - 10)
    assert shrunk.padding_idx == _resolved(pad, _V - 10)
    grown = model.resize_token_embeddings(_V + 10)
    assert grown.padding_idx == _resolved(pad, _V + 10)


@pytest.mark.parametrize("family", sorted(_PADDED))
def test_a_pad_id_given_on_the_call_moves_the_padding_row(family: str) -> None:
    model = _build(_FACTORIES[family][1], pad_token_id=0)
    assert _table(model).padding_idx == 0

    moved = model.resize_token_embeddings(_SHRINK, pad_token_id=-2)
    assert moved.padding_idx == _SHRINK - 2 == _rebuilt_table(model).padding_idx

    dropped = model.resize_token_embeddings(_GROW, pad_token_id=None)
    assert dropped.padding_idx is None and _rebuilt_table(model).padding_idx is None


@pytest.mark.parametrize("tie", [True, False], ids=["tied", "untied"])
@pytest.mark.parametrize("family", sorted(_PADDED))
def test_a_pad_id_moved_at_the_same_size_moves_the_padding_row_and_nothing_else(
    family: str, tie: bool
) -> None:
    """``resize_token_embeddings(pad_token_id=...)`` with no new size used to apply the id to the
    config alone: the table kept padding the old row, and the model was not the rebuilt one."""
    model = _build(_FACTORIES[family][1], pad_token_id=0, tie_word_embeddings=tie)
    old, head = _table(model), model.get_output_embeddings()
    assert head is not None
    before, head_before = old.weight.tolist(), head.weight.tolist()

    table = model.resize_token_embeddings(pad_token_id=-2)

    assert table is _table(model) and table.padding_idx == _V - 2
    assert table.padding_idx == _rebuilt_table(model).padding_idx
    assert table.weight.tolist() == before
    new_head = model.get_output_embeddings()
    assert new_head is not None and (new_head.weight is table.weight) is tie
    assert new_head.weight.tolist() == (before if tie else head_before)
    assert new_head is head  # the head's size is the same: it is re-tied or left, never rebuilt


@pytest.mark.parametrize("family", sorted(_PADDED))
def test_a_pad_id_that_is_already_the_padding_row_leaves_the_table_alone(family: str) -> None:
    model = _build(_FACTORIES[family][1], pad_token_id=-1)
    table = _table(model)
    assert model.resize_token_embeddings(pad_token_id=_V - 1) is table
    assert model.resize_token_embeddings(pad_token_id=-1) is table
    assert model.resize_token_embeddings() is table and table.padding_idx == _V - 1


# ── the padding row's values ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("new_n", "multiple"), [(_GROW, None), (None, 16)], ids=["grow", "round-up"]
)
@pytest.mark.parametrize("mean_resizing", [True, False], ids=["mean", "init"])
@pytest.mark.parametrize("pad", [-1, -3])
def test_a_padding_row_the_resize_makes_is_zero(
    pad: int, mean_resizing: bool, new_n: int | None, multiple: int | None
) -> None:
    """A from-the-end id lands on a row past the old table: zero, as ``Embedding`` makes it, though
    the mean-resizing draw would otherwise fill every row it adds."""
    model = _build("bert_base", pad_token_id=pad)
    table = model.resize_token_embeddings(
        new_n, pad_to_multiple_of=multiple, mean_resizing=mean_resizing
    )
    assert table.padding_idx is not None and table.padding_idx >= _V
    assert not any(_row(table, table.padding_idx))


@pytest.mark.parametrize("new_n", [_GROW, _SHRINK], ids=["grow", "shrink"])
def test_the_row_that_already_was_the_padding_row_is_carried_with_its_values(new_n: int) -> None:
    """A checkpoint's pad row need not be zero; a resize that leaves the pad id alone keeps it."""
    model = _build("bert_base", pad_token_id=5)
    with lucid.no_grad():
        _table(model).weight[5] = lucid.full((_H,), 0.25)
    table = model.resize_token_embeddings(new_n)
    assert table.padding_idx == 5 and _row(table, 5) == [0.25] * _H


@pytest.mark.parametrize("moves", ["from-the-end", "keyword"])
def test_a_row_the_old_table_had_keeps_its_values_when_it_becomes_the_padding_row(
    moves: str,
) -> None:
    """The leading rows are the old table's.  Which of them is the pad row is the mask's business."""
    model = _build("bert_base", pad_token_id=-1 if moves == "from-the-end" else 0)
    before = _table(model).weight.tolist()
    ids = {} if moves == "from-the-end" else dict(pad_token_id=7)
    table = model.resize_token_embeddings(_SHRINK, **ids)
    assert table.padding_idx == (_SHRINK - 1 if moves == "from-the-end" else 7)
    assert table.weight.tolist() == before[:_SHRINK]


@pytest.mark.parametrize("new_n", [_GROW, _SHRINK], ids=["grow", "shrink"])
def test_every_row_the_old_table_had_is_kept(new_n: int) -> None:
    model = _build("bert_base", pad_token_id=-1)
    before = _table(model).weight.tolist()
    table = model.resize_token_embeddings(new_n)
    keep = min(_V, new_n)
    assert table.weight[:keep].tolist() == before[:keep]


# ── the gradient mask ──────────────────────────────────────────────────────────


# A trunk scores nothing, so the lookup is the only path to the table: a tied head would give the
# pad row a gradient of its own, which is the head's, not the lookup's.
_TRUNK_CASES = [case for case in _CASES if case[1] == _FACTORIES[case[0]][0] and case[0] != "t5"]


@_SIZES
@pytest.mark.parametrize(
    ("family", "factory", "pad"), _TRUNK_CASES, ids=[f"{c[1]}-pad{c[2]}" for c in _TRUNK_CASES]
)
def test_a_train_step_masks_the_gradient_of_the_padding_row_alone(
    family: str, factory: str, pad: int, new_n: int | None, multiple: int | None
) -> None:
    model = _build(factory, pad_token_id=pad)
    rows = model.resize_token_embeddings(new_n, pad_to_multiple_of=multiple).num_embeddings

    masked = _zero_grad_rows(model, rows)

    assert masked == ({_resolved(pad, rows)} if family in _PADDED else set())
    assert masked == _zero_grad_rows(type(model)(model.config), rows)


@pytest.mark.parametrize("new_n", [_GROW, _SHRINK], ids=["grow", "shrink"])
@pytest.mark.parametrize("factory", ["bert_base_mlm", "roformer_mlm"])
def test_a_resized_model_trains_one_step_and_leaves_its_padding_row_alone(
    factory: str, new_n: int
) -> None:
    """Public factory, ``pad_token_id=-1``, resized, then SGD: the pad row (untied head, so the
    lookup is its only gradient) is exactly what it was, and the rows the batch used moved."""
    lucid.manual_seed(0)
    model = _build(factory, pad_token_id=-1, tie_word_embeddings=False).train()
    table = model.resize_token_embeddings(new_n)
    pad = table.padding_idx
    assert pad == new_n - 1
    ids = lucid.tensor([[1, 2, pad, 3, new_n - 2]], dtype=lucid.int64)
    pad_before, used_before = _row(table, pad), _row(table, 2)

    optimizer = lucid.optim.SGD(model.parameters(), lr=0.5)
    loss = model(ids, labels=ids).loss
    assert loss is not None and bool(lucid.isfinite(loss).item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    table = _table(model)
    assert _row(table, pad) == pad_before and _row(table, 2) != used_before
    logits = model.eval()(ids).logits
    assert tuple(logits.shape) == (1, 5, new_n)


# ── a family whose table has no padding row of its own ─────────────────────────


@pytest.mark.parametrize("family", ["gpt2", "t5"])
def test_a_pad_id_without_a_padding_row_gives_the_resized_table_none(family: str) -> None:
    model = _build(_FACTORIES[family][0], pad_token_id=3)
    assert model.config.pad_token_id == 3 and _table(model).padding_idx is None
    assert model.resize_token_embeddings(_GROW).padding_idx is None
    assert model.resize_token_embeddings(_SHRINK).padding_idx is None


def test_a_table_the_caller_installed_keeps_its_padding_row_while_it_is_a_row() -> None:
    """GPT-2's constructor pads nothing, so its config does not own a padding row: the table's own stands."""
    model = _build("gpt2_small")
    model.set_input_embeddings(nn.Embedding(_V, _H, padding_idx=3))
    assert model.resize_token_embeddings(_GROW).padding_idx == 3
    assert model.resize_token_embeddings(20).padding_idx == 3
    assert model.resize_token_embeddings(3).padding_idx is None


def test_the_config_decides_the_padding_row_after_a_resize_even_of_an_installed_table() -> None:
    """BERT's pad id is in its config, so the table ``set_input_embeddings`` took is padded as the config says once resized."""
    model = _build("bert_base", pad_token_id=0)
    model.set_input_embeddings(nn.Embedding(_V, _H, padding_idx=7))
    assert _table(model).padding_idx == 7  # the caller's table is the caller's, until a resize
    assert model.resize_token_embeddings(_GROW).padding_idx == 0


# ── the declarations about the pad id agree ────────────────────────────────────


def _token_table_classes() -> list[tuple[type[PretrainedModel], str]]:
    chosen: dict[type[PretrainedModel], str] = {}
    for name, entry in sorted(_REGISTRY.items()):
        if entry.family in _FAMILIES and entry.model_class is not None:
            chosen.setdefault(entry.model_class, name)
    return sorted(chosen.items(), key=lambda kv: kv[0].__name__)


@pytest.mark.parametrize(
    ("cls", "factory"), _token_table_classes(), ids=lambda v: getattr(v, "__name__", v)
)
def test_the_constructor_the_declaration_and_the_config_agree_on_the_padding_row(
    cls: type[PretrainedModel], factory: str
) -> None:
    """``_token_padding_id`` names the field the constructor pads with, and the config calls it signed.

    A family that builds its table with a padding row but does not declare it would resize to
    none; one that declares it but builds none would gain a row.  Both fail here.
    """
    model = _build(factory, pad_token_id=1)
    owner = model._embedding_owner()
    assert owner is not None
    field = owner._token_padding_id
    config = owner.config
    assert getattr(config, "signed_token_ids", ()) == ((field,) if field else ())
    assert _table(model).padding_idx == (getattr(config, field) if field else None)
