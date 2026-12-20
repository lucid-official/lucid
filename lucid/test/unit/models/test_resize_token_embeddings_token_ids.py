"""``resize_token_embeddings(..., **token_ids)``: a way forward when a shrink strands a special token (LCD-1151).

A text config holds its ``pad`` / ``bos`` / ``eos`` (T5: ``decoder_start``) ids to the vocabulary
(LCD-1132), so a table shrunk below one of them is refused: dropping or remapping the id on the
caller's behalf would change what ``generate`` stops on.  The refusal alone left a default GPT-2
(``bos = eos = 50256``) unable to shrink at all, because the call took no ids.  It now takes the
config's own id fields as keywords, validated with the new size in ONE config replace:

* a refused resize -- ids stranded, an id still out of range, an unknown keyword -- leaves the model
  as it was, and allocates and draws nothing (the configs are built before any table);
* the refusal names every stranded id and the keyword that moves it;
* an accepted one puts the ids in every config the model holds (a wrapper's and its trunk's);
* every registered text class holds to this, so a family added later joins the table below.
"""

import dataclasses
from pathlib import Path
from typing import Self

import pytest

import lucid
import lucid.nn as nn
from lucid.models import PretrainedModel, create_model
from lucid.models._registry import _REGISTRY
from lucid.models._utils._common import TokenIdRangeError
from lucid.models.text.t5 import T5ForSeq2SeqLM
from lucid.models.text.transformer import TransformerForSeq2SeqLM

_V, _H = 40, 16
_SHRUNK = _V - 10
_SMALL = dict(
    vocab_size=_V, hidden_size=_H, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32
)
# family -> the overrides that shrink one of its registered factories (H11: a config override is
# how a test gets a small model, the factory is the family's own).
_FAMILIES: dict[str, dict[str, object]] = {
    "gpt": dict(_SMALL, max_position_embeddings=16),
    "gpt2": dict(_SMALL, max_position_embeddings=16),
    "bert": dict(_SMALL, max_position_embeddings=16),
    "roformer": dict(_SMALL, max_position_embeddings=16),
    "t5": dict(_SMALL, num_decoder_layers=1, head_dim=8),
    "transformer": dict(_SMALL, num_decoder_layers=1, max_position_embeddings=16),
}


def _id_fields(cls: type[PretrainedModel]) -> tuple[str, ...]:
    return tuple(getattr(cls.config_class, "token_id_fields", ()))


def _classes() -> list[tuple[type[PretrainedModel], str]]:
    """Every registered class whose config holds special-token ids, with the first factory that builds it."""
    chosen: dict[type[PretrainedModel], str] = {}
    for name, entry in sorted(_REGISTRY.items()):
        if entry.model_class is not None and _id_fields(entry.model_class):
            chosen.setdefault(entry.model_class, name)
    return sorted(chosen.items(), key=lambda kv: kv[0].__name__)


_CLASSES = _classes()


def _stranded(cls: type[PretrainedModel]) -> dict[str, int]:
    """Every id the class's config holds, put on the last row of the ``_V``-row table."""
    return {name: _V - 1 for name in _id_fields(cls)}


def _build(factory: str, **overrides: object) -> PretrainedModel:
    cls = _REGISTRY[factory].model_class
    assert cls is not None
    family = _REGISTRY[factory].family
    return create_model(factory, **{**_FAMILIES[family], **_stranded(cls), **overrides}).eval()


def _shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(t.shape) for name, t in model.state_dict().items()}


def _scores(model: PretrainedModel, ids: lucid.Tensor) -> lucid.Tensor:
    """The vocabulary logits of a model that has a head, called the way its class is."""
    if isinstance(model, T5ForSeq2SeqLM):
        out = model(ids, labels=ids)
    elif isinstance(model, TransformerForSeq2SeqLM):
        out = model(ids, decoder_input_ids=ids)
    else:
        out = model(ids)
    logits = out.get("logits", out.get("prediction_logits"))
    assert logits is not None
    return logits


def _ids(top: int) -> lucid.Tensor:
    return lucid.tensor([[1, 2, top - 1, 3]], dtype=lucid.int64)


@dataclasses.dataclass(frozen=True)
class _Snapshot:
    """What a refused resize must leave exactly as it was."""

    table: nn.Module | None
    table_values: list[list[float]]
    head: nn.Module | None
    configs: list[object]
    shapes: dict[str, tuple[int, ...]]

    @classmethod
    def of(cls, model: PretrainedModel) -> Self:
        table = model.get_input_embeddings()
        assert isinstance(table, nn.Embedding)
        return cls(
            table=table,
            table_values=table.weight.tolist(),
            head=model.get_output_embeddings(),
            configs=[m.config for m in model._config_chain()],
            shapes=_shapes(model),
        )

    def assert_unchanged(self, model: PretrainedModel) -> None:
        table = model.get_input_embeddings()
        assert table is self.table and isinstance(table, nn.Embedding)
        assert table.weight.tolist() == self.table_values
        assert model.get_output_embeddings() is self.head
        assert all(m.config is c for m, c in zip(model._config_chain(), self.configs, strict=True))
        assert _shapes(model) == self.shapes


# ── the table names every text class with special-token ids ───────────────────


def test_the_table_names_every_family_whose_config_holds_token_ids() -> None:
    """A family whose config lists ``token_id_fields`` has to be in the table, or be named here."""
    with_ids = {
        entry.family
        for entry in _REGISTRY.values()
        if entry.model_class is not None and _id_fields(entry.model_class)
    }
    assert with_ids == set(_FAMILIES)
    assert len(_CLASSES) >= 26


# ── the refusal stays, and says how to proceed ────────────────────────────────


@pytest.mark.parametrize(("cls", "factory"), _CLASSES, ids=lambda v: getattr(v, "__name__", v))
def test_shrinking_below_the_ids_is_refused_with_the_model_untouched(
    cls: type[PretrainedModel], factory: str
) -> None:
    model = _build(factory)
    before = _Snapshot.of(model)
    with pytest.raises(TokenIdRangeError) as raised:
        model.resize_token_embeddings(_SHRUNK)
    assert isinstance(raised.value, ValueError)
    # Every stranded id is named once, with the keyword that moves it.
    assert set(raised.value.fields) == set(_id_fields(cls))
    message = str(raised.value)
    for name in _id_fields(cls):
        assert f"{name} must be a token id in [" in message
        assert f"{name}=<id>" in message
    assert "resize_token_embeddings(" in message and "model is unchanged" in message
    before.assert_unchanged(model)


@pytest.mark.parametrize(("cls", "factory"), _CLASSES, ids=lambda v: getattr(v, "__name__", v))
def test_the_ids_that_fit_the_new_size_are_not_stranded(
    cls: type[PretrainedModel], factory: str
) -> None:
    """Only an id at or past the new size is refused: the same call at a size that holds them works."""
    model = _build(factory)
    model.resize_token_embeddings(_V + 3)
    assert {m.config.vocab_size for m in model._config_chain()} == {_V + 3}
    for name in _id_fields(cls):
        assert {getattr(m.config, name) for m in model._config_chain()} == {_V - 1}


def test_an_id_the_call_did_not_move_is_still_named() -> None:
    model = _build("gpt_lm")
    before = _Snapshot.of(model)
    with pytest.raises(TokenIdRangeError) as raised:
        model.resize_token_embeddings(_SHRUNK, bos_token_id=1, pad_token_id=2)
    assert raised.value.fields == ("eos_token_id",)
    assert "eos_token_id=<id>" in str(raised.value) and "bos_token_id=<id>" not in str(raised.value)
    before.assert_unchanged(model)


def test_an_override_that_is_itself_out_of_range_is_refused_as_written() -> None:
    model = _build("gpt_lm")
    before = _Snapshot.of(model)
    with pytest.raises(
        TokenIdRangeError, match=r"bos_token_id must be a token id in \[0, 30\), got 99"
    ):
        model.resize_token_embeddings(_SHRUNK, bos_token_id=99, eos_token_id=3, pad_token_id=3)
    before.assert_unchanged(model)


# ── the way forward: ids moved in the same call ───────────────────────────────


@pytest.mark.parametrize(("cls", "factory"), _CLASSES, ids=lambda v: getattr(v, "__name__", v))
def test_shrinking_with_the_ids_moved_puts_them_in_every_config(
    cls: type[PretrainedModel], factory: str
) -> None:
    model = _build(factory)
    old = model.get_input_embeddings()
    assert isinstance(old, nn.Embedding)
    kept = old.weight[:_SHRUNK].tolist()
    moved = {name: _SHRUNK - 1 - i for i, name in enumerate(_id_fields(cls))}

    table = model.resize_token_embeddings(_SHRUNK, **moved)

    assert table is model.get_input_embeddings() and tuple(table.weight.shape) == (_SHRUNK, _H)
    assert table.weight.tolist() == kept  # the rows that fit are the rows it had
    for member in model._config_chain():  # a wrapper's config and its trunk's
        assert member.config.vocab_size == _SHRUNK
        assert {name: getattr(member.config, name) for name in moved} == moved
    # What the config now says is what the model is, so a saved copy loads back.
    assert _shapes(model) == _shapes(type(model)(model.config))
    if model.get_output_embeddings() is not None:
        assert int(_scores(model, _ids(_SHRUNK)).shape[-1]) == _SHRUNK


@pytest.mark.parametrize("value", [None, 7], ids=["no-such-token", "an-id"])
def test_a_moved_id_may_be_none_and_the_other_ids_keep_their_values(value: int | None) -> None:
    model = _build("gpt_lm", pad_token_id=5)
    model.resize_token_embeddings(_SHRUNK, bos_token_id=value, eos_token_id=value)
    for member in model._config_chain():
        assert (member.config.bos_token_id, member.config.eos_token_id) == (value, value)
        assert member.config.pad_token_id == 5


def test_growing_moves_an_id_into_the_new_rows() -> None:
    """An id may name a row the call adds: the size and the ids are checked together."""
    model = _build("gpt_lm")
    model.resize_token_embeddings(_V + 6, eos_token_id=_V + 5)
    assert {m.config.eos_token_id for m in model._config_chain()} == {_V + 5}
    with pytest.raises(TokenIdRangeError, match=r"eos_token_id must be a token id in \[0, 46\)"):
        model.resize_token_embeddings(None, eos_token_id=_V + 6)


def test_a_size_it_already_has_still_applies_the_ids() -> None:
    model = _build("gpt_lm")
    table, head = model.get_input_embeddings(), model.lm_head
    assert model.resize_token_embeddings(eos_token_id=4) is table
    assert model.lm_head is head and tuple(table.weight.shape) == (_V, _H)
    assert {m.config.eos_token_id for m in model._config_chain()} == {4}


def test_a_size_it_already_has_and_no_ids_is_still_a_no_op() -> None:
    model = _build("gpt_lm")
    config = model.config
    assert model.resize_token_embeddings(_V) is model.get_input_embeddings()
    assert model.config is config


def test_the_padding_multiple_applies_to_the_size_the_ids_are_held_to() -> None:
    model = _build("gpt_lm")
    model.resize_token_embeddings(
        _SHRUNK, pad_to_multiple_of=32, pad_token_id=1, eos_token_id=1, bos_token_id=1
    )
    assert {m.config.vocab_size for m in model._config_chain()} == {32}
    # 31 is a row of the padded table although the caller asked for 30.
    model.resize_token_embeddings(_SHRUNK, pad_to_multiple_of=32, eos_token_id=31)
    assert {m.config.eos_token_id for m in model._config_chain()} == {31}


# ── refusals that change nothing ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param({"eos_token_id": 99}, id="out-of-range"),
        pytest.param({"eos_token_id": 3, "bos_token_id": 3, "foo": 1}, id="unknown-keyword"),
        pytest.param({"eos_token_id": 3}, id="the-others-still-stranded"),
    ],
)
def test_a_refused_resize_leaves_the_model_untouched_and_draws_nothing(bad: dict[str, int]) -> None:
    """The configs are built before any table, so a refusal allocates nothing and moves no RNG state."""
    model = _build("gpt_lm")
    before = _Snapshot.of(model)

    lucid.manual_seed(11)
    expected = lucid.rand(4).tolist()
    lucid.manual_seed(11)
    with pytest.raises((TypeError, ValueError)):
        model.resize_token_embeddings(_SHRUNK, **bad)
    assert lucid.rand(4).tolist() == expected

    before.assert_unchanged(model)


@pytest.mark.parametrize("name", ["decoder_start_token_id", "no_such_token_id"])
def test_a_keyword_that_is_not_one_of_the_configs_ids_is_a_type_error(name: str) -> None:
    model = _build("gpt_lm")
    before = _Snapshot.of(model)
    with pytest.raises(TypeError, match=rf"unexpected keyword argument '{name}'.*pad_token_id"):
        model.resize_token_embeddings(_V + 2, **{name: 3})
    before.assert_unchanged(model)


def test_an_unknown_keyword_is_refused_even_when_the_size_does_not_change() -> None:
    model = _build("gpt_lm")
    with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
        model.resize_token_embeddings(nope=1)


def test_a_model_with_no_special_token_ids_takes_no_id_keyword() -> None:
    model = create_model(
        "clip_vit_base_16",
        image_size=32,
        patch_size=16,
        vision_layers=1,
        vision_width=_H,
        vision_heads=2,
        context_length=8,
        vocab_size=_V,
        text_width=_H,
        text_heads=2,
        text_layers=1,
        embed_dim=_H,
    )
    table = model.get_input_embeddings()
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'eos_token_id'.*none"):
        model.resize_token_embeddings(_V + 2, eos_token_id=1)
    assert model.get_input_embeddings() is table


def test_the_t5_decoder_start_id_is_a_keyword_of_t5_alone() -> None:
    model = _build("t5_small_seq2seq")
    model.resize_token_embeddings(_SHRUNK, **{n: 2 for n in _id_fields(type(model))})
    assert {m.config.decoder_start_token_id for m in model._config_chain()} == {2}


def test_a_negative_padding_id_still_counts_from_the_end_of_the_table() -> None:
    """BERT's pad id goes to ``Embedding(padding_idx=...)``: ``-n`` is legal down to the table's size."""
    model = _build("bert_base_mlm", pad_token_id=-1, bos_token_id=None, eos_token_id=None)
    model.resize_token_embeddings(_SHRUNK)
    assert {m.config.pad_token_id for m in model._config_chain()} == {-1}
    with pytest.raises(TokenIdRangeError, match=r"pad_token_id must be a token id in \[-30, 30\)"):
        model.resize_token_embeddings(_SHRUNK, pad_token_id=-31)


# ── the factory path: the default GPT-2, end to end ───────────────────────────

_TOY_SIZES = dict(
    hidden_size=8, num_attention_heads=1, num_hidden_layers=1, max_position_embeddings=8
)


def test_a_default_gpt2_can_be_shrunk_when_its_ids_move(tmp_path: Path) -> None:
    """The case the card names: ``gpt2_small_lm`` with its published 50256 ids, shrunk, then
    trained one step, decoded, and saved and loaded back with the ids it was given."""
    lucid.manual_seed(0)
    model = create_model("gpt2_small_lm", intermediate_size=16, **_TOY_SIZES).train()
    assert (model.config.vocab_size, model.config.eos_token_id) == (50_257, 50_256)
    before = _Snapshot.of(model)
    with pytest.raises(TokenIdRangeError, match=r"bos_token_id=<id>, eos_token_id=<id>"):
        model.resize_token_embeddings(1_000)
    before.assert_unchanged(model)

    table = model.resize_token_embeddings(1_000, bos_token_id=999, eos_token_id=999)

    assert tuple(table.weight.shape) == (1_000, 8) and model.lm_head.weight is table.weight
    for member in (model, model.transformer):
        assert (member.config.vocab_size, member.config.bos_token_id) == (1_000, 999)
        assert member.config.eos_token_id == 999

    ids = lucid.tensor([[1, 2, 998, 3]], dtype=lucid.int64)
    optimizer = lucid.optim.SGD(model.parameters(), lr=0.5)
    loss = model(ids, labels=ids).loss
    assert loss is not None and bool(lucid.isfinite(loss).item())
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model.eval()
    out = model.generate(ids[:, :2], max_new_tokens=3)
    assert tuple(out.shape)[0] == 1 and int(out.max().item()) < 1_000

    model.save_pretrained(str(tmp_path))
    loaded = type(model).from_pretrained(str(tmp_path)).eval()
    assert loaded.config == model.config
    assert loaded(ids).logits.tolist() == model(ids).logits.tolist()


def test_the_trunk_alone_takes_the_same_keywords() -> None:
    model = create_model("gpt2_small", intermediate_size=16, **_TOY_SIZES)
    model.resize_token_embeddings(1_000, bos_token_id=None, eos_token_id=999)
    assert (model.config.vocab_size, model.config.bos_token_id, model.config.eos_token_id) == (
        1_000,
        None,
        999,
    )
