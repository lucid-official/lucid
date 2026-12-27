"""Two saved weights that land in one tied parameter (LCD-1315).

A checkpoint saved with separate tables holds an input embedding and an LM head.  A model
that ties them has one parameter for both, and copying the two in module order left the
head's value in the input embedding.  The input embedding's saved value is kept, and one
warning names what was not used.  Nothing here touches the network.
"""

import warnings
from collections.abc import Iterator
from pathlib import Path

import pytest

import lucid
from lucid.models import (
    AutoModelForLanguageModeling,
    AutoModelForSequenceClassification,
    PretrainedModel,
    create_model,
    register_model,
)
from lucid.models._checkpoint import load_state_dict_checked
from lucid.models._registry import _REGISTRY
from lucid.models.text.gpt import GPTLMHeadModel

_TINY: dict[str, object] = dict(
    vocab_size=30,
    hidden_size=8,
    num_attention_heads=2,
    num_hidden_layers=1,
    intermediate_size=16,
    max_position_embeddings=8,
)
_PROBE: str = "gpt_probe_untied"

#: Factory name, the tiny config, and the Auto class that loads it.
_FAMILIES: dict[str, tuple[dict[str, object], type]] = {
    "gpt_lm": (_TINY, AutoModelForLanguageModeling),
    "gpt2_small_lm": (_TINY, AutoModelForLanguageModeling),
    "bert_base_mlm": (_TINY, AutoModelForLanguageModeling),
    "bert_base_pretrain": (_TINY, AutoModelForSequenceClassification),
    "bert_base_causal_lm": (_TINY, AutoModelForLanguageModeling),
    "roformer_mlm": (_TINY, AutoModelForLanguageModeling),
    "t5_small_seq2seq": (
        {**_TINY, "num_decoder_layers": 1, "head_dim": 4},
        AutoModelForLanguageModeling,
    ),
    "transformer_base_seq2seq": (_TINY, AutoModelForLanguageModeling),
}


def _config(name: str) -> dict[str, object]:
    config = dict(_FAMILIES[name][0])
    if name.startswith("transformer"):
        config["num_decoder_layers"] = 1
    if name.startswith("gpt2"):
        config.update(bos_token_id=0, eos_token_id=1)
    return config


def _untied(name: str) -> PretrainedModel:
    lucid.manual_seed(0)
    return create_model(name, tie_word_embeddings=False, **_config(name))


def _same(a: lucid.Tensor, b: lucid.Tensor) -> bool:
    return bool((a == b).all().item())


def _input(model: PretrainedModel) -> lucid.Tensor:
    return model.get_input_embeddings().weight


@pytest.mark.parametrize("auto", [False, True], ids=["class", "auto"])
@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_a_tied_load_keeps_the_input_embedding(name: str, auto: bool, tmp_path: Path) -> None:
    saved = _untied(name)
    saved.save_pretrained(str(tmp_path), safe_serialization=True)
    cls = _FAMILIES[name][1] if auto else type(saved)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = cls.from_pretrained(str(tmp_path), tie_word_embeddings=True)
    assert _same(_input(model), _input(saved))
    assert model.get_output_embeddings().weight is _input(model)
    said = [str(w.message) for w in caught if "ties weights" in str(w.message)]
    assert len(said) == 1
    first, *rest = [k for k, v in model.state_dict(keep_vars=True).items() if v is _input(model)]
    values = saved.state_dict()
    lost = [k for k in rest if not _same(values[k], values[first])]
    assert lost and all(f"'{k}'" in said[0] for k in lost)


@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_equal_saved_tables_say_nothing(name: str, tmp_path: Path) -> None:
    lucid.manual_seed(0)
    saved = create_model(name, **_config(name))
    saved.save_pretrained(str(tmp_path), safe_serialization=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = type(saved).from_pretrained(str(tmp_path))
    assert _same(_input(model), _input(saved))


@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_untying_a_tied_file_gives_both_tables_its_value(name: str, tmp_path: Path) -> None:
    lucid.manual_seed(0)
    saved = create_model(name, **_config(name))
    saved.save_pretrained(str(tmp_path), safe_serialization=True)
    model = type(saved).from_pretrained(str(tmp_path), tie_word_embeddings=False)
    table, head = _input(model), model.get_output_embeddings().weight
    assert head is not table
    assert _same(table, _input(saved)) and _same(head, _input(saved))
    with lucid.no_grad():
        head += 1.0
    assert _same(table, _input(saved)) and not _same(head, table)


def test_the_loader_applies_the_rule() -> None:
    saved = _untied("gpt_lm")
    model = create_model("gpt_lm", **_config("gpt_lm"))
    with pytest.warns(UserWarning, match="'lm_head.weight'"):
        load_state_dict_checked(
            model,
            saved.state_dict(),
            strict=True,
            ignore_mismatched_sizes=False,
            source="probe",
        )
    assert _same(_input(model), _input(saved))


@pytest.fixture
def published_untied() -> Iterator[PretrainedModel]:
    """A tied factory whose published weights were saved with separate tables."""
    published = _untied("gpt_lm")

    @register_model(
        task="language-modeling", family="gpt", model_type="gpt", model_class=GPTLMHeadModel
    )
    def gpt_probe_untied(pretrained: bool = False, **overrides: object) -> PretrainedModel:
        config = published.config.__class__(**{**_TINY, **overrides})  # type: ignore[arg-type]
        if not pretrained:
            return GPTLMHeadModel(config)
        return published

    try:
        yield published
    finally:
        _REGISTRY.pop(_PROBE, None)


@pytest.mark.parametrize("cls", [GPTLMHeadModel, AutoModelForLanguageModeling], ids=["class", "auto"])
def test_a_registered_name_follows_the_rule(published_untied: PretrainedModel, cls: type) -> None:
    with pytest.warns(UserWarning, match="ties weights"):
        model = cls.from_pretrained(_PROBE, tie_word_embeddings=True)
    assert _same(_input(model), _input(published_untied))


@pytest.mark.parametrize("keyword", ["weights", "pretrained"])
@pytest.mark.parametrize("cls", [GPTLMHeadModel, AutoModelForLanguageModeling], ids=["class", "auto"])
def test_a_keyword_that_is_no_field_is_refused_before_a_download(
    cls: type, keyword: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def download(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("fetched weights for a keyword that is refused")

    monkeypatch.setattr("lucid.weights._loading.download", download)
    with pytest.raises(TypeError, match=keyword):
        cls.from_pretrained("gpt_lm", **{keyword: True})
