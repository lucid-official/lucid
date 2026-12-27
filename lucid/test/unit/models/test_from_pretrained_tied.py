"""Two saved weights that land in one tied parameter (LCD-1315).

A checkpoint saved with separate tables holds an input embedding and an LM head.  A model
that ties them has one parameter for both, and copying the two in module order left the
head's value in the input embedding.  The input embedding's saved value is kept, and one
warning names what was not used.  Nothing here touches the network.
"""

import copy
import pickle
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
import lucid.weights._loading as _loading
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
from lucid.peft import LoraConfig, get_peft_model
from lucid.utils.transforms import Compose
from lucid.weights import WeightEntry
from lucid.weights._loading import load_weight_entry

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


# ── one rule on every path (LCD-1321) ───────────────────────────────────────────

type _Load = Callable[[PretrainedModel, dict[str, lucid.Tensor], bool], None]


def _direct(model: PretrainedModel, state: dict[str, lucid.Tensor], strict: bool) -> None:
    model.load_state_dict(state, strict=strict)


def _nested(model: PretrainedModel, state: dict[str, lucid.Tensor], strict: bool) -> None:
    nn.Sequential(model).load_state_dict(
        {f"0.{key}": value for key, value in state.items()}, strict=strict
    )


def _checked(model: PretrainedModel, state: dict[str, lucid.Tensor], strict: bool) -> None:
    load_state_dict_checked(
        model, state, strict=strict, ignore_mismatched_sizes=False, source="probe"
    )


@pytest.fixture(params=["direct", "nested", "checked", "factory"])
def load_by(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> _Load:
    """Each way weights reach a model; ``factory`` is what ``pretrained=True`` runs."""

    def factory(model: PretrainedModel, state: dict[str, lucid.Tensor], strict: bool) -> None:
        path = tmp_path / "model.safetensors"
        lucid.save_safetensors(state, str(path))
        monkeypatch.setattr(_loading, "download", lambda *_a, **_k: path)
        entry = WeightEntry(
            url="https://example.invalid/model.safetensors",
            sha256="",
            num_classes=0,
            transforms=Compose([]),
        )
        load_weight_entry(model, entry, name="probe", strict=strict)

    paths: dict[str, _Load] = {
        "direct": _direct,
        "nested": _nested,
        "checked": _checked,
        "factory": factory,
    }
    return paths[str(request.param)]


def _pair(name: str) -> tuple[PretrainedModel, dict[str, lucid.Tensor], str, list[str]]:
    """A tied model, a state whose tied keys differ, the input's key and the others."""
    state = dict(_untied(name).state_dict())
    lucid.manual_seed(1)
    model = create_model(name, **_config(name))
    first, *rest = [k for k, v in model.state_dict(keep_vars=True).items() if v is _input(model)]
    assert rest
    return model, state, first, rest


@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_different_values_keep_the_input_table(name: str, load_by: _Load) -> None:
    model, state, first, rest = _pair(name)
    with pytest.warns(UserWarning, match="ties weights") as caught:
        load_by(model, state, True)
    assert _same(_input(model), state[first])
    assert sum("ties weights" in str(w.message) for w in caught) == 1
    assert any(f"'{key}'" in str(w.message) for key in rest for w in caught) or load_by is _nested


@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_equal_values_are_loaded_in_silence(name: str, load_by: _Load) -> None:
    model, state, first, rest = _pair(name)
    state.update({key: state[first] for key in rest})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_by(model, state, True)
    assert _same(_input(model), state[first])


@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_a_missing_tied_key_leaves_the_value_that_is_there(name: str, load_by: _Load) -> None:
    model, state, first, rest = _pair(name)
    for key in rest:
        del state[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the loaders name what else they left
        load_by(model, state, False)
    assert _same(_input(model), state[first])


@pytest.mark.parametrize("which", ["input", "head"])
@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_a_wrong_shape_is_still_an_error_when_strict(
    name: str, which: str, load_by: _Load
) -> None:
    model, state, first, rest = _pair(name)
    key = first if which == "input" else rest[-1]
    state[key] = lucid.zeros(state[key].shape[0] + 1, state[key].shape[1])
    with pytest.raises(RuntimeError, match="(?i)shape|size"):
        load_by(model, state, True)


@pytest.mark.parametrize("name", sorted(_FAMILIES))
def test_a_head_that_fits_fills_a_mismatched_input_table(name: str) -> None:
    model, state, first, rest = _pair(name)
    state[first] = lucid.zeros(state[first].shape[0] + 1, state[first].shape[1])
    with pytest.warns(UserWarning, match=f"takes the value of '{rest[0]}'"):
        load_state_dict_checked(
            model, state, strict=True, ignore_mismatched_sizes=True, source="probe"
        )
    assert _same(_input(model), state[rest[0]])


def test_a_plain_module_keeps_the_last_key() -> None:
    model = nn.Module()
    model.a = nn.Linear(2, 2, bias=False)
    model.b = nn.Linear(2, 2, bias=False)
    model.b.weight = model.a.weight
    state = {"a.weight": lucid.zeros(2, 2), "b.weight": lucid.ones(2, 2)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.load_state_dict(state)
    assert _same(model.a.weight, lucid.ones(2, 2))


def test_a_copied_model_keeps_the_rule() -> None:
    model, state, first, _rest = _pair("gpt_lm")
    for twin in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
        with pytest.warns(UserWarning, match="ties weights"):
            twin.load_state_dict(state)
        assert _same(_input(twin), state[first])
    assert not _same(_input(model), state[first])


def test_a_key_a_pre_hook_renames_still_takes_part() -> None:
    model, state, first, rest = _pair("gpt_lm")
    state["old_head"] = state.pop(rest[0])

    def rename(_module: object, given: dict[str, lucid.Tensor], prefix: str, *_: object) -> None:
        given[prefix + rest[0]] = given.pop(prefix + "old_head")

    model.register_load_state_dict_pre_hook(rename)  # after the model was built
    with pytest.warns(UserWarning, match="ties weights"):
        model.load_state_dict(state)
    assert _same(_input(model), state[first])


def test_the_rule_needs_no_hook_and_leaves_the_callers_state_alone() -> None:
    model, state, first, rest = _pair("gpt_lm")
    assert not model._load_state_dict_pre_hooks  # so one pickled earlier has the rule too
    given = dict(state)
    with pytest.warns(UserWarning, match="ties weights"):
        model.load_state_dict(state)
    assert state.keys() == given.keys() and all(state[k] is given[k] for k in given)
    assert not _same(state[rest[0]], state[first])


def test_a_nan_given_twice_is_one_value() -> None:
    model, state, first, rest = _pair("gpt_lm")
    table = state[first].clone()
    table[0, 0] = float("nan")
    state[first] = table
    state.update({key: table.clone() for key in rest})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.load_state_dict(state)


@pytest.mark.parametrize("target", ["lm_head", "tokens_embed"])
def test_an_adapter_on_a_tied_weight_keeps_the_rule(target: str) -> None:
    lucid.manual_seed(0)
    base = create_model("gpt_lm", **_config("gpt_lm"))
    model = get_peft_model(base, LoraConfig(target_modules=[target]))
    state = dict(model.state_dict())
    held = model.state_dict(keep_vars=True)
    first, *rest = [k for k, v in held.items() if v is held[_shared(held)]]
    for key in rest:
        state[key] = state[first] + 1.0
    with pytest.warns(UserWarning, match="ties weights"):
        model.load_state_dict(state)
    assert _same(held[first], state[first])


def _shared(held: dict[str, lucid.Tensor]) -> str:
    """The first name of a tensor ``held`` lists twice."""
    seen: dict[int, str] = {}
    for key, value in held.items():
        if id(value) in seen:
            return seen[id(value)]
        seen[id(value)] = key
    raise AssertionError("nothing is tied")


def _ties(model: nn.Module) -> list[list[str]]:
    """The names held by each parameter that has more than one."""
    names: dict[int, list[str]] = {}
    for key, weight in model.named_parameters(remove_duplicate=False):
        names.setdefault(id(weight), []).append(key)
    return [held for held in names.values() if len(held) > 1]


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize("name", list(_FAMILIES))
def test_an_assign_load_keeps_the_weights_tied(name: str, nested: bool) -> None:
    model = create_model(name, **_config(name))
    owner: nn.Module = nn.Sequential(model) if nested else model
    before, count = _ties(owner), len(list(owner.parameters()))
    assert before

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        owner.load_state_dict(owner.state_dict(), assign=True)

    assert _ties(owner) == before
    assert len(list(owner.parameters())) == count


def test_an_assign_load_of_two_values_keeps_the_input_table_and_warns_once() -> None:
    model = create_model("gpt_lm", **_TINY)
    state = dict(model.state_dict())
    table, head = "transformer.tokens_embed.weight", "lm_head.weight"
    state[table] = state[table].clone() * 2
    state[head] = state[table] * 3

    with pytest.warns(UserWarning) as caught:
        model.load_state_dict(state, assign=True)

    assert len(caught) == 1
    assert len(_ties(model)) == 1
    assert lucid.equal(model.get_parameter(head), state[table])


def test_an_assign_load_of_only_the_head_takes_its_value() -> None:
    model = create_model("gpt_lm", **_TINY)
    value = model.lm_head.weight.detach().clone() * 2

    model.load_state_dict({"lm_head.weight": value}, strict=False, assign=True)

    assert len(_ties(model)) == 1
    assert lucid.equal(model.get_input_embeddings().weight, value)


def test_an_optimizer_built_after_an_assign_load_trains_the_one_weight() -> None:
    model = create_model("gpt_lm", **_TINY)
    early = lucid.optim.SGD(model.parameters(), lr=1.0)
    model.load_state_dict(model.state_dict(), assign=True)
    late = lucid.optim.SGD(model.parameters(), lr=0.1)
    ids = lucid.tensor([[1, 2, 3]]).long()
    start = model.lm_head.weight.detach().clone()

    model(ids, labels=ids).loss.backward()
    early.step()
    assert len(_ties(model)) == 1
    late.step()

    assert len(_ties(model)) == 1
    assert not lucid.equal(model.lm_head.weight, start)


def test_an_assign_load_keeps_an_adapter_wrapped_head_tied() -> None:
    model = get_peft_model(
        create_model("gpt_lm", **_TINY), LoraConfig(r=2, target_modules=["lm_head"])
    )
    before = _ties(model)
    assert before

    model.load_state_dict(model.state_dict(), assign=True)

    assert _ties(model) == before


def test_a_plain_module_stays_untied_by_an_assign_load() -> None:
    plain = nn.Sequential(nn.Linear(3, 3, bias=False), nn.Linear(3, 3, bias=False))
    plain[1].weight = plain[0].weight

    plain.load_state_dict(plain.state_dict(), assign=True)

    assert not _ties(plain)


@pytest.mark.parametrize("assign", [False, True])
def test_the_assign_event_reaches_every_module_once_children_first(assign: bool) -> None:
    seen: list[str] = []

    class Noted(nn.Module):
        def __init__(self, label: str, *children: nn.Module) -> None:
            super().__init__()
            self.label = label
            self.weight = nn.Parameter(lucid.zeros(1))
            self.below = nn.ModuleList(children)

        def _after_assign_load(self) -> None:
            seen.append(self.label)

    model = Noted("top", Noted("child", Noted("leaf")))

    model.load_state_dict(model.state_dict(), assign=assign)
    assert seen == (["leaf", "child", "top"] if assign else [])

    seen.clear()
    with pytest.raises(RuntimeError):
        model.load_state_dict({}, assign=assign)
    assert not seen
