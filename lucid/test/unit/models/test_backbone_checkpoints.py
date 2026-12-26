"""A backbone's checkpoint and a task model's load into one another (LCD-1247).

The registry is swept: every task class of a family that registers a backbone, in both
directions, with the values compared tensor by tensor.  The model sizes are the compile
zoo matrix's shrink (H11: a config override on the family's own factory).
"""

import json
import re
import shutil
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

import lucid
from lucid.models import (
    AutoModel,
    BERTForSequenceClassification,
    BERTModel,
    GPTLMHeadModel,
    GPTModel,
    PretrainedModel,
    ResNet,
    ResNetForImageClassification,
    create_model,
)
from lucid.models._checkpoint import Family, load_state_dict_checked
from lucid.models._registry import _REGISTRY
from lucid.test.unit.compile import _zoo_matrix as zoo

#: Where the matrix's shrink leaves a model larger than a load test needs.
_SMALLER: dict[str, dict[str, object]] = {
    "genie": {
        "num_codes": 32,
        "code_dim": 8,
        "dynamics_layers": 1,
        "dynamics_dim": 32,
        "dynamics_heads": 2,
        **{
            f"{stack}_{size}": value
            for stack in (
                "tokenizer_encoder",
                "tokenizer_decoder",
                "action_encoder",
                "action_decoder",
            )
            for size, value in (("layers", 1), ("dim", 32), ("heads", 2))
        },
    },
    "rectified_flow": {
        "sample_size": 16,
        "channel_mult": (1, 2, 2),
        "num_res_blocks": 1,
        "attention_resolutions": (4,),
    },
    "realnvp": {"sample_size": 8, "num_scales": 1, "residual_blocks": 1, "base_dim": 8},
    "stable_diffusion": {
        "sample_size": 32,
        "downsample_factor": 4,
        "vae_block_out_channels": (32, 64, 64),
        "unet_block_out_channels": (32, 64),
        "attention_head_dim": 32,
        "cross_attention_dim": 16,
        "context_length": 4,
    },
}

_TEXT: dict[str, object] = {
    "vocab_size": 20,
    "hidden_size": 8,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "intermediate_size": 8,
    "max_position_embeddings": 8,
}


#: Counters a module fills in itself when a checkpoint lacks them (BatchNorm's, and
#: Dreamer's slow-average updates), so a load does not report them missing.
_SELF_FILLED = ("num_batches_tracked", "slow_target_updates", "slow_critic_updates")


@pytest.fixture(autouse=True)
def _no_folder_left(tmp_path: Path) -> Iterator[None]:
    """Delete what a test saved: pytest keeps ``tmp_path``, and the sweep writes gigabytes."""
    yield
    shutil.rmtree(tmp_path)


def _task_classes() -> dict[str, str]:
    """Task class name -> its smallest registered factory, for families with a backbone."""
    found: dict[str, str] = {}
    for name, entry in sorted(_REGISTRY.items(), key=lambda kv: (kv[1].params or 10**12, kv[0])):
        assert entry.model_class is not None
        if entry.task != "base" and Family.of(entry.model_type).backbone is not None:
            found.setdefault(entry.model_class.__name__, name)
    return found


_CASES = sorted(_task_classes().items())


def _task_model(factory: str) -> PretrainedModel:
    entry = _REGISTRY[factory]
    cfg = entry.default_config
    assert cfg is not None
    overrides = {
        **zoo.shrink(cfg),
        **zoo.SPECS.get(entry.family, zoo.Spec()).overrides,
        **_SMALLER.get(entry.family, {}),
    }
    return create_model(factory, **overrides).eval()


@contextmanager
def _caught() -> Iterator[list[str]]:
    messages: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        yield messages
        messages.extend(str(w.message) for w in caught if w.category is UserWarning)


def _equal(a: lucid.Tensor, b: lucid.Tensor) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and lucid.equal(a, b)


def _as_named_by(cls: type, saved: dict[str, lucid.Tensor]) -> dict[str, lucid.Tensor]:
    """``saved`` under the names ``cls`` declares for the layers called two things."""
    aliases: dict[str, str] = getattr(cls, "_checkpoint_aliases", {})
    renamed = dict(saved)
    for old, new in aliases.items():
        for key in [k for k in renamed if k.startswith(old)]:
            renamed[new + key.removeprefix(old)] = renamed.pop(key)
    return renamed


def _naming(model: PretrainedModel) -> str:
    """What the task model puts in front of a backbone weight's name."""
    backbone = Family.of(model.config.model_type).backbone
    assert backbone is not None
    prefix = backbone.base_model_prefix
    return f"{prefix}." if isinstance(getattr(model, prefix, None), PretrainedModel) else ""


def test_every_backbone_held_by_a_task_model_is_named_by_the_prefix() -> None:
    """The mapping reads the prefix, so a backbone under another name would load nothing."""
    wrong: list[str] = []
    for cls_name, factory in _CASES:
        model = _task_model(factory)
        backbone = Family.of(model.config.model_type).backbone
        assert backbone is not None
        held = [n for n, m in model.named_children() if isinstance(m, backbone)]
        named = (backbone.base_model_prefix, type(model).base_model_prefix)
        if held and any(prefix != held[0] for prefix in named):
            wrong.append(f"{cls_name}: holds {held}, prefixes {named}")
    assert wrong == []


@pytest.mark.parametrize("safe", [False, True], ids=["lucid", "safetensors"])
@pytest.mark.parametrize(("cls_name", "factory"), _CASES, ids=[c for c, _ in _CASES])
def test_a_task_folder_loads_into_its_backbone(
    cls_name: str, factory: str, safe: bool, tmp_path: Path
) -> None:
    lucid.manual_seed(1)
    source = _task_model(factory)
    backbone_cls = Family.of(source.config.model_type).backbone
    assert backbone_cls is not None
    inside = _naming(source)
    saved = _as_named_by(backbone_cls, source.state_dict())
    source.save_pretrained(str(tmp_path), safe_serialization=safe)

    names = set(backbone_cls(source.config).state_dict())
    lacking = {n for n in names if inside + n not in saved}
    with _caught() as messages:
        if lacking:  # the task model builds only part of the backbone
            with pytest.raises(RuntimeError, match="not in the checkpoint"):
                backbone_cls.from_pretrained(str(tmp_path))
        loaded = backbone_cls.from_pretrained(str(tmp_path), strict=not lacking)

    state = loaded.state_dict()
    assert names - lacking, "nothing to compare"
    assert [n for n in names - lacking if not _equal(state[n], saved[inside + n])] == []
    head = [k for k in saved if k.removeprefix(inside) not in names or not k.startswith(inside)]
    assert bool(messages) == bool(head or lacking)
    assert len(messages) <= 1
    if head:
        assert f"{len(head)} checkpoint weight(s) were not used" in messages[0]


@pytest.mark.parametrize("safe", [False, True], ids=["lucid", "safetensors"])
@pytest.mark.parametrize(("cls_name", "factory"), _CASES, ids=[c for c, _ in _CASES])
def test_a_backbone_folder_loads_into_its_task_model(
    cls_name: str, factory: str, safe: bool, tmp_path: Path
) -> None:
    lucid.manual_seed(2)
    model = _task_model(factory)
    backbone_cls = Family.of(model.config.model_type).backbone
    assert backbone_cls is not None
    lucid.manual_seed(3)
    source = backbone_cls(model.config)
    saved = _as_named_by(type(model), source.state_dict())
    source.save_pretrained(str(tmp_path), safe_serialization=safe)
    inside = _naming(model)
    own = set(model.state_dict())

    # A pooler-less trunk drops a checkpoint's pooler itself (RoFormer).
    spare = {n for n in saved if inside + n not in own and not n.startswith("pooler.")}
    with _caught() as messages:
        if spare:
            with pytest.raises(RuntimeError, match="match nothing in the model"):
                type(model).from_pretrained(str(tmp_path))
        loaded = type(model).from_pretrained(str(tmp_path), strict=not spare)

    state = loaded.state_dict()
    taken = [n for n in saved if inside + n in own]
    assert taken, "nothing to compare"
    assert [n for n in taken if not _equal(state[inside + n], saved[n])] == []
    # A head tied to a backbone table is loaded with it, so it is not "newly initialised".
    tied = {
        id(p)
        for n, p in loaded.named_parameters(remove_duplicate=False)
        if n[len(inside) :] in saved and n.startswith(inside)
    }
    fresh = own - {inside + n for n in taken}
    fresh -= {n for n, p in loaded.named_parameters(remove_duplicate=False) if id(p) in tied}
    fresh = {n for n in fresh if not n.endswith(_SELF_FILLED)}
    assert len(messages) == (1 if fresh or spare else 0)
    if fresh:
        assert f"{len(fresh)} weight(s) are newly initialised" in messages[0]


@pytest.mark.parametrize(("cls_name", "factory"), _CASES, ids=[c for c, _ in _CASES])
def test_auto_model_loads_the_backbone_of_a_task_folder(
    cls_name: str, factory: str, tmp_path: Path
) -> None:
    source = _task_model(factory)
    backbone_cls = Family.of(source.config.model_type).backbone
    assert backbone_cls is not None
    inside = _naming(source)
    saved = source.state_dict()
    source.save_pretrained(str(tmp_path))
    complete = all(inside + n in saved for n in backbone_cls(source.config).state_dict())

    with _caught():
        loaded = AutoModel.from_pretrained(str(tmp_path), strict=complete)

    assert type(loaded) is backbone_cls
    state = loaded.state_dict()
    assert [
        n for n in state if inside + n in saved and not _equal(state[n], saved[inside + n])
    ] == []


# ── what still raises ────────────────────────────────────────────────────────


@pytest.mark.parametrize("strict", [True, False])
def test_a_checkpoint_of_which_nothing_matches_raises(strict: bool, tmp_path: Path) -> None:
    create_model("gpt_lm", **_TEXT).save_pretrained(str(tmp_path))
    # Without ``model_type`` the folder is judged by its fields and weights; with
    # it, another family's folder is refused before a weight is read.
    config_file = tmp_path / "config.json"
    document = json.loads(config_file.read_text())
    del document["model_type"]
    config_file.write_text(json.dumps(document))
    match = "none of the checkpoint's" if not strict else "not in the checkpoint"
    with pytest.raises(RuntimeError, match=match):
        BERTModel.from_pretrained(
            str(tmp_path), strict=strict, ignore_mismatched_sizes=True, **_TEXT
        )


@pytest.mark.parametrize("strict", [True, False])
def test_a_shape_mismatch_still_raises_across_the_two(strict: bool, tmp_path: Path) -> None:
    create_model("gpt", **_TEXT).save_pretrained(str(tmp_path))
    with pytest.raises(RuntimeError, match="differ in shape"):
        GPTLMHeadModel.from_pretrained(str(tmp_path), strict=strict, vocab_size=24)
    with _caught() as messages:
        model = GPTLMHeadModel.from_pretrained(
            str(tmp_path), strict=strict, vocab_size=24, ignore_mismatched_sizes=True
        )
    assert model.config.vocab_size == 24
    assert any("their shapes differ" in m for m in messages)


@pytest.mark.parametrize(
    ("factory", "loader", "overrides"),
    [
        ("gpt", GPTLMHeadModel, _TEXT),
        ("resnet_18", ResNetForImageClassification, {"layers": (1, 1, 1, 1)}),
    ],
    ids=["prefixed", "same-names"],
)
def test_a_missing_backbone_weight_is_not_a_head(
    factory: str, loader: type[PretrainedModel], overrides: dict[str, object], tmp_path: Path
) -> None:
    create_model(factory, **overrides).save_pretrained(str(tmp_path))
    state = lucid.load(str(tmp_path / "weights.lucid"), weights_only=True)
    assert isinstance(state, dict)
    del state[next(iter(state))]
    lucid.save(state, str(tmp_path / "weights.lucid"))
    with pytest.raises(RuntimeError, match="not in the checkpoint"):
        loader.from_pretrained(str(tmp_path))


@pytest.mark.parametrize(
    ("factory", "loader", "overrides", "stray"),
    [
        ("gpt_lm", GPTModel, _TEXT, "transformer.stray.weight"),
        ("gpt_lm", GPTModel, _TEXT, "stray.weight"),
        ("resnet_18_cls", ResNet, {"layers": (1, 1, 1, 1)}, "stray.weight"),
    ],
    ids=["inside-the-prefix", "beside-the-prefix", "same-names"],
)
def test_a_stray_weight_beside_a_backbone_is_not_a_head(
    factory: str,
    loader: type[PretrainedModel],
    overrides: dict[str, object],
    stray: str,
    tmp_path: Path,
) -> None:
    create_model(factory, **overrides).save_pretrained(str(tmp_path))
    state = lucid.load(str(tmp_path / "weights.lucid"), weights_only=True)
    assert isinstance(state, dict)
    state[stray] = lucid.ones(2)
    lucid.save(state, str(tmp_path / "weights.lucid"))
    with pytest.raises(RuntimeError, match=f"'{stray}'"):
        loader.from_pretrained(str(tmp_path))


def test_the_warning_names_what_was_left(tmp_path: Path) -> None:
    create_model("bert_base_qa", **_TEXT).save_pretrained(str(tmp_path))
    with _caught() as messages:
        BERTModel.from_pretrained(str(tmp_path))
    assert messages == [
        f"Loading BERTModel from {tmp_path}: 2 checkpoint weight(s) were not used: "
        "'qa_outputs.weight', 'qa_outputs.bias'."
    ]


def test_a_long_list_of_names_is_shortened(tmp_path: Path) -> None:
    create_model("bert_base_mlm", **_TEXT).save_pretrained(str(tmp_path))
    with _caught() as messages:
        BERTModel.from_pretrained(str(tmp_path), strict=False, num_hidden_layers=2)
    assert len(messages) == 1
    assert "weight(s) are newly initialised" in messages[0]
    assert re.search(r"and \d+ more", messages[0])


def test_a_task_folder_of_another_task_head_keeps_todays_refusal(tmp_path: Path) -> None:
    create_model("bert_base_qa", **_TEXT).save_pretrained(str(tmp_path))
    with pytest.raises(RuntimeError, match="not BERTForSequenceClassification"):
        BERTForSequenceClassification.from_pretrained(str(tmp_path))


def test_auto_model_still_refuses_an_unknown_architecture(tmp_path: Path) -> None:
    create_model("bert_base_qa", **_TEXT).save_pretrained(str(tmp_path))
    path = tmp_path / "config.json"
    document = json.loads(path.read_text())
    document["architectures"] = ["NoSuchHead"]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="NoSuchHead"):
        AutoModel.from_pretrained(str(tmp_path))


@pytest.mark.parametrize("safe", [False, True], ids=["lucid", "safetensors"])
def test_cvt_transfers_its_last_norm_both_ways(safe: bool, tmp_path: Path) -> None:
    """The classifier calls it ``head_norm``, as the published weights do (LCD-1260)."""
    lucid.manual_seed(4)
    classifier = _task_model("cvt_13_cls")
    classifier.save_pretrained(str(tmp_path), safe_serialization=safe)
    with _caught() as messages:
        backbone = AutoModel.from_pretrained(str(tmp_path))
    assert not any("newly initialised" in m for m in messages)
    saved, state = classifier.state_dict(), backbone.state_dict()
    assert all(_equal(state[f"norm.{n}"], saved[f"head_norm.{n}"]) for n in ("weight", "bias"))

    lucid.manual_seed(5)
    trunk = type(backbone)(classifier.config)
    trunk.save_pretrained(str(tmp_path), safe_serialization=safe)
    with _caught() as messages:
        loaded = type(classifier).from_pretrained(str(tmp_path))
    assert len(messages) == 1 and "head_norm" not in messages[0]
    state = loaded.state_dict()
    saved = trunk.state_dict()
    assert all(_equal(state[f"head_norm.{n}"], saved[f"norm.{n}"]) for n in ("weight", "bias"))


def test_a_cvt_checkpoint_with_both_norms_keeps_the_models_own() -> None:
    """A renamed weight never overwrites one the checkpoint has under the model's name."""
    classifier = _task_model("cvt_13_cls")
    own = classifier.state_dict()["head_norm.weight"].clone()
    both = dict(classifier.state_dict())
    both["norm.weight"], both["norm.bias"] = lucid.zeros_like(own), lucid.zeros_like(own)
    with pytest.raises(RuntimeError, match="norm.weight"):
        load_state_dict_checked(
            classifier, both, strict=True, ignore_mismatched_sizes=False, source="test"
        )
    assert _equal(classifier.state_dict()["head_norm.weight"], own)
