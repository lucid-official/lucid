"""Per-prompt adapter arguments of ``generate`` cover every row a prompt runs as (LCD-1299)."""

import pytest

import lucid
from lucid import peft
from lucid.models import create_model
from lucid.test._fixtures.devices import _device_params

_SEARCHES = [
    {"num_beams": 3, "num_return_sequences": 2},
    {"do_sample": True, "top_k": 1, "num_return_sequences": 2},
]


def _base() -> object:
    lucid.manual_seed(0)
    return create_model(
        "gpt2_small_lm",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        eos_token_id=1,
        bos_token_id=None,
        pad_token_id=0,
    ).eval()


_PROMPTS = [[9, 6, 3, 4], [5, 6, 7, 8]]


@pytest.mark.parametrize("search", _SEARCHES)
def test_each_name_covers_all_the_rows_of_its_prompt(search: dict[str, object]) -> None:
    config = peft.LoraConfig(r=2, target_modules=["c_attn"], init_lora_weights=False)
    model = peft.get_peft_model(_base(), config, "a")
    model.add_adapter("b", config)
    model.eval()
    mixed = model.generate(
        input_ids=lucid.tensor(_PROMPTS).long(),
        adapter_names=["a", "b"],
        max_new_tokens=8,
        **search,
    )
    alone = []
    for prompt, name in zip(_PROMPTS, ["a", "b"]):
        model.set_adapter(name)
        out = model.generate(input_ids=lucid.tensor([prompt]).long(), max_new_tokens=8, **search)
        alone += out.tolist()
    assert [row[: len(one)] for row, one in zip(mixed.tolist(), alone)] == alone


@pytest.mark.parametrize("search", _SEARCHES)
def test_each_task_id_covers_all_the_rows_of_its_prompt(search: dict[str, object]) -> None:
    config = peft.MultitaskPromptTuningConfig(
        num_virtual_tokens=3, num_tasks=2, task_type="CAUSAL_LM"
    )
    model = peft.get_peft_model(_base(), config).eval()
    together = model.generate(
        input_ids=lucid.tensor(_PROMPTS).long(),
        task_ids=lucid.tensor([0, 1]).long(),
        max_new_tokens=8,
        **search,
    )
    alone = []
    for task, prompt in enumerate(_PROMPTS):
        out = model.generate(
            input_ids=lucid.tensor([prompt]).long(),
            task_ids=lucid.tensor([task]).long(),
            max_new_tokens=8,
            **search,
        )
        alone += out.tolist()
    assert [row[: len(one)] for row, one in zip(together.tolist(), alone)] == alone


@pytest.mark.parametrize("cache", [{}, {"cache_implementation": "static"}])
def test_beams_reorder_the_rows_of_a_virtual_prompt_too(cache: dict[str, object]) -> None:
    config = peft.PromptTuningConfig(num_virtual_tokens=3, task_type="CAUSAL_LM")
    model = peft.get_peft_model(_base(), config).eval()
    prompts = lucid.tensor(_PROMPTS).long()
    kwargs = dict(input_ids=prompts, max_new_tokens=8, num_beams=3, num_return_sequences=2)
    assert model.generate(**kwargs, **cache).tolist() == (
        model.generate(**kwargs, use_cache=False).tolist()
    )


_SEQ2SEQ = {
    "lora": lambda: peft.LoraConfig(r=2, target_modules=["q", "v"], init_lora_weights=False),
    "lora_shared_table": lambda: peft.LoraConfig(
        r=2, target_modules=["shared"], init_lora_weights=False
    ),
    "prompt": lambda: peft.PromptTuningConfig(num_virtual_tokens=3, task_type="SEQ_2_SEQ_LM"),
    "prefix": lambda: peft.PrefixTuningConfig(num_virtual_tokens=3, task_type="SEQ_2_SEQ_LM"),
    "p_tuning": lambda: peft.PromptEncoderConfig(
        num_virtual_tokens=3, task_type="SEQ_2_SEQ_LM", encoder_hidden_size=8
    ),
    "multitask": lambda: peft.MultitaskPromptTuningConfig(
        num_virtual_tokens=3, num_tasks=2, task_type="SEQ_2_SEQ_LM"
    ),
    "poly": lambda: peft.PolyConfig(r=2, n_tasks=2, n_skills=2, target_modules=["q", "v"]),
}
_MASK = [[1, 1, 1, 0], [1, 1, 1, 1]]


def _t5(device: str) -> object:
    lucid.manual_seed(0)
    model = create_model(
        "t5_small_seq2seq",
        vocab_size=32,
        hidden_size=16,
        head_dim=8,
        num_hidden_layers=2,
        num_decoder_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        eos_token_id=1,
        pad_token_id=0,
        decoder_start_token_id=0,
    )
    return model.eval().to(device=device)


@pytest.mark.parametrize("device", _device_params())
@pytest.mark.parametrize("method", [*_SEQ2SEQ, "poly_direct"])
@pytest.mark.parametrize("cache", [{}, {"cache_implementation": "static"}, {"use_cache": False}])
def test_an_encoder_decoder_searches_each_row_as_it_would_alone(
    device: str, method: str, cache: dict[str, object]
) -> None:
    """Adapters by name or by task, and virtual prompts, under beams."""
    config = _SEQ2SEQ[method.removesuffix("_direct")]()
    if method == "poly_direct":
        model = peft.PolyModel(_t5(device), config, "default").eval()
    else:
        model = peft.get_peft_model(_t5(device), config, "a").eval()
    names = None
    if method.startswith("lora"):
        model.add_adapter("b", config)
        model.eval()
        names = ["a", "b"]
    tasked = method in ("multitask", "poly", "poly_direct")
    sources = lucid.tensor(_PROMPTS, device=device).long()
    mask = lucid.tensor(_MASK, device=device).long()
    kwargs = dict(max_new_tokens=6, num_beams=3, num_return_sequences=2, **cache)
    extra: dict[str, object] = {}
    if names is not None:
        extra["adapter_names"] = names
    if tasked:
        extra["task_ids"] = lucid.tensor([0, 1], device=device).long()
    together = model.generate(input_ids=sources, attention_mask=mask, **extra, **kwargs)
    alone = []
    for i in range(2):
        one: dict[str, object] = {}
        if names is not None:
            model.set_adapter(names[i])
        if tasked:
            one["task_ids"] = lucid.tensor([i], device=device).long()
        out = model.generate(
            input_ids=sources[i : i + 1], attention_mask=mask[i : i + 1], **one, **kwargs
        )
        alone += out.tolist()
    assert [row[: len(want)] for row, want in zip(together.tolist(), alone)] == alone


_WRONG = [1, 2, 6, 9]  # for three prompts: one entry, too few, and the rows of 2 and 3 beams


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("beams", [1, 2, 3])
@pytest.mark.parametrize("entries", _WRONG)
@pytest.mark.parametrize("method", ["lora_head", "multitask", "poly", "poly_direct"])
@pytest.mark.parametrize("arch", ["gpt2", "t5"])
def test_a_list_of_another_length_than_the_batch_is_refused(
    arch: str, method: str, entries: int, beams: int, positional: bool
) -> None:
    """A wrong length that equals the number of rows is refused like any other."""
    if positional and (arch, method) == ("t5", "multitask"):
        pytest.skip("PeftModelForSeq2SeqLM.generate takes keywords only")
    base = _base() if arch == "gpt2" else _t5("cpu")
    task = "CAUSAL_LM" if arch == "gpt2" else "SEQ_2_SEQ_LM"
    config = {
        "lora_head": lambda: peft.LoraConfig(r=2, target_modules=["lm_head"]),
        "multitask": lambda: peft.MultitaskPromptTuningConfig(
            num_virtual_tokens=3, num_tasks=2, task_type=task
        ),
        "poly": lambda: peft.PolyConfig(
            r=2, n_tasks=2, n_skills=2, target_modules=["c_attn"] if arch == "gpt2" else ["q", "v"]
        ),
    }[method.removesuffix("_direct")]()
    if method == "poly_direct":
        model = peft.PolyModel(base, config, "default").eval()
    else:
        model = peft.get_peft_model(base, config, "a").eval()
    extra: dict[str, object] = {"task_ids": lucid.tensor([i % 2 for i in range(entries)]).long()}
    if method == "lora_head":
        extra = {"adapter_names": ["a"] * entries}
    prompts = lucid.tensor([*_PROMPTS, [3, 4, 5, 6]]).long()
    args, named = ((prompts,), {}) if positional else ((), {"input_ids": prompts})
    with pytest.raises(ValueError, match=f"{entries} entries for a batch of 3 prompts"):
        model.generate(*args, max_new_tokens=2, num_beams=beams, **named, **extra)
