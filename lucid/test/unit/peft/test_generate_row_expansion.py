"""Per-prompt adapter arguments of ``generate`` cover every row a prompt runs as (LCD-1299)."""

import pytest

import lucid
from lucid import peft
from lucid.models import create_model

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
