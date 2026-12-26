"""The wrapper's merge calls and the small signature matches of the reference's 0.22.0."""

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import (
    LoraConfig,
    PeftModel,
    PromptTuningConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    replace_lora_weights_pissa,
)


class _Embedder(nn.Module):
    """A model with the pieces a prompt method needs."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(10, 4)
        self.head = nn.Linear(4, 4)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def forward(
        self, input_ids: lucid.Tensor | None = None, inputs_embeds: lucid.Tensor | None = None
    ) -> lucid.Tensor:
        return self.head(self.embed(input_ids) if inputs_embeds is None else inputs_embeds)


class _Checkpointing(nn.Module):
    """A quantized model that records how checkpointing was turned on."""

    is_loaded_in_4bit = True

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(4, 4)
        self.calls: list[object] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def activation_checkpointing_enable(self, activation_checkpointing_kwargs: object) -> None:
        self.calls.append(activation_checkpointing_kwargs)


def _lora() -> PeftModel:
    config = LoraConfig(r=2, target_modules=["0"], init_lora_weights=False)
    return get_peft_model(nn.Sequential(nn.Linear(4, 4)), config)


class TestMergeCalls:
    def test_merge_and_unmerge_keep_the_output(self, device: str) -> None:
        peft = _lora().to(device)
        x = lucid.randn(3, 4, device=device)
        before = peft(x)
        peft.merge_adapter(safe_merge=True)
        assert peft.base_model.model[0].merged_adapters == ["default"]
        assert lucid.allclose(peft(x), before, atol=1e-5)
        peft.unmerge_adapter(force_reshard=True)
        assert peft.base_model.model[0].merged_adapters == []
        assert lucid.allclose(peft(x), before, atol=1e-5)

    @pytest.mark.parametrize("method", ["merge_adapter", "unmerge_adapter"])
    def test_a_prompt_method_has_nothing_to_merge(self, method: str) -> None:
        config = PromptTuningConfig(
            num_virtual_tokens=2, token_dim=4, num_layers=1, num_attention_heads=1
        )
        peft = get_peft_model(_Embedder(), config)
        with pytest.raises(TypeError, match="prompt learning methods like PROMPT_TUNING"):
            getattr(peft, method)()

    @pytest.mark.parametrize("method", ["merge_adapter", "unmerge_adapter"])
    def test_an_unknown_keyword_is_refused(self, method: str) -> None:
        with pytest.raises(TypeError, match="unexpected keyword arguments"):
            getattr(_lora(), method)(fold=True)


def test_set_adapter_takes_one_name() -> None:
    with pytest.raises(TypeError, match="only supports a single adapter name"):
        _lora().set_adapter(["default"])


class TestKbitPreparation:
    def test_the_models_checkpointing_method_gets_the_arguments(self) -> None:
        model = _Checkpointing()
        prepare_model_for_kbit_training(model)
        prepare_model_for_kbit_training(model, True, {"use_reentrant": True})
        assert model.calls == [{"use_reentrant": False}, {"use_reentrant": True}]

    def test_the_older_name_still_works_with_a_warning(self) -> None:
        model = _Checkpointing()
        with pytest.warns(FutureWarning, match="activation_checkpointing_kwargs"):
            prepare_model_for_kbit_training(
                model, gradient_checkpointing_kwargs={"use_reentrant": True}
            )
        assert model.calls == [{"use_reentrant": True}]

    def test_both_names_together_are_refused(self) -> None:
        both = {"use_reentrant": True}
        with pytest.raises(ValueError, match="not both"):
            prepare_model_for_kbit_training(
                _Checkpointing(), True, both, gradient_checkpointing_kwargs=both
            )


def test_pissa_weight_replacement_is_refused() -> None:
    with pytest.raises(NotImplementedError, match="4-bit"):
        replace_lora_weights_pissa(nn.Sequential())
