"""The reference members that were owed one by one, each used for its purpose (LCD-968).

The reference library is not installed here, so the expected values are computed by hand or
against another path of this library, never against a recorded reference run.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.peft import (
    AdaLoraConfig,
    CartridgeConfig,
    CartridgeEncoder,
    CPTConfig,
    LoraConfig,
    PeftModel,
    PolyConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from lucid.peft.tuners.cpt import CPTEmbedding


def _cpt(device: str, inference_mode: bool = False) -> CPTEmbedding:
    config = CPTConfig(
        cpt_token_ids=[1, 2, 3],
        cpt_tokens_type_mask=[1, 2, 4],
        token_dim=2048,
        opt_projection_epsilon=0.5,
        opt_projection_format_epsilon=0.25,
        task_type="CAUSAL_LM",
        inference_mode=inference_mode,
    )
    return CPTEmbedding(config, nn.Embedding(5, 2048).to(device))


class TestCPTEmbedding:
    def test_epsilon_is_the_radius_of_each_token_type(self, device: str) -> None:
        radii = _cpt(device).get_epsilon()
        assert radii.device.type == device
        assert radii.reshape(-1).tolist()[:2] == pytest.approx([0.25, 0.5])
        assert 0.0 < float(radii[2].item()) <= 1.1e-10  # an output token's delta may not move

    def test_projection_scales_a_row_outside_its_ball_and_no_other(self, device: str) -> None:
        prompt = _cpt(device).to(device)
        assert prompt.delta_embedding is not None
        with lucid.no_grad():
            delta = lucid.zeros_like(prompt.delta_embedding.weight)
            delta[0, 0] = 1.0  # outside 0.25
            delta[1, 0] = 0.1  # inside 0.5
            prompt.delta_embedding.weight.copy_(delta)
        factors = prompt.get_projection().reshape(-1).tolist()
        assert factors[:2] == pytest.approx([0.25, 1.0])
        prompt.project()
        assert prompt.delta_embedding.weight[:2, 0].tolist() == pytest.approx([0.25, 0.1])

    def test_updated_tokens_follow_the_config_types(self, device: str) -> None:
        prompt = _cpt(device).to(device)
        prompt.config.cpt_tokens_type_mask = [4, 0, 3]
        prompt.set_updated_tokens()
        assert prompt.update_mask.device.type == device
        assert prompt.update_mask.reshape(-1).tolist() == [0.0, 0.0, 1.0]

    def test_an_inference_prompt_has_no_projection(self) -> None:
        with pytest.raises(RuntimeError, match="no delta_embedding"):
            _cpt("cpu", inference_mode=True).get_projection()

    def test_loss_is_the_decayed_mean_over_labelled_positions(self, device: str) -> None:
        logits = lucid.randn(1, 5, 6, device=device)
        labels = lucid.tensor([[-100, 2, 3, -100, 4]], dtype=lucid.int64, device=device)
        types = lucid.tensor([[1, 4, 4, 2, 8]], dtype=lucid.int64, device=device)
        config = CPTConfig(
            opt_weighted_loss_type="decay", opt_loss_decay_factor=0.5, task_type="CAUSAL_LM"
        )
        logp = F.log_softmax(logits, dim=-1)
        nll = [-float(logp[0, t, int(labels[0, t + 1].item())].item()) for t in (0, 1, 3)]
        # The two positions of the first output segment are one segment before the last.
        expected = (0.5 * nll[0] + 0.5 * nll[1] + nll[2]) / 3
        got = CPTEmbedding.calculate_loss(SimpleNamespace(logits=logits), labels, types, config)
        assert math.isclose(got.item(), expected, rel_tol=1e-5)

    def test_loss_refuses_what_does_not_fit(self) -> None:
        config = CPTConfig(task_type="CAUSAL_LM")
        labels = lucid.zeros(1, 3).long()
        with pytest.raises(TypeError, match="logits"):
            CPTEmbedding.calculate_loss(SimpleNamespace(), labels, labels, config)
        with pytest.raises(ValueError, match="positions"):
            output = SimpleNamespace(logits=lucid.zeros(1, 4, 2))
            CPTEmbedding.calculate_loss(output, labels, labels, config)


class TestCartridgeEmbedding:
    def test_without_frozen_tokens_it_is_the_trained_rows(self, device: str) -> None:
        config = CartridgeConfig(
            num_virtual_tokens=3, num_frozen_tokens=0, num_layers=1, token_dim=4
        )
        encoder = CartridgeEncoder(config).to(device)
        assert encoder.embedding.weight is encoder.trainable_embedding
        ids = encoder.indices()
        assert bool(lucid.allclose(encoder.embedding(ids)[0], encoder.trainable_embedding))

    def test_with_frozen_tokens_it_is_the_joined_cache(self, device: str) -> None:
        config = CartridgeConfig(
            num_virtual_tokens=4, num_frozen_tokens=2, num_layers=1, token_dim=4
        )
        encoder = CartridgeEncoder(config).to(device)
        table = encoder.embedding
        assert bool(lucid.allclose(table.weight, encoder.weight))
        assert not table.weight.requires_grad
        assert [n for n, _ in encoder.named_parameters()] == [
            "frozen_embedding",
            "trainable_embedding",
        ]

    def test_reading_it_draws_nothing_and_it_cannot_be_replaced(self) -> None:
        encoder = CartridgeEncoder(CartridgeConfig(num_virtual_tokens=2, num_layers=1, token_dim=4))
        lucid.manual_seed(3)
        first = lucid.randn(3)
        lucid.manual_seed(3)
        _ = encoder.embedding
        assert bool(lucid.allclose(lucid.randn(3), first))
        with pytest.raises(AttributeError, match="load_prompt_embeddings"):
            encoder.embedding = nn.Embedding(2, 8)


class TestAdaLoraResizeStateDict:
    @staticmethod
    def _peft() -> PeftModel:
        lucid.manual_seed(0)
        config = AdaLoraConfig(
            init_r=4, target_r=2, total_step=10, target_modules=["0"], init_lora_weights=False
        )
        return get_peft_model(nn.Sequential(nn.Linear(8, 8)), config)

    def test_a_cut_state_dict_loads_into_pruned_layers(self, device: str) -> None:
        source, target = self._peft().to(device).eval(), self._peft().to(device).eval()
        pattern = {"0.lora_E": [True, False, True, False]}
        state = get_peft_model_state_dict(source)
        before = {k: tuple(v.shape) for k, v in state.items()}
        tuner = target.base_model
        tuner.resize_modules_by_rank_pattern(pattern, "default")
        cut = tuner.resize_state_dict_by_rank_pattern(pattern, state, "default")
        assert {k: tuple(v.shape) for k, v in state.items()} == before  # not changed
        set_peft_model_state_dict(target, cut)
        # The oracle: the source with the same triplets zeroed.
        layer = source.base_model.model[0]
        with lucid.no_grad():
            keep = lucid.tensor([1.0, 0.0, 1.0, 0.0], device=device).reshape(-1, 1)
            layer.lora_E["default"].copy_(layer.lora_E["default"] * keep)
        x = lucid.randn(3, 8, device=device)
        # The scale of what is kept does not change with the rank.
        assert bool(lucid.allclose(target(x), source(x), atol=1e-5))
        again = tuner.resize_state_dict_by_rank_pattern(pattern, cut, "default")
        assert {k: tuple(v.shape) for k, v in again.items()} == {
            k: tuple(v.shape) for k, v in cut.items()
        }

    def test_the_models_own_keys_are_cut_too(self) -> None:
        peft = self._peft()
        cut = peft.base_model.resize_state_dict_by_rank_pattern(
            {"0.lora_E": [False, True, True, True]}, peft.state_dict(), "default"
        )
        assert tuple(cut["base_model.model.0.lora_B.default"].shape) == (8, 3)

    def test_a_pattern_that_does_not_fit_is_refused(self) -> None:
        peft = self._peft()
        state = get_peft_model_state_dict(peft)
        with pytest.raises(ValueError, match="not in the state dict"):
            peft.base_model.resize_state_dict_by_rank_pattern(
                {"1.lora_E": [True]}, state, "default"
            )
        with pytest.raises(ValueError, match="holds 4 triplets"):
            peft.base_model.resize_state_dict_by_rank_pattern(
                {"0.lora_E": [True, False]}, state, "default"
            )


class TestSubtractMutatedInit:
    @staticmethod
    def _net() -> nn.Module:
        lucid.manual_seed(0)
        return nn.Sequential(nn.Linear(8, 8))

    @pytest.mark.parametrize("start", ["pissa", "olora"])
    def test_the_result_adds_to_the_pristine_base(self, tmp_path: Path, start: str) -> None:
        config = LoraConfig(r=2, target_modules=["0"], init_lora_weights=start)
        peft = get_peft_model(self._net(), config)
        peft.save_pretrained(tmp_path)
        layer = peft.base_model.model[0]
        with lucid.no_grad():
            layer.lora_B["default"].weight.add_(0.1)  # "training"
        state = get_peft_model_state_dict(peft)
        kept = {k: v.clone() for k, v in state.items()}
        plain = peft.base_model.subtract_mutated_init(
            state, "default", {"path_initial_model_for_weight_conversion": tmp_path}
        )
        a = plain["base_model.model.0.lora_A.weight"]
        b = plain["base_model.model.0.lora_B.weight"]
        assert tuple(a.shape) == (4, 8)
        # lora_alpha doubles with r, so the scaling stays lora_alpha / r.
        weight = self._net()[0].weight + (config.lora_alpha / config.r) * (b @ a)
        x = lucid.randn(3, 8)
        expected = peft.eval()(x)
        assert bool(lucid.allclose(F.linear(x, weight, layer.base_layer.bias), expected, atol=1e-4))
        assert all(bool(lucid.allclose(state[k], v)) for k, v in kept.items())
        assert peft.peft_config["default"].r == 2  # the live config is not rewritten

    def test_a_base_rewriting_start_needs_the_directory(self) -> None:
        config = LoraConfig(r=2, target_modules=["0"], init_lora_weights="pissa")
        peft = get_peft_model(self._net(), config)
        state = get_peft_model_state_dict(peft)
        with pytest.raises(ValueError, match="path_initial_model_for_weight_conversion"):
            peft.base_model.subtract_mutated_init(state, "default")
        with pytest.raises(ValueError, match="not found"):
            peft.base_model.subtract_mutated_init(state, "other")

    def test_an_adalora_adapter_has_nothing_to_subtract(self) -> None:
        config = AdaLoraConfig(init_r=4, target_r=2, total_step=10, target_modules=["0"])
        peft = get_peft_model(self._net(), config)
        state = get_peft_model_state_dict(peft)
        plain = peft.base_model.subtract_mutated_init(state, "default")
        assert plain is not state and plain.keys() == state.keys()


def _lm() -> nn.Module:
    from lucid.models import create_model

    lucid.manual_seed(0)
    return create_model(
        "gpt2_small_lm",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
        bos_token_id=None,
        eos_token_id=None,
    )


class TestPolyGenerate:
    def test_every_step_gets_the_task_ids(self, device: str) -> None:
        peft = get_peft_model(
            _lm(), PolyConfig(r=2, n_tasks=2, target_modules=["c_attn"], task_type="CAUSAL_LM")
        )
        peft.to(device).eval()
        tuner = peft.base_model
        ids = lucid.tensor([[1, 2, 3], [1, 2, 3]], dtype=lucid.int64, device=device)
        tasks = lucid.tensor([0, 1], dtype=lucid.int64, device=device)
        with lucid.no_grad():  # make the two tasks differ
            for name, p in peft.named_parameters():
                if "module_logits" in name:
                    p[1].add_(2.0)
                if "lora_B" in name:
                    p.copy_(lucid.randn_like(p))
        expected = ids
        for _ in range(3):
            step = tuner(expected, task_ids=tasks).logits[:, -1].argmax(dim=-1).reshape(-1, 1)
            expected = lucid.cat([expected, step.long()], dim=1)
        for call in (tuner.generate, peft.generate):
            out = call(input_ids=ids, max_new_tokens=3, do_sample=False, task_ids=tasks)
            assert out.tolist() == expected.tolist()
        assert not any(m._forward_pre_hooks for m in peft.modules())

    def test_it_refuses_what_is_not_a_tensor_and_a_model_that_cannot_generate(self) -> None:
        peft = get_peft_model(_lm(), PolyConfig(r=2, n_tasks=2, target_modules=["c_attn"]))
        with pytest.raises(TypeError, match="task_ids"):
            peft.base_model.generate(lucid.zeros(1, 2).long(), task_ids=[0])
        bare = get_peft_model(
            nn.Sequential(nn.Linear(8, 8)), PolyConfig(r=2, n_tasks=2, target_modules=["0"])
        )
        with pytest.raises(AttributeError, match="no generate"):
            bare.base_model.generate()


class TestPrepareInputsForGeneration:
    def test_a_model_without_the_method_is_refused(self) -> None:
        config = LoraConfig(r=2, target_modules=["c_attn"], task_type="CAUSAL_LM")
        peft = get_peft_model(_lm(), config)
        with pytest.raises(NotImplementedError, match="generate\\(\\) prepares its own"):
            peft.prepare_inputs_for_generation(lucid.zeros(1, 2).long())

    def test_a_models_own_method_is_called(self) -> None:
        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.body = nn.Linear(4, 4)

            def prepare_inputs_for_generation(self, ids: int, extra: int = 0) -> int:
                return ids + extra

        peft = get_peft_model(
            Net(), LoraConfig(r=2, target_modules=["body"], task_type="CAUSAL_LM")
        )
        assert peft.prepare_inputs_for_generation(2, extra=3) == 5
        with pytest.raises(NotImplementedError, match="task_ids"):
            peft.prepare_inputs_for_generation(2, task_ids=lucid.zeros(1).long())
