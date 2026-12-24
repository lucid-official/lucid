"""The reference members that were owed one by one, each used for its purpose (LCD-968).

The reference library is not installed here, so the expected values are computed by hand or
against another path of this library, never against a recorded reference run.
"""

import math
from types import SimpleNamespace

import pytest

import lucid
import lucid.nn as nn
import lucid.nn.functional as F
from lucid.peft import CartridgeConfig, CartridgeEncoder, CPTConfig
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
