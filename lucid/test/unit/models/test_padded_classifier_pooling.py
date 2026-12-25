"""A causal classifier pools each row's last real token, mask or no mask (LCD-1204)."""

import pytest

import lucid
import lucid.models as M
import lucid.nn as nn
from lucid.test._fixtures.devices import metal_available
from lucid.test._helpers.special_tokens import NO_SPECIAL_TOKENS

DEVICES = ["cpu", "metal"] if metal_available() else ["cpu"]
HEADS = ["gpt_cls", "gpt2_small_cls"]

TINY = {
    "num_hidden_layers": 1,
    "hidden_size": 32,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "vocab_size": 50,
    "num_labels": 3,
    **NO_SPECIAL_TOKENS,
}


def _model(name: str, device: str, pad: int | None = 0) -> nn.Module:
    lucid.manual_seed(0)
    return M.create_model(name, **TINY, pad_token_id=pad).eval().to(device)


def _rows(device: str, *rows: list[int]) -> lucid.Tensor:
    return lucid.tensor(list(rows), device=device).long()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", HEADS)
class TestPooledToken:
    def test_right_padding_matches_the_unpadded_row(self, name: str, device: str) -> None:
        model = _model(name, device)
        want = model(_rows(device, [5, 7, 9])).logits
        for mask in (None, _rows(device, [1, 1, 1, 0, 0])):
            got = model(_rows(device, [5, 7, 9, 0, 0]), attention_mask=mask).logits
            assert float((got - want).abs().max().item()) <= 1e-5

    def test_left_padding_with_a_mask(self, name: str, device: str) -> None:
        # The position table still counts from the row's start, so the unpadded
        # row is not the reference here; the pooled position is.
        model = _model(name, device)
        ids = _rows(device, [0, 0, 5, 7, 9])
        mask = _rows(device, [0, 0, 1, 1, 1])
        hidden = model.transformer(ids, attention_mask=mask).last_hidden_state
        want = model.classifier(hidden[:, 4, :])
        got = model(ids, attention_mask=mask).logits
        assert float((got - want).abs().max().item()) <= 1e-5

    def test_without_a_mask_each_row_picks_its_own_token(self, name: str, device: str) -> None:
        model = _model(name, device)
        ids = _rows(device, [5, 7, 9, 0, 0], [0, 0, 5, 7, 9], [0, 0, 0, 0, 0], [5, 0, 9, 0, 0])
        hidden = model.transformer(ids).last_hidden_state
        for row, position in enumerate((2, 4, 0, 2)):
            want = model.classifier(hidden[row : row + 1, position, :])
            got = model(ids).logits[row : row + 1]
            assert float((got - want).abs().max().item()) <= 1e-5

    def test_one_row_without_a_pad_id_takes_the_last_position(
        self, name: str, device: str
    ) -> None:
        model = _model(name, device, pad=None)
        ids = _rows(device, [5, 7, 9])
        hidden = model.transformer(ids).last_hidden_state
        want = model.classifier(hidden[:, -1, :])
        assert float((model(ids).logits - want).abs().max().item()) == 0.0

    def test_a_batch_with_neither_is_refused(self, name: str, device: str) -> None:
        model = _model(name, device, pad=None)
        ids = _rows(device, [5, 7], [9, 3])
        with pytest.raises(ValueError, match="attention_mask or config.pad_token_id"):
            model(ids)
        mask = _rows(device, [1, 1], [1, 0])
        assert tuple(model(ids, attention_mask=mask).logits.shape) == (2, 3)


@pytest.mark.parametrize("device", DEVICES)
def test_prompt_rows_in_front_do_not_shift_the_pooled_token(device: str) -> None:
    from lucid.peft import PromptTuningConfig, get_peft_model

    peft = get_peft_model(
        _model("gpt2_small_cls", device),
        PromptTuningConfig(num_virtual_tokens=4, task_type="SEQ_CLS"),
    )
    peft.eval()
    want = peft(_rows(device, [5, 7, 9])).logits
    got = peft(_rows(device, [5, 7, 9, 0, 0])).logits
    assert float((got - want).abs().max().item()) <= 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_prompt_rows_in_front_do_not_shift_the_pooled_token(device: str) -> None:
    from lucid.peft import PromptTuningConfig, get_peft_model

    peft = get_peft_model(
        _model("gpt2_small_cls", device),
        PromptTuningConfig(num_virtual_tokens=4, task_type="SEQ_CLS"),
    )
    peft.eval()
    want = peft(_rows(device, [5, 7, 9])).logits
    got = peft(_rows(device, [5, 7, 9, 0, 0])).logits
    assert float((got - want).abs().max().item()) <= 1e-5
