"""A norm of zero is never divided by (LCD-1263): DoRA's zero rows, and the OFT and CPT balls.

A unit of the weight that is all zero has a norm and a magnitude of zero, and
``m / ||W + s B A||`` would be ``0 / 0``.  Such a unit is left un-normalised:
zero while ``B`` is zero, then a plain LoRA unit.  Every other unit is the
plain quotient, bit for bit.
"""

from pathlib import Path

import pytest

import lucid
import lucid.nn as nn
from lucid.models import create_model
from lucid.peft import CPTConfig, LoraConfig, OFTConfig, PeftModel, get_peft_model
from lucid.peft.tuners.cpt import CPTEmbedding
from lucid.peft.tuners.lora import Conv1d, Conv2d, Conv3d, Embedding, Linear, LoraLayer
from lucid.peft.tuners.lora._variants import _Dora
from lucid.test._fixtures.devices import metal_available

_KINDS = ("linear", "conv1d", "conv2d", "conv3d", "embedding")
_DTYPES = ("float32", "float16", "bfloat16")
_DEAD = 1  # the unit that is all zero


def _build(
    kind: str, device: str, dtype: str, **options: object
) -> tuple[nn.Module, LoraLayer, lucid.Tensor]:
    """A base with one all-zero output unit, its DoRA layer (fresh) and an input."""
    lucid.manual_seed(0)
    base: nn.Module
    if kind == "linear":
        base, shape, layer_type = nn.Linear(4, 3), (2, 4), Linear
    elif kind == "conv1d":
        base, shape, layer_type = nn.Conv1d(2, 3, 2), (2, 2, 3), Conv1d
    elif kind == "conv2d":
        base, shape, layer_type = nn.Conv2d(2, 3, 2), (2, 2, 3, 3), Conv2d
    elif kind == "conv3d":
        base, shape, layer_type = nn.Conv3d(2, 3, 2), (2, 2, 2, 2, 2), Conv3d
    else:
        base, shape, layer_type = nn.Embedding(5, 3), (2, 4), Embedding
    with lucid.no_grad():
        weight = base.weight
        if kind == "embedding":  # an output unit of a table is a column
            weight[:, _DEAD] = 0.0
        else:
            weight[_DEAD] = 0.0
    base = base.to(getattr(lucid, dtype)).to(device)
    layer = layer_type(base, "default", r=2, use_dora=True, **options)  # type: ignore[arg-type]
    if kind == "embedding":
        x = lucid.tensor([[0, 1, 2, 3], [4, 0, 2, 1]], dtype=lucid.int64, device=device)
    else:
        x = lucid.randn(*shape, device=device).to(getattr(lucid, dtype))
    return base, layer, x


def _unit(kind: str, out: lucid.Tensor) -> lucid.Tensor:
    """The zero unit of an output: the last axis of a linear layer or a lookup, else the channels."""
    return out[..., _DEAD] if kind in ("linear", "embedding") else out[:, _DEAD]


def _zero_unit_weight(kind: str, base: nn.Module) -> lucid.Tensor:
    return base.weight[:, _DEAD] if kind == "embedding" else base.weight[_DEAD]


def _finite(t: lucid.Tensor) -> bool:
    return bool(lucid.isfinite(t.to(lucid.float32)).all().item())


def _close(a: lucid.Tensor, b: lucid.Tensor, dtype: str) -> bool:
    atol = 1e-5 if dtype == "float32" else 3e-2
    return bool(lucid.allclose(a.to(lucid.float32), b.to(lucid.float32), atol=atol, rtol=atol))


def _set_b(layer: LoraLayer) -> None:
    """Give the zero unit a non-zero update (a table starts with ``A`` at zero, the rest ``B``)."""
    if isinstance(layer, Embedding):
        tables = [layer.lora_embedding_A, layer.lora_embedding_B]
    else:
        tables = [layer.lora_B]
    with lucid.no_grad():
        for table in tables:
            item = table["default"]
            weight = item if isinstance(item, lucid.Tensor) else item.weight
            weight.copy_(lucid.full_like(weight, 0.25))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("kind", _KINDS)
class TestZeroUnit:
    def test_a_fresh_layer_is_the_base(self, kind: str, dtype: str, device: str) -> None:
        base, layer, x = _build(kind, device, dtype)
        out = layer(x)
        assert _finite(out)
        assert _close(out, base(x), dtype)

    def test_the_gradients_are_finite_and_the_magnitude_of_the_zero_unit_gets_none(
        self, kind: str, dtype: str, device: str
    ) -> None:
        _, layer, x = _build(kind, device, dtype)
        layer(x).to(lucid.float32).sum().backward()
        trained = [p for p in layer.parameters() if p.requires_grad and p.grad is not None]
        assert trained and all(_finite(p.grad) for p in trained)
        magnitude = layer.lora_magnitude_vector["default"].weight
        assert magnitude.grad is not None
        assert float(magnitude.grad[_DEAD].item()) == 0.0

    def test_the_zero_unit_becomes_a_plain_lora_unit(
        self, kind: str, dtype: str, device: str
    ) -> None:
        base, layer, x = _build(kind, device, dtype)
        _set_b(layer)
        out = layer(x)
        assert _finite(out)
        plain = layer._lowrank("default", x, {})
        assert _close(_unit(kind, out), _unit(kind, plain + base(x)), dtype)
        assert float(_unit(kind, out).to(lucid.float32).abs().sum().item()) > 0.0

    @pytest.mark.parametrize("trained", [False, True], ids=["fresh", "trained"])
    def test_merging_and_unmerging(self, kind: str, dtype: str, device: str, trained: bool) -> None:
        base, layer, x = _build(kind, device, dtype)
        if trained:
            _set_b(layer)
        before = layer(x)
        weight = base.weight.clone()
        layer.merge(safe_merge=True)
        assert _finite(base.weight)
        assert _close(layer(x), before, dtype)
        layer.unmerge()
        assert _close(base.weight, weight, dtype)
        assert _close(layer(x), before, dtype)
        if not trained:
            assert float(_zero_unit_weight(kind, base).to(lucid.float32).abs().sum()) == 0.0

    def test_an_optimiser_step_keeps_everything_finite(
        self, kind: str, dtype: str, device: str
    ) -> None:
        _, layer, x = _build(kind, device, dtype)
        optimiser = lucid.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
        for _ in range(3):
            optimiser.zero_grad()
            ((layer(x).to(lucid.float32) - 1.0) ** 2).mean().backward()
            optimiser.step()
        assert _finite(layer(x))


class TestGain:
    def test_is_the_plain_quotient_for_every_other_unit(self, device: str) -> None:
        lucid.manual_seed(0)
        magnitude = lucid.randn(64, device=device)
        norm = lucid.rand(64, device=device) + 0.1
        assert bool((_Dora.gain(magnitude, norm) == magnitude / norm).all().item())

    def test_is_one_where_the_magnitude_or_the_norm_is_zero(self, device: str) -> None:
        magnitude = lucid.tensor([0.0, 2.0, 0.0], device=device)
        norm = lucid.tensor([0.0, 0.0, 3.0], device=device)
        assert _Dora.gain(magnitude, norm).tolist() == [1.0, 1.0, 1.0]


@pytest.mark.parametrize("scale", [1e-5, 300.0], ids=["tiny", "large"])
def test_half_rows_whose_square_leaves_the_type(scale: float, device: str) -> None:
    lucid.manual_seed(0)
    base = nn.Linear(4, 3, bias=False)
    with lucid.no_grad():
        base.weight.copy_(lucid.full_like(base.weight, scale))
    base = base.to(lucid.float16).to(device)
    layer = Linear(base, "default", r=2, use_dora=True)
    magnitude = layer.lora_magnitude_vector["default"].weight
    assert _finite(magnitude) and bool((magnitude.to(lucid.float32) > 0).all().item())
    x = lucid.ones(1, 4, dtype=lucid.float16, device=device)
    assert _close(layer(x), base(x), "float16")


def test_a_layer_built_with_a_non_zero_b_normalises_its_zero_row(device: str) -> None:
    base, layer, x = _build("linear", device, "float32", init_lora_weights=False)
    assert float(layer.lora_magnitude_vector["default"].weight[_DEAD].item()) > 0.0
    out = layer(x)
    assert _finite(out)
    layer.merge(safe_merge=True)
    assert _close(layer(x), out, "float32")


def test_save_and_load(tmp_path: Path, device: str) -> None:
    def model() -> nn.Sequential:
        lucid.manual_seed(0)
        base = nn.Sequential(nn.Linear(4, 3))
        with lucid.no_grad():
            base[0].weight[_DEAD] = 0.0
        return base.to(device)

    x = lucid.ones(2, 4, device=device)
    config = LoraConfig(r=2, target_modules=["0"], use_dora=True)
    peft = get_peft_model(model(), config).eval()
    before = peft(x)
    peft.save_pretrained(tmp_path)
    loaded = PeftModel.from_pretrained(model(), tmp_path).eval()
    assert _finite(before)
    assert _close(loaded(x), before, "float32")


def test_the_tied_decoder_of_bert(device: str) -> None:
    lucid.manual_seed(0)
    model = create_model(
        "bert_base_mlm",
        vocab_size=60,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    ).to(device)
    peft = get_peft_model(model, LoraConfig(r=2, target_modules=["decoder"], use_dora=True)).eval()
    logits = peft(input_ids=lucid.tensor([[2, 3]], device=device)).logits
    assert _finite(logits)


@pytest.mark.skipif(not metal_available(), reason="compiled executables run on Metal")
def test_a_compiled_dora_layer_with_a_zero_row() -> None:
    base, layer, x = _build("linear", "metal", "float32")
    compiled = lucid.compile(layer.eval())
    with lucid.no_grad():
        assert _close(compiled(x), base(x), "float32")
        _set_b(layer)
        assert _close(compiled(x), layer(x), "float32")


class TestBallOfRadiusZero:
    """OFT's and CPT's projections onto a ball divide by a norm too."""

    def test_oft_with_eps_zero(self, device: str) -> None:
        lucid.manual_seed(0)
        base = nn.Sequential(nn.Linear(4, 4)).to(device)
        x = lucid.randn(2, 4, device=device)
        expected = base(x)
        config = OFTConfig(r=0, oft_block_size=2, target_modules=["0"], coft=True, eps=0.0)
        out = get_peft_model(base, config)(x)
        assert _close(out, expected, "float32")

    def test_cpt_with_epsilon_zero(self, device: str) -> None:
        lucid.manual_seed(0)
        config = CPTConfig(
            cpt_token_ids=[1, 2],
            token_dim=8,
            task_type="CAUSAL_LM",
            opt_projection_epsilon=0.0,
            opt_projection_format_epsilon=0.0,
        )
        prompt = CPTEmbedding(config, nn.Embedding(5, 8)).to(device)
        assert bool((prompt.get_projection() == 0.0).all().item())
