"""JiT — configuration, variants, training behaviour and sampling.

Values against the official release are in ``test_models_jit_reference``.
"""

import math

import pytest

import lucid
import lucid.nn as nn
import lucid.weights as weights_mod
from lucid.models import create_model, list_models
from lucid.models.generative.jit import JiTConfig, JiTForImageGeneration, JiTModel, jit_base_16
from lucid.nn._shadow import shadow_alloc
from lucid.test._helpers.compare import assert_close
from lucid.weights import WeightEntry, WeightsEnum

_TINY: dict[str, object] = dict(
    sample_size=8,
    patch_size=4,
    hidden_size=32,
    depth=4,
    num_heads=4,
    bottleneck_dim=8,
    num_classes=5,
    in_context_len=3,
    in_context_start=2,
)

# factory -> (image, patch, width, depth, heads, bottleneck, start, dropout, noise,
#             guidance, parameters, the paper's rounded figure in millions)
_VARIANTS = {
    "jit_base_16": (256, 16, 768, 12, 12, 128, 4, 0.0, 1.0, 3.0, 131_123_712, 131),
    "jit_base_32": (512, 32, 768, 12, 12, 128, 4, 0.0, 2.0, 3.0, 133_190_400, 133),
    "jit_base_64": (1024, 64, 768, 12, 12, 128, 4, 0.0, 4.0, 1.0, 141_457_152, 141),
    "jit_large_16": (256, 16, 1024, 24, 16, 128, 8, 0.0, 1.0, 2.4, 458_877_664, 459),
    "jit_large_32": (512, 32, 1024, 24, 16, 128, 8, 0.0, 2.0, 2.5, 461_534_176, 462),
    "jit_huge_16": (256, 16, 1280, 32, 16, 256, 10, 0.2, 1.0, 2.2, 952_514_368, 953),
    "jit_huge_32": (512, 32, 1280, 32, 16, 256, 10, 0.2, 2.0, 2.3, 956_055_616, 956),
    "jit_giant_16": (256, 16, 1664, 40, 16, 256, 10, 0.2, 1.0, 2.2, 2_007_130_000, 2000),
    "jit_giant_32": (512, 32, 1664, 40, 16, 256, 10, 0.2, 2.0, 1.0, 2_011_555_984, 2000),
}


def _model(**overrides: object) -> JiTForImageGeneration:
    lucid.manual_seed(0)
    return JiTForImageGeneration(JiTConfig(**{**_TINY, **overrides}))  # type: ignore[arg-type]


def _randomise(module: nn.Module, seed: int = 1) -> None:
    lucid.manual_seed(seed)
    with lucid.no_grad():
        for parameter in module.parameters():
            noise = lucid.randn(parameter.shape, device=parameter.device.type)
            parameter.copy_(noise.to(parameter.dtype) * 0.1)


def _inputs(device: str = "cpu") -> tuple[lucid.Tensor, lucid.Tensor, lucid.Tensor]:
    lucid.manual_seed(2)
    x = lucid.randn(2, 3, 8, 8).to(device)
    return (x, lucid.tensor([0.2, 0.7], device=device), lucid.tensor([1, 3], device=device).long())


# ── variants ──────────────────────────────────────────────────────────────


def test_the_family_registers_the_paper_variants_and_no_other() -> None:
    expected = set(_VARIANTS) | {f"{name}_gen" for name in _VARIANTS}
    assert set(list_models(family="jit")) == expected


@pytest.mark.parametrize("name", list(_VARIANTS))
def test_a_variant_has_the_paper_settings_and_parameters(name: str) -> None:
    image, patch, width, depth, heads, bottleneck, start, dropout, noise, scale, count, paper = (
        _VARIANTS[name]
    )
    with shadow_alloc():
        model = create_model(name)
        generator = create_model(f"{name}_gen")
    config = model.config
    assert isinstance(config, JiTConfig)
    assert generator.config == config
    assert (
        config.sample_size,
        config.patch_size,
        config.hidden_size,
        config.depth,
        config.num_heads,
        config.bottleneck_dim,
        config.in_context_start,
        config.dropout,
        config.noise_scale,
        config.guidance_scale,
    ) == (image, patch, width, depth, heads, bottleneck, start, dropout, noise, scale)
    assert config.num_patches == 256 and config.in_context_len == 32
    assert config.guidance_interval == ((0.1, 1.0) if scale != 1.0 else (0.0, 1.0))
    built = sum(int(p.numel()) for p in model.parameters())
    assert built == count
    # The paper rounds to whole millions; the giant models to "2B".
    assert round(built / 1e9) == 2 if paper == 2000 else round(built / 1e6) == paper


@pytest.mark.parametrize("name", ["jit_base_64", "jit_giant_16", "jit_giant_32_gen"])
def test_pretrained_is_refused_where_nothing_was_released(name: str) -> None:
    with pytest.raises(NotImplementedError, match="No pretrained weights are published"):
        create_model(name, pretrained=True)


@pytest.mark.parametrize(
    "name", [n for n, row in _VARIANTS.items() if row[9] != 1.0 and row[3] < 40]
)
@pytest.mark.parametrize("suffix", ["", "_gen"])
def test_pretrained_loads_the_released_checkpoint(
    name: str, suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The factory hands the bare network and its own checkpoint to the loader."""
    seen: list[tuple[object, WeightEntry]] = []

    def spy(model: object, weights: WeightsEnum, *, name: str) -> None:
        seen.append((model, weights.entry))

    monkeypatch.setattr(weights_mod, "load_weight_entry", spy)
    with shadow_alloc():
        model = create_model(name + suffix, pretrained=True)
    ((target, entry),) = seen
    assert target is (model.jit if suffix else model)
    assert f"/{name.replace('_', '-')}/" in entry.url
    assert entry.meta["num_params"] == _VARIANTS[name][10]
    for field, value in entry.requires_config.items():
        assert getattr(model.config, field) == value


def test_pretrained_refuses_another_architecture() -> None:
    """Refused before the download: neither field shows in a tensor shape."""
    with pytest.raises(RuntimeError, match="num_heads"):
        create_model("jit_base_16", pretrained=True, num_heads=6)


def test_the_factory_takes_overrides() -> None:
    model = jit_base_16(sample_size=32, hidden_size=16, depth=2, num_heads=2, in_context_start=1)
    assert isinstance(model, JiTModel) and model.config.sample_size == 32


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sample_size": 10}, "divisible"),
        ({"num_heads": 3}, "divisible"),
        ({"hidden_size": 24, "num_heads": 4}, "rotary"),
        ({"in_context_start": 4}, "in_context_start"),
        ({"in_context_start": -1}, "in_context_start"),
        ({"noise_scale": 0.0}, "noise_scale"),
        ({"time_eps": 0.0}, "time_eps"),
        ({"guidance_interval": (0.5, 0.2)}, "guidance_interval"),
        ({"guidance_interval": (0.0, 1.5)}, "guidance_interval"),
        ({"sampling_method": "rk44"}, "sampling_method: unknown method"),
        ({"sampling_method": "dopri5"}, "sampling_method: .* is adaptive"),
        ({"out_channels": 6}, "in_channels"),
        ({"bottleneck_dim": 0}, "bottleneck_dim"),
        ({"dropout": 1.0}, "dropout"),
    ],
)
def test_the_config_refuses(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        JiTConfig(**{**_TINY, **overrides})  # type: ignore[arg-type]


def test_without_class_tokens_the_start_is_not_read() -> None:
    model = _model(in_context_len=0, in_context_start=99).jit.eval()
    assert "in_context_embed" not in model.state_dict()
    x, t, y = _inputs()
    assert tuple(model(x, t, y).sample.shape) == (2, 3, 8, 8)


def test_the_state_dict_is_the_release_layout_renamed() -> None:
    keys = set(_model(depth=1, in_context_start=0).jit.state_dict())
    block = "blocks.0."
    assert keys == {
        "patch_embed.proj1.weight",
        "patch_embed.proj2.weight",
        "patch_embed.proj2.bias",
        "pos_embed",
        "in_context_embed",
        "time_mlp.0.weight",
        "time_mlp.0.bias",
        "time_mlp.2.weight",
        "time_mlp.2.bias",
        "label_embed.weight",
        *(
            block + name
            for name in (
                "norm1.weight",
                "norm2.weight",
                "attn.q_norm.weight",
                "attn.k_norm.weight",
                "attn.qkv.weight",
                "attn.qkv.bias",
                "attn.proj.weight",
                "attn.proj.bias",
                "mlp.w12.weight",
                "mlp.w12.bias",
                "mlp.w3.weight",
                "mlp.w3.bias",
                "ada_ln.1.weight",
                "ada_ln.1.bias",
            )
        ),
        "final.norm.weight",
        "final.ada_ln.1.weight",
        "final.ada_ln.1.bias",
        "final.proj.weight",
        "final.proj.bias",
    }


# ── initialisation ────────────────────────────────────────────────────────


def test_an_untrained_network_returns_zero() -> None:
    model = _model().jit.eval()
    x, t, y = _inputs()
    assert float(model(x, t, y).sample.abs().max().item()) == 0.0


def test_initialisation_follows_the_release() -> None:
    lucid.manual_seed(0)
    model = JiTModel(
        JiTConfig(
            sample_size=64,
            hidden_size=256,
            depth=2,
            num_heads=4,
            bottleneck_dim=64,
            num_classes=100,
            in_context_len=8,
            in_context_start=1,
        )
    )
    state = dict(model.named_parameters())

    def xavier(name: str, fan_in: int, fan_out: int) -> None:
        bound = math.sqrt(6.0 / (fan_in + fan_out))
        weight = state[name]
        assert float(weight.abs().max().item()) <= bound * (1 + 1e-6), name
        assert float(weight.std().item()) == pytest.approx(bound / math.sqrt(3.0), rel=0.05), name

    xavier("patch_embed.proj1.weight", 3 * 16 * 16, 64)
    xavier("patch_embed.proj2.weight", 64, 256)
    xavier("blocks.0.attn.qkv.weight", 256, 768)
    xavier("blocks.1.mlp.w12.weight", 256, 2 * 682)
    for name in ("label_embed.weight", "time_mlp.0.weight", "in_context_embed"):
        assert float(state[name].std().item()) == pytest.approx(0.02, rel=0.05), name
    for name, value in state.items():
        if ".ada_ln." in name or name.startswith("final.proj") or name.endswith("bias"):
            assert float(value.abs().max().item()) == 0.0, name
        elif "norm" in name and name.endswith("weight"):
            assert value.tolist() == [1.0] * int(value.numel()), name


# ── forward ───────────────────────────────────────────────────────────────


def test_a_batch_answers_as_its_samples_alone(device: str) -> None:
    model = _model().jit.eval()
    _randomise(model)
    model = model.to(device)
    x, t, y = _inputs(device)
    both = model(x, t, y).sample
    for row in range(2):
        alone = model(x[row : row + 1], t[row : row + 1], y[row : row + 1]).sample
        assert_close(alone[0], both[row], atol=1e-5, rtol=1e-5)


def test_missing_labels_are_the_null_class() -> None:
    model = _model().jit.eval()
    _randomise(model)
    x, t, _ = _inputs()
    assert_close(model(x, t).sample, model(x, t, lucid.tensor([5, 5]).long()).sample)


def test_the_forward_refuses_what_does_not_match() -> None:
    model = _model().jit.eval()
    x, t, y = _inputs()
    with pytest.raises(ValueError, match="sample must be"):
        model(x[:, :1], t, y)
    with pytest.raises(ValueError, match="sample_size"):
        model(lucid.randn(2, 3, 16, 16), t, y)
    with pytest.raises(ValueError, match="timestep must be"):
        model(x, t[:1], y)
    with pytest.raises(ValueError, match="class_labels must be"):
        model(x, t, y[:1])


def test_dropout_acts_in_training_and_only_in_the_middle_blocks() -> None:
    model = _model(dropout=0.5).jit
    assert [block.mlp.dropout for block in model.blocks] == [0.0, 0.5, 0.5, 0.0]
    assert [block.attn.proj_dropout for block in model.blocks] == [0.0, 0.5, 0.5, 0.0]
    _randomise(model)
    x, t, y = _inputs()
    model.train()
    assert float((model(x, t, y).sample - model(x, t, y).sample).abs().max().item()) > 0.0
    model.eval()
    assert_close(model(x, t, y).sample, model(x, t, y).sample, atol=0.0)


def test_half_precision_runs_and_keeps_the_rotary_tables_wide(device: str) -> None:
    model = _model().to(device).eval()
    _randomise(model)
    x, t, y = _inputs(device)
    full = model.jit(x, t, y).sample
    model = model.to(lucid.float16)
    assert model.jit.rope_cos.dtype == lucid.float32
    assert model.jit.pos_embed.dtype == lucid.float16
    half = model.jit(x.to(lucid.float16), t, y).sample
    assert half.dtype == lucid.float16
    assert_close(half.to(lucid.float32), full, atol=2e-2, rtol=2e-2)
    out = model(x.to(lucid.float16), y)
    assert out.loss.dtype == lucid.float16 and math.isfinite(float(out.loss.item()))
    assert model.generate(1, labels=y[:1], steps=2).samples.dtype == lucid.float16


@pytest.mark.skipif(not lucid.metal.is_available(), reason="metal unavailable")
def test_metal_matches_the_cpu() -> None:
    model = _model().jit.eval()
    _randomise(model)
    x, t, y = _inputs()
    cpu = model(x, t, y).sample
    model.to("metal")
    assert model.rope_cos.device.type == "metal"
    gpu = model(x.to("metal"), t.to("metal"), y.to("metal")).sample
    assert_close(gpu.to("cpu"), cpu, atol=1e-5, rtol=1e-4)


# ── training ──────────────────────────────────────────────────────────────


def test_labels_are_dropped_only_in_training() -> None:
    model = _model(class_dropout=1.0)
    seen: list[list[int]] = []
    hook = model.jit.label_embed.register_forward_pre_hook(
        lambda _module, args: seen.append(args[0].tolist())
    )
    x, _, y = _inputs()
    model.train()(x, y)
    model.eval()(x, y)
    model(x)
    hook.remove()
    assert seen == [[5, 5], [1, 3], [5, 5]]


def test_training_times_are_the_logistic_of_a_normal() -> None:
    model = _model()
    lucid.manual_seed(0)
    time = model._sample_times(20000, "cpu")
    logit = lucid.log(time / (1.0 - time))
    assert float(logit.mean().item()) == pytest.approx(-0.8, abs=0.02)
    assert float(logit.std().item()) == pytest.approx(0.8, abs=0.02)


def test_the_training_noise_has_the_configured_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _model(noise_scale=4.0, sample_size=32, patch_size=8).eval()
    seen: list[float] = []
    original = model._velocity_loss

    def record(*args: lucid.Tensor) -> object:
        seen.append(float(args[3].std().item()))
        return original(*args)

    monkeypatch.setattr(model, "_velocity_loss", record)
    lucid.manual_seed(0)
    model(lucid.zeros(4, 3, 32, 32))
    assert seen == [pytest.approx(4.0, rel=0.05)]


def test_a_tiny_network_overfits_a_batch(device: str) -> None:
    model = _model(class_dropout=0.0).to(device).train()
    x, _, y = _inputs(device)
    x = x.clamp(-1.0, 1.0)
    time = lucid.tensor([0.3, 0.7], device=device)
    noise = lucid.randn(x.shape, device=device)
    optimizer = lucid.optim.AdamW(model.parameters(), lr=1e-2)
    losses: list[float] = []
    for _ in range(60):
        optimizer.zero_grad()
        out = model._velocity_loss(x, y, time, noise)
        out.loss.backward()
        optimizer.step()
        losses.append(float(out.loss.item()))
    assert losses[-1] < 0.3 * losses[0], (losses[0], losses[-1])


# ── sampling ──────────────────────────────────────────────────────────────


def _calls(model: JiTForImageGeneration, **kwargs: object) -> list[int]:
    """The batch size of every network evaluation of one ``generate``."""
    rows: list[int] = []
    hook = model.jit.register_forward_pre_hook(
        lambda _module, args: rows.append(int(args[0].shape[0]))
    )
    model.generate(**kwargs)  # type: ignore[arg-type]
    hook.remove()
    return rows


def test_the_sampler_evaluates_each_pass_it_needs_and_no_other() -> None:
    model = _model().eval()
    y = lucid.tensor([1, 2]).long()
    # Heun: two evaluations a step, one for the closing Euler step.
    assert _calls(model, n_samples=2, labels=y, steps=4, guidance_scale=1.0) == [2] * 7
    assert _calls(model, n_samples=2, steps=4, guidance_scale=3.0) == [2] * 7
    assert _calls(model, n_samples=2, labels=y, steps=4, guidance_scale=3.0) == [4] * 7
    assert _calls(model, n_samples=2, labels=y, steps=4, method="euler") == [2] * 4
    assert _calls(model, n_samples=2, labels=y, steps=1, guidance_scale=3.0) == [4]


def test_guidance_is_on_inside_the_interval_only() -> None:
    model = _model(guidance_interval=(0.25, 0.75), sampling_method="euler").eval()
    y = lucid.tensor([1]).long()
    # Times 0, 0.25, 0.5, 0.75: only 0.5 is strictly inside.
    assert _calls(model, labels=y, steps=4, guidance_scale=3.0) == [1, 1, 2, 1]
    # A low end of zero counts the time zero in.
    zero = _model(guidance_interval=(0.0, 0.5), sampling_method="euler").eval()
    assert _calls(zero, labels=y, steps=4, guidance_scale=3.0) == [2, 2, 1, 1]


@pytest.mark.parametrize("spelling", ["heun", "Heun", "heun2", "HEUN2"])
def test_a_spelling_of_heun_is_heun(spelling: str) -> None:
    want = _model().eval()
    start = lucid.randn(1, 3, 8, 8)
    drawn = want.generate(1, steps=3, noise=start, method="heun").samples
    assert_close(want.generate(1, steps=3, noise=start, method=spelling).samples, drawn, atol=0.0)


def test_any_fixed_step_method_ends_on_an_euler_step() -> None:
    """``t = 1`` is where the velocity is singular, so no method may evaluate there."""
    model, y = _model().eval(), lucid.tensor([3]).long()
    assert len(_calls(model, n_samples=1, labels=y, steps=4, method="rk4")) == 3 * 4 + 1
    assert len(_calls(model, n_samples=1, labels=y, steps=4, method="heun")) == 3 * 2 + 1
    assert len(_calls(model, n_samples=1, labels=y, steps=1, method="rk4")) == 1


def test_heun_judges_the_interval_at_each_evaluation() -> None:
    model = _model(guidance_interval=(0.25, 0.75)).eval()
    y = lucid.tensor([1]).long()
    # (0, .25), (.25, .5), (.5, .75), (.75, -): inside only at 0.5.
    assert _calls(model, labels=y, steps=4, guidance_scale=3.0) == [1, 1, 1, 2, 2, 1, 1]


def test_the_drawn_start_is_scaled_noise_and_a_given_one_is_not() -> None:
    model = _model(noise_scale=2.0).eval()
    lucid.manual_seed(7)
    drawn = model.generate(2, steps=1).samples
    lucid.manual_seed(7)
    start = lucid.randn(2, 3, 8, 8) * 2.0
    assert_close(model.generate(2, steps=1, noise=start).samples, drawn, atol=0.0)
    # The untrained network says the clean image is zero, so one Euler step
    # from 0 to 1 ends at z + (0 - z) / 1.
    assert float(drawn.abs().max().item()) == 0.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": 0}, "steps"),
        ({"guidance_scale": -1.0}, "guidance_scale"),
        ({"guidance_scale": float("inf")}, "guidance_scale"),
        ({"method": "rk44"}, "unknown method"),
        ({"method": "dopri5"}, "is adaptive"),
        ({"labels": lucid.tensor([1]).long()}, "labels must be"),
        ({"noise": lucid.zeros(2, 3, 4, 4)}, "noise must be"),
    ],
)
def test_generate_refuses(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model().eval().generate(2, **kwargs)  # type: ignore[arg-type]
