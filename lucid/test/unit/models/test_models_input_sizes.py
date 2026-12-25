"""A zoo model given a size it cannot take says so (LCD-1206).

Off-size inputs used to surface inside the engine — a concatenation, a
pooling layer, a matrix product — naming neither the model nor the size.
Every family that reads pixels is fed a few awkward sizes here: it either
forwards them or refuses them itself, with a ``ValueError``.  A new family is
picked up from the registry.
"""

import gc
import inspect
import traceback
from collections.abc import Callable
from typing import Any

import pytest

import lucid
from lucid.models import create_model
from lucid.models._registry import _REGISTRY
from lucid.test.unit.compile._zoo_matrix import SPECS, Spec, representative, shrink

_BATCH = 1
_DREAMERS = ("dreamer", "dreamer_v2", "dreamer_v3", "planet")


def _tiny_genie() -> dict[str, object]:
    out: dict[str, object] = dict(
        sample_size=(8, 8),
        num_frames=4,
        num_codes=16,
        code_dim=4,
        action_patch_size=4,
        action_dim=4,
        maskgit_steps=2,
        tokenizer_encoder_head_dim=8,
        tokenizer_decoder_head_dim=8,
        dynamics_head_dim=8,
    )
    for stack in (
        "tokenizer_encoder",
        "tokenizer_decoder",
        "action_encoder",
        "action_decoder",
        "dynamics",
    ):
        out.update({f"{stack}_layers": 1, f"{stack}_dim": 16, f"{stack}_heads": 2})
    return out


#: Families the field-name rules leave too large to run here.
_OVERRIDES: dict[str, dict[str, object]] = {
    "genie": _tiny_genie(),
    "stable_diffusion": dict(
        sample_size=32,
        downsample_factor=4,
        vae_block_out_channels=(32, 64, 64),
        unet_block_out_channels=(32, 64),
        attention_head_dim=32,
        cross_attention_dim=16,
        context_length=4,
    ),
}

#: Factories whose geometry differs from their family's smallest one.
_MORE_FACTORIES = (
    "attention_unet",
    "res_unet_2d",
    "unet_3d",
    "res_unet_3d",
    "yolo",
    "yolo_tiny",
    "yolo_v2",
    "yolo_v3_tiny",
)


def _factories() -> list[str]:
    """The smallest factory of every ``(family, task)`` that reads pixels."""
    pairs = {(e.family, e.task) for e in _REGISTRY.values()}
    names = {
        name
        for family, task in pairs
        if (name := representative(family, task)) is not None
        and _REGISTRY[name].model_class.__module__.split(".")[2] != "text"
    }
    return sorted(names | set(_MORE_FACTORIES))


def _build(name: str, **extra: object) -> tuple[str, Any, Any]:
    family = _REGISTRY[name].family
    config = _REGISTRY[name].default_config
    overrides = _OVERRIDES.get(family)
    if overrides is None:
        overrides = shrink(config)
        overrides.update(SPECS.get(family, Spec()).overrides)
    gc.collect()  # the previous case's model, cycles and all
    lucid.manual_seed(0)
    model = create_model(name, **{**overrides, **extra}).eval()
    return family, model, model.config


def _sides(family: str, config: Any) -> tuple[int, int]:
    """The frame size the small model is built for."""
    spec = SPECS.get(family, Spec())
    for size in (spec.size, getattr(config, "image_size", None)):
        if isinstance(size, int):
            return size, size
    size = getattr(config, "sample_size", None) or getattr(config, "input_size", 64)
    return (size, size) if isinstance(size, int) else (size[0], size[1])


def _inputs(
    family: str, model: Any, config: Any, sides: tuple[int, ...]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """One batch whose spatial sides are ``sides``."""
    lucid.manual_seed(1)
    channels = int(getattr(config, "in_channels", 3))
    kind = type(model).__name__
    height, width = sides[-2], sides[-1]

    def images() -> lucid.Tensor:
        return lucid.rand(_BATCH, channels, *sides)

    def clips(frames: int) -> lucid.Tensor:
        return lucid.rand(_BATCH, frames, channels, height, width)

    if family in ("vjepa", "vjepa2"):
        return (clips(config.num_frames),), {}
    if family in _DREAMERS:
        frames, actions = clips(3), lucid.randn(_BATCH, 3, config.action_dim)
        if not kind.endswith("WorldModeling"):
            return (frames, actions), {}
        extra = [lucid.randn(_BATCH, 3)]
        if getattr(config, "pcont", False):
            extra.append(lucid.ones(_BATCH, 3))
        return (frames, actions, *extra), {}
    if family == "vjepa2_ac":
        steps = config.num_frames - 1
        return (
            clips(config.num_frames),
            lucid.randn(_BATCH, steps, config.action_dim),
            lucid.randn(_BATCH, steps, config.state_dim),
        ), {}
    if family == "clip":
        prompts = lucid.randint(0, config.vocab_size, (3, config.context_length))
        return (images(), prompts), {}
    if family in ("rcnn", "fast_rcnn"):
        box = lucid.tensor([[1.0, 1.0, max(width * 0.6, 3), max(height * 0.6, 3)]])
        return (images(), [box] * _BATCH), {}
    if family == "diamond":
        length = config.conditioning_frames
        history = clips(length)
        actions = lucid.randint(0, config.num_actions, (_BATCH, length))
        if kind == "DIAMONDModel":
            return (history, actions, images()), {}
        return (history, actions), {"horizon": 2}
    if family == "genie":
        if kind == "GenieModel":
            return (clips(config.num_frames),), {}
        return (clips(1), lucid.zeros(_BATCH, 1).long()), {}
    if family == "stable_diffusion":
        context = lucid.randn(_BATCH, 4, config.cross_attention_dim)
        return (images(), context, lucid.tensor([1])), {}
    if family == "nice":
        return (lucid.rand(_BATCH, channels * height * width),), {}

    args: list[Any] = []
    for param in list(inspect.signature(type(model).forward).parameters.values())[1:]:
        if param.name in ("x", "sample", "images", "pixel_values", "latent", "z"):
            args.append(images())
        elif param.default is not inspect.Parameter.empty:
            continue
        elif param.name in ("timestep", "timesteps", "sigma_idx", "labels"):
            args.append(lucid.zeros(_BATCH).long())
        elif param.name in ("t", "r", "s"):
            args.append(lucid.full((_BATCH,), 0.5 if param.name == "t" else 0.25))
        else:
            raise LookupError(f"no input rule for {kind}.forward({param.name})")
    return tuple(args), {}


def _refusal(run: Callable[[], object]) -> tuple[object, str | None]:
    """``(output, None)``, or ``(None, fault)`` where ``fault`` is ``""`` if clean."""
    try:
        with lucid.no_grad():
            return run(), None
    except ValueError as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        clean = "lucid/models/" in frame.filename and "Mismatch" not in str(error)
        return None, "" if clean else f"{type(error).__name__}: {error}"
    except Exception as error:  # any other kind is a fault to report
        return None, f"{type(error).__name__}: {error}"


def _picture(output: object) -> lucid.Tensor | None:
    """The output that must have the input's size, if the model has one."""
    for name in ("sample", "reconstruction", "logits"):
        value = getattr(output, name, None)
        if isinstance(value, lucid.Tensor) and value.ndim >= 4:
            return value
    return None


def _awkward(base: tuple[int, ...]) -> list[tuple[int, ...]]:
    height, width = base[-2], base[-1]
    lead = base[:-2]
    return [
        (*lead, height + 1, width + 1),
        (*lead, height + 7, width + 7),
        (*lead, height, width * 3 // 2),
        (*lead, height + 2, width + 4),
        (*(17 for _ in lead), 17, 23),
        (*(2 for _ in lead), 2, 2),
    ]


@pytest.mark.parametrize("name", _factories())
def test_an_awkward_size_forwards_or_is_refused_by_the_model(name: str) -> None:
    family, model, config = _build(name)
    spatial = int(getattr(config, "spatial_dims", getattr(config, "dim", 2)))
    volume = name.endswith("_3d") or (family == "attention_unet" and spatial == 3)
    base = (16, 16, 16) if volume else _sides(family, config)
    faults: list[str] = []
    for sides in [base, *_awkward(base)]:
        args, kwargs = _inputs(family, model, config, sides)
        output, fault = _refusal(lambda: model(*args, **kwargs))
        if fault:
            faults.append(f"{sides}: {fault[:200]}")
        elif fault == "" and sides == base:
            faults.append(f"{sides}: refused the size the model is built for")
        elif fault is None and sides != base:
            picture = _picture(output)
            # A token grid (ViT reconstructions, rollouts) is not a picture.
            if picture is not None and family not in ("genie", "diamond"):
                got = tuple(picture.shape[-len(sides) :])
                if got != sides:
                    faults.append(f"{sides}: answered with a {got} picture")
    assert not faults, "\n".join(faults)


#: ``(factory, overrides, sides that forward, sides the model refuses)`` — the
#: edge of each rule, so a check can never come to refuse a size that works.
_EDGES: list[tuple[str, dict[str, object], list[int], list[int]]] = [
    ("alexnet", {}, [63], [62]),
    ("zfnet", {}, [63], [62]),
    ("googlenet", {}, [31], [30]),
    ("inception_v3", {}, [75], [74]),
    ("inception_v4", {}, [75], [74]),
    ("inception_resnet_v2", {}, [75], [74]),
    ("xception", {}, [7], [6]),
    ("coatnet_0", {}, [31], [30]),
    ("convnext_tiny", {}, [32], [31]),
    ("inception_next_tiny", {}, [32], [31]),
    ("cvt_13", {}, [3], [2]),
    ("vgg_11", {}, [32], [31]),
    ("densenet_121", {}, [29], [28]),
    ("densenet_121", {"block_config": (1, 1)}, [5], [4]),
    ("pvt_v2_b0", {}, [29], [28]),
    ("pvt_v2_b0", {"sr_ratios": (4, 4, 2, 1)}, [25], [24]),
    ("pvt_v2_b2_li", {}, [1], []),
    ("se_resnet_18", {}, [5], [4]),
    ("se_resnet_18", {"legacy_pool": False}, [1], []),
    ("yolo", {}, [31], [30]),
    ("yolo_tiny", {}, [64], [63]),
    ("yolo_v3_tiny", {}, [32], [31]),
    ("yolo_v2", {}, [32, 47, 64], [31, 48, 63]),
    ("fast_rcnn", {}, [16], [15]),
    ("unet", {"base_channels": 4, "depth": 3}, [8, 9], [7]),
    ("attention_unet", {"base_channels": 4, "depth": 2}, [4, 5], [3]),
    ("ddpm_cifar", {"channel_mult": (1, 1, 1)}, [4, 12], [2, 6]),
    ("ncsn_cifar", {"backbone": "refinenet", "act_fn": "elu"}, [4, 5], [3]),
    ("vqvae", {"num_downsample_layers": 3}, [8, 16], [4, 12]),
    ("dreamer", {}, [62, 77], [61, 78]),
    ("dreamer_world_model", {}, [64], [63, 65]),
    ("diamond_world_model", {}, [64], [65, 32]),
]


@pytest.mark.parametrize(
    ("name", "extra", "works", "refused"),
    _EDGES,
    ids=[f"{n}-{i}" for i, (n, *_) in enumerate(_EDGES)],
)
def test_the_edge_of_each_rule(
    name: str, extra: dict[str, object], works: list[int], refused: list[int]
) -> None:
    family, model, config = _build(name, **extra)
    for side in works:
        args, kwargs = _inputs(family, model, config, (side, side))
        _, fault = _refusal(lambda: model(*args, **kwargs))
        assert fault is None, f"{side} no longer forwards: {fault!r}"
    for side in refused:
        args, kwargs = _inputs(family, model, config, (side, side))
        _, fault = _refusal(lambda: model(*args, **kwargs))
        assert fault == "", f"{side}: {'forwarded' if fault is None else fault}"


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["depth", "height", "width"])
def test_attention_unet_3d_takes_an_odd_side_on_every_axis(axis: int) -> None:
    """The decoder padded only the last two axes, so an odd depth failed."""
    model = create_model("attention_unet_3d", base_channels=4, depth=2).eval()
    sides = [8, 8, 8]
    sides[axis] = 11
    x = lucid.randn(1, model.config.in_channels, *sides)
    with lucid.no_grad():
        assert tuple(model(x).logits.shape[2:]) == tuple(sides)
