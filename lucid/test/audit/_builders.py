"""Modules built by hand, for the classes a signature cannot describe.

The constructor ladder reads a class's own signature and fills each
parameter from its name or annotation.  That is right for a layer taking
sizes and has nothing to say about a class whose arguments are *other
objects with a relationship*: ``LoraModel(model, config)`` needs a model
that holds an ``nn.Linear`` and a config that names it, and
``lora.Linear(base_layer, adapter_name, r=0)`` declares a default
(``r=0``) that the class then refuses.  Guessing a value per parameter
name would put a ``model`` entry in a table every other class reads.

A builder returns a **fresh** instance every call: ``PeftModel`` rewrites
the model it is handed, so a shared one would arrive adapted.  Classes
are keyed by identity because ``Linear`` is also ``nn.Linear`` and four
quantised layers.
"""

import annotationlib
import atexit
import functools
import inspect
import shutil
import tempfile
from collections.abc import Callable, Iterator
from typing import Any

import lucid
import lucid.nn as nn
import lucid.peft as peft
from lucid.models import create_model
from lucid.peft import (
    AdamssConfig,
    BeftConfig,
    BOFTConfig,
    BoneConfig,
    C3AConfig,
    CPTConfig,
    CPTEmbedding,
    CPTModel,
    DeftConfig,
    DeloraConfig,
    FourierFTConfig,
    FrodConfig,
    GloraConfig,
    GraloraConfig,
    HiraConfig,
    HRAConfig,
    IA3Config,
    IA3Model,
    LilyConfig,
    LNTuningConfig,
    LoHaConfig,
    LoHaModel,
    LoKrConfig,
    LoKrModel,
    LoraConfig,
    LoraModel,
    MissConfig,
    OFTConfig,
    OSFConfig,
    PeanutConfig,
    PeftConfig,
    PeftMixedModel,
    PeftModel,
    PeftType,
    PolyConfig,
    PrefixEncoder,
    PromptEmbedding,
    PromptEncoder,
    PsoftConfig,
    PveraConfig,
    RandLoraConfig,
    RoadConfig,
    PacaConfig,
    ShiraConfig,
    SupertuningConfig,
    TinyLoraConfig,
    TrainableTokensConfig,
    UniLoraConfig,
    VBLoRAConfig,
    WaveFTConfig,
    XLoraConfig,
    XLoraModel,
)
from lucid.peft._modules_to_save import ModulesToSaveWrapper
from lucid.peft.tuners import MixedModel, lora
from lucid.peft.tuners._base import _TUNERS, _BaseTuner, _BaseTunerLayer
from lucid.peft.tuners.adalora import AdaLoraConfig, AdaLoraLayer, AdaLoraModel
from lucid.peft.tuners.adamss import AdamssLayer, AdamssModel
from lucid.peft.tuners.adamss import Linear as AdamssLinear
from lucid.peft.tuners.adaption_prompt import (
    AdaptedAttention,
    AdaptionPromptConfig,
    AdaptionPromptModel,
)
from lucid.peft.tuners.cartridge import CartridgeConfig, CartridgeEncoder, CartridgeModel
from lucid.peft.tuners.gralora import GraloraLayer
from lucid.peft.tuners.ia3 import IA3Layer
from lucid.peft.tuners.loha import LoHaLayer
from lucid.peft.tuners.lokr import LoKrLayer
from lucid.peft.tuners.multitask_prompt_tuning import (
    MultitaskPromptEmbedding,
    MultitaskPromptTuningConfig,
    MultitaskPromptTuningModel,
)
from lucid.peft.tuners.p_tuning import PromptEncoderConfig, PromptEncoderModel
from lucid.peft.tuners.prefix_tuning import PrefixTuningConfig, PrefixTuningModel
from lucid.peft.tuners.prompt_tuning import PromptTuningConfig, PromptTuningModel
from lucid.peft.tuners.road import RoadLayer
from lucid.peft.tuners.vera import VeraConfig, VeraLayer, VeraModel
from lucid.peft.tuners.xlora import XLoraClassifier
from lucid.test._helpers.special_tokens import NO_SPECIAL_TOKENS


def _base_model() -> nn.Module:
    """Two linear layers around a ReLU, at the audit's usual width of 4."""
    return nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))


def _text_model() -> nn.Module:
    """A one-layer GPT-2 language model, the smallest thing a prompt can be put in front of.

    Untied: a tied head is one ``Parameter`` under two names, which the module axis's
    state-dict count reads as a submodule registered twice.
    """
    return create_model(
        "gpt2_small_lm",
        vocab_size=16,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        max_position_embeddings=8,
        tie_word_embeddings=False,
        **NO_SPECIAL_TOKENS,
    )


@functools.cache
def _expert_directory() -> str:
    """A saved LoRA adapter for ``_text_model``, which X-LoRA loads as its one expert (removed at exit)."""
    directory = tempfile.mkdtemp(prefix="lucid-audit-xlora-")
    atexit.register(shutil.rmtree, directory, ignore_errors=True)
    peft.get_peft_model(_text_model(), LoraConfig(r=2, target_modules=["c_attn"])).save_pretrained(
        directory
    )
    return directory


#: The sizes a prompt encoder reads off the model, spelled out for a table of width 4.
_PROMPT_SIZES: dict[str, int] = {
    "token_dim": 4,
    "num_layers": 1,
    "num_attention_heads": 2,
    "num_transformer_submodules": 1,
}


def _config() -> LoraConfig:
    return LoraConfig(r=2, target_modules=["0", "2"])


#: A small module of each kind a tuner layer can wrap (its ``base_type=``).
_BASES: dict[type[nn.Module], Callable[[], nn.Module]] = {
    nn.Linear: lambda: nn.Linear(4, 3),
    nn.Conv1d: lambda: nn.Conv1d(2, 3, 3),
    nn.Conv2d: lambda: nn.Conv2d(2, 3, 3),
    nn.Conv3d: lambda: nn.Conv3d(2, 3, 3),
    nn.ConvTranspose1d: lambda: nn.ConvTranspose1d(2, 3, 3),
    nn.ConvTranspose2d: lambda: nn.ConvTranspose2d(2, 3, 3),
    nn.ConvTranspose3d: lambda: nn.ConvTranspose3d(2, 3, 3),
    nn.Embedding: lambda: nn.Embedding(5, 4),
    nn.MultiheadAttention: lambda: nn.MultiheadAttention(4, 2),
    # A layer that wraps any module (LN tuning) is built on a normalisation layer.
    nn.Module: lambda: nn.LayerNorm(4),
}

#: A small config of each method that is built from ``(module, adapter, config)`` alone, by its
#: ``PeftType``: it adapts the audit's two-linear model at ``0`` and ``2``, and fits any base ``_BASES`` holds.
#: A new method of that shape adds its row here and nowhere else: its tuner's and its layers'
#: builders follow from the registry below.
_EXAMPLE_CONFIGS: dict[PeftType, Callable[[], PeftConfig]] = {
    PeftType.OFT: lambda: OFTConfig(oft_block_size=2, target_modules=["0", "2"]),
    PeftType.BOFT: lambda: BOFTConfig(boft_block_size=2, target_modules=["0", "2"]),
    PeftType.HRA: lambda: HRAConfig(r=2, target_modules=["0", "2"]),
    PeftType.FOURIERFT: lambda: FourierFTConfig(n_frequency=4, target_modules=["0", "2"]),
    PeftType.LN_TUNING: lambda: LNTuningConfig(target_modules=["0", "2"]),
    PeftType.MISS: lambda: MissConfig(r=2, target_modules=["0", "2"]),
    PeftType.BONE: lambda: BoneConfig(r=2, target_modules=["0", "2"]),
    PeftType.RANDLORA: lambda: RandLoraConfig(r=2, target_modules=["0", "2"]),
    PeftType.VBLORA: lambda: VBLoRAConfig(
        r=2, num_vectors=4, vector_length=1, topk=2, target_modules=["0", "2"]
    ),
    PeftType.PACA: lambda: PacaConfig(r=2, random_seed=0, target_modules=["0", "2"]),
    PeftType.SHIRA: lambda: ShiraConfig(r=1, random_seed=0, target_modules=["0", "2"]),
    PeftType.C3A: lambda: C3AConfig(block_size=1, target_modules=["0", "2"]),
    PeftType.POLY: lambda: PolyConfig(r=2, n_tasks=2, n_skills=2, target_modules=["0", "2"]),
    PeftType.TRAINABLE_TOKENS: lambda: TrainableTokensConfig(
        token_indices=[1], target_modules=["0", "2"]
    ),
    # The methods of the reference's later releases: the loop below builds a tuner from the row of
    # each one in ``_TUNERS``.  CARTRIDGE (a prompt host) and SHADOW (refused) are not built from
    # module targets.
    PeftType.DELORA: lambda: DeloraConfig(r=2, target_modules=["0", "2"]),
    PeftType.GRALORA: lambda: GraloraConfig(r=2, gralora_k=2, target_modules=["0", "2"]),
    PeftType.HIRA: lambda: HiraConfig(r=2, target_modules=["0", "2"]),
    PeftType.GLORA: lambda: GloraConfig(r=2, target_modules=["0", "2"]),
    PeftType.DEFT: lambda: DeftConfig(r=2, target_modules=["0", "2"]),
    PeftType.PEANUT: lambda: PeanutConfig(r=2, target_modules=["0", "2"]),
    PeftType.UNILORA: lambda: UniLoraConfig(r=2, theta_d_length=16, target_modules=["0", "2"]),
    PeftType.PVERA: lambda: PveraConfig(r=2, target_modules=["0", "2"]),
    PeftType.TINYLORA: lambda: TinyLoraConfig(r=2, u=2, target_modules=["0", "2"]),
    PeftType.LILY: lambda: LilyConfig(r=2, target_modules=["0", "2"]),
    PeftType.ROAD: lambda: RoadConfig(group_size=2, target_modules=["0", "2"]),
    PeftType.PSOFT: lambda: PsoftConfig(r=2, target_modules=["0", "2"]),
    PeftType.OSF: lambda: OSFConfig(effective_rank=2, target_modules=["0", "2"]),
    PeftType.FROD: lambda: FrodConfig(sparse_rate=0.5, target_modules=["0", "2"]),
    PeftType.SUPERTUNING: lambda: SupertuningConfig(sparsity=0.5, target_modules=["0", "2"]),
    PeftType.WAVEFT: lambda: WaveFTConfig(n_frequency=4, target_modules=["0", "2"]),
    PeftType.BEFT: lambda: BeftConfig(target_modules=["0", "2"]),
    PeftType.ADAMSS: lambda: AdamssConfig(r=2, num_subspaces=2, target_modules=["0", "2"]),
}


def _example_config(layer: type[_BaseTunerLayer]) -> Callable[[], PeftConfig] | None:
    """The example config of the method whose layer family ``layer`` belongs to, if the table has one."""
    for peft_type, tuner in _TUNERS.items():
        if issubclass(tuner, _BaseTuner) and tuner._layer_types is layer._layer_types:
            return _EXAMPLE_CONFIGS.get(peft_type)
    return None


#: The config a layer family takes as its third argument, where its constructor wants one.
_LAYER_CONFIGS: dict[type[_BaseTunerLayer], Callable[[], PeftConfig]] = {
    IA3Layer: lambda: IA3Config(target_modules=["x"], feedforward_modules=[]),
    LoHaLayer: lambda: LoHaConfig(target_modules=["x"]),
    LoKrLayer: lambda: LoKrConfig(target_modules=["x"]),
    AdaLoraLayer: lambda: AdaLoraConfig(total_step=10, target_modules=["x"]),
    VeraLayer: lambda: VeraConfig(target_modules=["x"]),
    # The layer builder's base is nn.Linear(4, 3) and gralora_k must divide both sides; k=1 only has to build.
    GraloraLayer: lambda: GraloraConfig(r=2, gralora_k=1, target_modules=["x"]),
}


#: The base a layer family is built on where ``_BASES``'s does not fit it: RoAd pairs output features, so needs an even width.
_LAYER_BASES: dict[type[_BaseTunerLayer], Callable[[], nn.Module]] = {
    RoadLayer: lambda: nn.Linear(4, 4)
}


def _layer_types() -> Iterator[tuple[type[nn.Module], type[_BaseTunerLayer]]]:
    """Every registered ``(base_type, layer class)`` pair, over all tuner families."""
    seen: set[type] = set()
    stack: list[type[_BaseTunerLayer]] = [_BaseTunerLayer]
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        for base, layer in cls.__dict__.get("_layer_types", {}).items():
            if layer not in seen:
                seen.add(layer)
                yield base, layer


def _family_roots() -> Iterator[type[_BaseTunerLayer]]:
    """Every concrete layer-family root: a class that registers its own kinds, one of them Linear."""
    stack: list[type[_BaseTunerLayer]] = [_BaseTunerLayer]
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        kinds = cls.__dict__.get("_layer_types", {})
        if nn.Linear in kinds and not inspect.isabstract(cls):
            yield cls


def _layer_builder(base: type[nn.Module], layer: type[_BaseTunerLayer]) -> Callable[[], Any]:
    """Wrap a fresh ``base`` module in ``layer`` with a rank-2 adapter, giving it what it takes."""
    # Names and kinds only, so a forward reference is enough: reading the annotations
    # by value raised here, at import, when a layer named a type that is bound only for
    # type checkers, and took every module that imports this one down with it, the
    # signature guard (lucid/test/unit/test_public_signatures.py) included.
    parameters = inspect.signature(
        layer, annotation_format=annotationlib.Format.FORWARDREF
    ).parameters
    keywords = {name: 2 for name in ("r", "alpha") if name in parameters}
    # A layer taking ``**kwargs`` (lora.MultiheadAttention) forwards the rank to its base class.
    if "r" not in keywords and any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        keywords["r"] = 2
    make_config = next(
        (m for root, m in _LAYER_CONFIGS.items() if issubclass(layer, root)), _example_config(layer)
    )
    wants_config = "config" in parameters and make_config is not None
    make_base = next(
        (m for root, m in _LAYER_BASES.items() if issubclass(layer, root)), _BASES[base]
    )

    def build() -> Any:
        positional = [make_config()] if wants_config and make_config is not None else []
        return layer(make_base(), "default", *positional, **keywords)

    return build


class _Gate(nn.Module):
    """A module holding a bare 2-D parameter, the kind ``target_parameters`` adapts."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(lucid.randn(3, 4))

    def forward(self, x: lucid.Tensor) -> lucid.Tensor:
        return x @ self.w.mT


#: Class -> a zero-argument builder of one instance.
BUILDERS: dict[type, Callable[[], Any]] = {
    nn.AdaptiveLogSoftmaxWithLoss: lambda: nn.AdaptiveLogSoftmaxWithLoss(4, 10, [3, 6]),
    nn.RNNBase: lambda: nn.RNNBase("LSTM", 4, 4),
    LoraModel: lambda: LoraModel(_base_model(), _config(), adapter_name="default"),
    IA3Model: lambda: IA3Model(
        _base_model(),
        IA3Config(target_modules=["0", "2"], feedforward_modules=["2"]),
        adapter_name="default",
    ),
    LoHaModel: lambda: LoHaModel(
        _base_model(), LoHaConfig(r=2, target_modules=["0", "2"]), adapter_name="default"
    ),
    LoKrModel: lambda: LoKrModel(
        _base_model(), LoKrConfig(r=2, target_modules=["0", "2"]), adapter_name="default"
    ),
    AdaLoraModel: lambda: AdaLoraModel(
        _base_model(),
        AdaLoraConfig(init_r=2, total_step=10, target_modules=["0", "2"]),
        adapter_name="default",
    ),
    VeraModel: lambda: VeraModel(
        _base_model(), VeraConfig(r=2, target_modules=["0", "2"]), adapter_name="default"
    ),
    PeftModel: lambda: PeftModel(_base_model(), _config()),
    PromptTuningModel: lambda: PromptTuningModel(
        _text_model(), PromptTuningConfig(num_virtual_tokens=2, task_type="CAUSAL_LM")
    ),
    PrefixTuningModel: lambda: PrefixTuningModel(
        _text_model(), PrefixTuningConfig(num_virtual_tokens=2, task_type="CAUSAL_LM")
    ),
    PromptEncoderModel: lambda: PromptEncoderModel(
        _text_model(), PromptEncoderConfig(num_virtual_tokens=2, task_type="CAUSAL_LM")
    ),
    PromptEmbedding: lambda: PromptEmbedding(
        PromptTuningConfig(num_virtual_tokens=2, **_PROMPT_SIZES), nn.Embedding(5, 4)
    ),
    PrefixEncoder: lambda: PrefixEncoder(
        PrefixTuningConfig(num_virtual_tokens=2, encoder_hidden_size=4, **_PROMPT_SIZES)
    ),
    CartridgeModel: lambda: CartridgeModel(
        _text_model(), CartridgeConfig(num_virtual_tokens=2, task_type="CAUSAL_LM")
    ),
    CartridgeEncoder: lambda: CartridgeEncoder(
        CartridgeConfig(num_virtual_tokens=2, num_frozen_tokens=1, **_PROMPT_SIZES)
    ),
    MultitaskPromptTuningModel: lambda: MultitaskPromptTuningModel(
        _text_model(),
        MultitaskPromptTuningConfig(num_virtual_tokens=2, num_tasks=2, task_type="CAUSAL_LM"),
    ),
    CPTModel: lambda: CPTModel(
        _text_model(),
        CPTConfig(cpt_token_ids=[1, 2], cpt_tokens_type_mask=[1, 4], task_type="CAUSAL_LM"),
        adapter_name="default",
    ),
    CPTEmbedding: lambda: CPTEmbedding(
        CPTConfig(
            cpt_token_ids=[1, 2], cpt_tokens_type_mask=[1, 4], token_dim=4, task_type="CAUSAL_LM"
        ),
        nn.Embedding(5, 4),
    ),
    XLoraModel: lambda: XLoraModel(
        _text_model(),
        XLoraConfig(adapters={"a": _expert_directory()}, task_type="CAUSAL_LM"),
        adapter_name="default",
    ),
    XLoraClassifier: lambda: XLoraClassifier(
        XLoraConfig(hidden_size=4, adapters={"a": "unused"}), 1, 1, lucid.float32, "cpu"
    ),
    MultitaskPromptEmbedding: lambda: MultitaskPromptEmbedding(
        MultitaskPromptTuningConfig(num_virtual_tokens=2, num_tasks=2, **_PROMPT_SIZES),
        nn.Embedding(5, 4),
    ),
    PromptEncoder: lambda: PromptEncoder(
        PromptEncoderConfig(num_virtual_tokens=2, encoder_hidden_size=4, **_PROMPT_SIZES)
    ),
    lora.ParamWrapper: lambda: lora.ParamWrapper(_Gate(), "default", "w", r=2),
    lora.QuantizedLinear: lambda: lora.QuantizedLinear(
        nn.quantized.dynamic.Linear.from_float(nn.Linear(4, 3)), "default", r=2
    ),
    ModulesToSaveWrapper: lambda: ModulesToSaveWrapper(nn.Linear(4, 4), "default"),
}

# Every tuner layer registered by ``base_type=`` is built on a small module of
# that type, so a new layer kind or tuner family needs no hand row (LCD-712).
BUILDERS.update({layer: _layer_builder(base, layer) for base, layer in _layer_types()})
# A family root registers its own kinds and finds one from the module it wraps (LyCORIS, OFT,
# BOFT, HRA, FourierFT), so it is concrete: build every one that takes a Linear on a Linear.
BUILDERS.update({root: _layer_builder(nn.Linear, root) for root in _family_roots()})

# A tuner that wraps an attention module, not one of the audit's linears, is built on a decoder.
BUILDERS.update(
    {
        AdaptionPromptModel: lambda: AdaptionPromptModel(
            _text_model(),
            AdaptionPromptConfig(adapter_len=2, adapter_layers=1, task_type="CAUSAL_LM"),
            adapter_name="default",
        ),
        AdaptedAttention: lambda: AdaptedAttention(
            _text_model().transformer.h[0].attn,
            "default",
            AdaptionPromptConfig(adapter_len=2, adapter_layers=1),
        ),
    }
)

# Every tuner whose method has an example config is built on the audit's model with it.
BUILDERS.update(
    {
        tuner: (
            lambda tuner=tuner, make=_EXAMPLE_CONFIGS[peft_type]: tuner(
                _base_model(), make(), "default"
            )
        )
        for peft_type, tuner in _TUNERS.items()
        if issubclass(tuner, _BaseTuner) and peft_type in _EXAMPLE_CONFIGS
    }
)

# The host of several methods' adapters is no method's tuner: it is built with the first of them.
BUILDERS[MixedModel] = lambda: MixedModel(
    _base_model(), LoraConfig(r=2, target_modules=["0", "2"]), "default"
)
BUILDERS[PeftMixedModel] = lambda: PeftMixedModel(
    _base_model(), LoraConfig(r=2, target_modules=["0", "2"]), "default"
)

# Every task wrapper ``get_peft_model`` can return takes the same
# ``(model, config)`` pair as ``PeftModel``, so each public subclass is
# registered from the package rather than by hand (LCD-716).
BUILDERS.update(
    {
        cls: (lambda cls=cls: cls(_base_model(), _config()))
        for name in peft.__all__
        if isinstance(cls := getattr(peft, name), type)
        and issubclass(cls, PeftModel)
        and cls is not PeftModel
    }
)


def _same_weights[T](build: Callable[[], T]) -> Callable[[], T]:
    """``build`` with the default generator started at zero, so that two instances are made on the same weights."""

    def built() -> T:
        lucid.manual_seed(0)
        return build()

    return built


# AdaMSS's tensors are shaped by its base weights (the subspaces the rows fall into), so a state
# dict loads only into an instance built on the same weights: its builders start from a fixed seed.
BUILDERS.update(
    {cls: _same_weights(BUILDERS[cls]) for cls in (AdamssModel, AdamssLayer, AdamssLinear)}
)
