"""The ``"astra"`` and ``"nora"`` LoRA initialisations.

Unit values follow the definitions (NoRA: the columns of ``A`` have unit length; Astra:
``B`` holds the leading eigenvectors of the output covariance, ``A = B.T W`` and the base
keeps ``W - s B A``); the ``parity`` tests build the same adapters in the reference library
and compare what does not depend on the sign an eigensolver picks.
"""

import warnings
from pathlib import Path
from types import ModuleType

import pytest

import lucid
import lucid.linalg as linalg
import lucid.nn as nn
from lucid.peft import LoraConfig, PeftModel, get_peft_model
from lucid.peft.tuners.lora import AstraConfig, preprocess_astra
from lucid.test.unit.peft._parity import adapter_library, gap
from lucid.test.unit.peft._tuner_recipes import same


def _net() -> nn.Sequential:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 4))


def _data() -> lucid.Tensor:
    lucid.manual_seed(1)
    return lucid.randn(32, 6)


def _config(**kw: object) -> LoraConfig:
    given: dict[str, object] = {
        "r": 2,
        "lora_alpha": 2,
        "target_modules": ["0", "2"],
        "init_lora_weights": "astra",
        "astra_config": AstraConfig(),
        **kw,
    }
    return LoraConfig(**given)  # type: ignore[arg-type]


class TestNora:
    def test_the_columns_of_a_have_unit_length_and_b_is_zero(self, device: str) -> None:
        net = _net().to(device)
        get_peft_model(net, LoraConfig(r=3, target_modules=["0"], init_lora_weights="NoRA"))
        a = net[0].lora_A["default"].weight
        assert bool(lucid.allclose(linalg.norm(a, dim=0), lucid.ones(6, device=device), atol=1e-6))
        assert bool((net[0].lora_B["default"].weight == 0).all().item())

    def test_the_adapter_starts_as_the_base_and_its_config_keeps_the_name(self) -> None:
        net, x = _net(), _data()
        base = net(x)
        config = LoraConfig(r=2, target_modules=["0"], init_lora_weights="nora")
        assert config.init_lora_weights == "nora"
        assert same(get_peft_model(net, config)(x), base)

    def test_bias_factors_need_a_plain_start(self) -> None:
        with pytest.raises(ValueError, match="lora_bias=True is only supported"):
            LoraConfig(init_lora_weights="nora", lora_bias=True)


class TestAstraConfig:
    def test_a_missing_config_is_made_with_a_warning(self) -> None:
        with pytest.warns(UserWarning, match="Using default Astra config"):
            config = LoraConfig(init_lora_weights="astra", target_modules=["0"])
        assert config.astra_config == AstraConfig()

    def test_a_config_without_the_initialisation_warns(self) -> None:
        with pytest.warns(UserWarning, match="will be ignored"):
            LoraConfig(astra_config=AstraConfig())

    def test_target_parameters_are_refused(self) -> None:
        with pytest.raises(ValueError, match="`target_parameters` is not supported with Astra"):
            _config(target_modules=None, target_parameters=["0.weight"])


class TestPreprocess:
    def test_the_adapter_starts_as_the_base_and_b_is_orthonormal(self, device: str) -> None:
        net, x = _net().to(device), _data().to(device)
        base = net(x)
        weight = net[0].weight.clone()
        config = _config()
        preprocess_astra(net, config, run_model=lambda: net(x))
        peft = get_peft_model(net, config)
        assert bool(lucid.allclose(peft(x), base, atol=1e-5))
        a, b = net[0].lora_A["default"].weight, net[0].lora_B["default"].weight
        identity = lucid.eye(2, device=device)
        assert bool(lucid.allclose(b.mT @ b, identity, atol=1e-5))
        assert bool(lucid.allclose(a, b.mT @ weight, atol=1e-5))
        assert bool(lucid.allclose(net[0].base_layer.weight + b @ a, weight, atol=1e-5))

    def test_the_vectors_are_the_leading_ones_of_the_output_covariance(self) -> None:
        net, x = _net(), _data()
        output = net[0](x)
        scaled = output / output.max().abs()
        _, vectors = linalg.eigh(scaled.mT @ scaled)
        config = _config(target_modules=["0"])
        preprocess_astra(net, config, run_model=lambda: net(x))
        get_peft_model(net, config)
        b = net[0].lora_B["default"].weight
        lead = vectors[:, -2:]
        assert bool(lucid.allclose(b @ b.mT, lead @ lead.mT, atol=1e-5))

    def test_the_cache_and_covariance_files_replace_the_run(self, tmp_path: Path) -> None:
        cache, covariance = str(tmp_path / "c" / "eig.pt"), str(tmp_path / "cov.pt")
        astra = AstraConfig(cache_file=cache, covariance_file=covariance, verbose=True)
        first, x = _net(), _data()
        config = _config(astra_config=astra)
        preprocess_astra(first, config, run_model=lambda: first(x))
        for given in (astra, AstraConfig(covariance_file=covariance)):
            again = _net()
            other = _config(astra_config=given)
            preprocess_astra(again, other)  # no run: the files are there
            peft = get_peft_model(again, other)
            assert bool(lucid.allclose(peft(x), _net()(x), atol=1e-5))

    def test_a_hooked_model_supplies_the_covariance(self) -> None:
        net, hooked, x = _net(), _net(), _data()
        config = _config()
        preprocess_astra(net, config, run_model=lambda: hooked(x), hooked_model=hooked)
        assert bool(lucid.allclose(get_peft_model(net, config)(x), _net()(x), atol=1e-5))

    def test_a_saved_adapter_loads_on_the_base_it_was_trained_beside(self, tmp_path: Path) -> None:
        net, x = _net(), _data()
        config = _config()
        preprocess_astra(net, config, run_model=lambda: net(x))
        peft = get_peft_model(net, config)
        peft.save_pretrained(tmp_path)
        residual = _net()
        with lucid.no_grad():
            for i in (0, 2):
                residual[i].weight.copy_(net[i].base_layer.weight)
        loaded = PeftModel.from_pretrained(residual, tmp_path)
        assert bool(lucid.allclose(loaded(x), peft(x), atol=1e-5))

    @pytest.mark.parametrize(
        ("kw", "run", "match"),
        [
            ({"r": 9}, True, "Astra requires `r` <= out_features"),
            ({}, False, "run_model must be specified"),
            ({"target_modules": None}, True, "`target_modules` must be set explicitly"),
        ],
    )
    def test_what_cannot_be_prepared_is_refused(
        self, kw: dict[str, object], run: bool, match: str
    ) -> None:
        net, x = _net(), _data()
        with pytest.raises(ValueError, match=match):
            preprocess_astra(net, _config(**kw), run_model=(lambda: net(x)) if run else None)

    def test_a_config_without_astra_settings_is_refused(self) -> None:
        with pytest.raises(ValueError, match="`lora_config.astra_config` must be set"):
            preprocess_astra(_net(), LoraConfig(target_modules=["0"]))

    def test_without_preparation_the_initialisation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="run `preprocess_astra` first"):
            get_peft_model(_net(), _config())


def _twin(ref: ModuleType, net: nn.Sequential) -> object:
    twin = ref.nn.Sequential(ref.nn.Linear(6, 8), ref.nn.ReLU(), ref.nn.Linear(8, 4))
    with ref.no_grad():
        for index in (0, 2):
            twin[index].weight.copy_(ref.tensor(net[index].weight.tolist()))
            twin[index].bias.copy_(ref.tensor(net[index].bias.tolist()))
    return twin


@pytest.mark.parity
def test_astra_matches_the_reference_up_to_the_sign_of_each_vector(ref: ModuleType) -> None:
    library = adapter_library()
    from peft.tuners.lora import AstraConfig as TheirAstra, preprocess_astra as their_pass

    net, x = _net(), _data()
    twin, other = _twin(ref, net), ref.tensor(x.tolist())
    mine_config = _config(rank_pattern={"2": 3})
    theirs_config = library.LoraConfig(
        r=2,
        lora_alpha=2,
        target_modules=["0", "2"],
        init_lora_weights="astra",
        astra_config=TheirAstra(),
        rank_pattern={"2": 3},
    )
    preprocess_astra(net, mine_config, run_model=lambda: net(x))
    their_pass(twin, theirs_config, run_model=lambda: twin(other))
    mine = get_peft_model(net, mine_config)
    theirs = library.get_peft_model(twin, theirs_config)
    assert gap(ref, mine(x), theirs(other)) < 1e-4
    for index in (0, 2):
        layer, their_layer = net[index], theirs.base_model.model[index]
        product = layer.lora_B["default"].weight @ layer.lora_A["default"].weight
        their_product = their_layer.lora_B["default"].weight @ their_layer.lora_A["default"].weight
        assert gap(ref, product, their_product) < 1e-4
        assert gap(ref, layer.base_layer.weight, their_layer.base_layer.weight) < 1e-4


@pytest.mark.parity
def test_nora_scales_columns_as_the_reference_does_and_the_file_is_read_both_ways(
    ref: ModuleType, tmp_path: Path
) -> None:
    library = adapter_library()
    net, x = _net(), _data()
    twin = _twin(ref, net)
    mine = get_peft_model(net, LoraConfig(r=3, target_modules=["0"], init_lora_weights="nora"))
    theirs = library.get_peft_model(
        twin, library.LoraConfig(r=3, target_modules=["0"], init_lora_weights="nora")
    )
    lengths = linalg.norm(net[0].lora_A["default"].weight, dim=0)
    their_a = theirs.base_model.model[0].lora_A["default"].weight
    assert gap(ref, lengths, ref.linalg.norm(their_a, dim=0)) < 1e-5
    theirs.save_pretrained(tmp_path / "ref")
    mine.save_pretrained(tmp_path / "lucid")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert LoraConfig.from_pretrained(tmp_path / "ref").init_lora_weights == "nora"
        assert library.LoraConfig.from_pretrained(tmp_path / "lucid").init_lora_weights == "nora"
        fresh = PeftModel.from_pretrained(_net(), tmp_path / "ref")
    assert gap(ref, fresh(x), theirs(ref.tensor(x.tolist()))) < 1e-5


@pytest.mark.parametrize(
    "flag", ["verbose", "use_float16_for_covariance", "prune_temporary_fields"]
)
def test_an_astra_flag_that_is_not_a_bool_is_refused(flag: str) -> None:
    with pytest.raises(TypeError, match="must each be a bool"):
        AstraConfig(**{flag: "yes"})


class TestAstraRefusals:
    def test_loading_an_astra_adapter_does_not_warn(self, tmp_path: Path) -> None:
        net, x = _net(), _data()
        config = _config()
        preprocess_astra(net, config, run_model=lambda: net(x))
        get_peft_model(net, config).save_pretrained(tmp_path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = PeftModel.from_pretrained(_net(), tmp_path)
        assert loaded.peft_config["default"].init_lora_weights == "astra"

    @pytest.mark.parametrize("kind", ["cache_file", "covariance_file"])
    def test_a_file_made_for_other_targets_is_named(self, tmp_path: Path, kind: str) -> None:
        astra = AstraConfig(**{kind: str(tmp_path / "f.pt")})
        net, x = _net(), _data()
        preprocess_astra(
            net, _config(target_modules=["0"], astra_config=astra), run_model=lambda: net(x)
        )
        with pytest.raises(ValueError, match="f.pt.*holds nothing for the module"):
            preprocess_astra(_net(), _config(astra_config=astra))

    def test_astra_cannot_start_a_second_adapter_with_vectors_ready(self) -> None:
        net, x = _net(), _data()
        config = _config()
        preprocess_astra(net, config, run_model=lambda: net(x))
        peft = get_peft_model(net, LoraConfig(r=2, target_modules=["0"]))
        before = peft(x)
        with pytest.raises(ValueError, match="cannot start an adapter beside another"):
            peft.add_adapter("second", config)
        assert lucid.equal(peft(x), before)

    def test_astra_cannot_start_a_second_adapter(self) -> None:
        peft = get_peft_model(_net(), LoraConfig(r=2, target_modules=["0"]))
        with pytest.raises(ValueError, match="cannot start an adapter beside another"):
            peft.add_adapter("two", _config(target_modules=["0"]))


@pytest.mark.parametrize("init", ["pissa", "olora", "astra"])
@pytest.mark.parametrize("targets", [["0"], ["0", "2"]])
def test_a_tied_weight_is_not_rewritten(init: str, targets: list[str]) -> None:
    net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
    net[2].weight = net[0].weight
    before = net[0].weight.clone()
    config = LoraConfig(
        r=2,
        target_modules=targets,
        init_lora_weights=init,
        astra_config=AstraConfig() if init == "astra" else None,
    )
    if init == "astra":
        x = lucid.randn(16, 8)
        preprocess_astra(net, config, run_model=lambda: net(x))
    with pytest.raises(ValueError, match="'0'.*'2.weight' shares"):
        get_peft_model(net, config)
    assert lucid.allclose(net[0].weight, before)
    assert type(net[0]) is nn.Linear
