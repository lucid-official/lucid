"""PaCA: the change of a few input columns of the weight.

The expected values of the unit tests are written by hand from the definition
(``W' = W + paca_alpha / r * delta`` in the chosen columns); the ``parity`` tests build the
same adapter in the reference library and compare columns, outputs, gradients and files.
"""

from pathlib import Path
from types import ModuleType

import pytest

import lucid
import lucid.nn as nn
from lucid.peft import PacaConfig, PeftModel, get_peft_model
from lucid.peft.tuners import paca
from lucid.serialization import load_safetensors
from lucid.test.unit.peft._parity import adapter_library, gap
from lucid.test.unit.peft._tuner_recipes import same


def _layer(r: int = 2, **kw: object) -> tuple[paca.Linear, nn.Linear]:
    lucid.manual_seed(0)
    base = nn.Linear(6, 4)
    config = PacaConfig(r=r, random_seed=1, target_modules=["x"], **kw)  # type: ignore[arg-type]
    return paca.Linear(base, "default", config), base


def _net() -> nn.Sequential:
    lucid.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 3))


class TestConfig:
    def test_the_defaults_are_the_references(self) -> None:
        config = PacaConfig()
        assert (config.r, config.paca_alpha, config.random_seed) == (8, 8, None)
        assert config.paca_indices_pattern == {} and config.init_weights

    @pytest.mark.parametrize(
        ("given", "match"),
        [
            ({"r": 0}, "`r` should be a positive integer"),
            ({"paca_indices_pattern": {"a": []}}, "empty list"),
            ({"paca_indices_pattern": {"a": [1, 1]}}, "must be unique"),
            ({"paca_indices_pattern": {"a": [-1]}}, "must not be negative"),
            ({"paca_indices_pattern": {"a": "01"}}, "list of int"),
        ],
    )
    def test_a_bad_value_is_refused(self, given: dict[str, object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            PacaConfig(**given)  # type: ignore[arg-type]


class TestLayer:
    def test_the_columns_are_sorted_and_the_scale_is_alpha_over_r(self) -> None:
        layer, _ = _layer(paca_alpha=4)
        columns = layer.paca_indices["default"].tolist()
        assert columns == sorted(columns) and len(columns) == 2
        assert layer.scaling["default"] == 2.0

    def test_a_given_list_replaces_the_random_columns_and_keeps_the_scale(self) -> None:
        layer, _ = _layer(paca_indices_pattern={"": [5, 0, 3]})
        assert layer.paca_indices["default"].tolist() == [0, 3, 5]
        assert tuple(layer.paca_delta["default"].shape) == (4, 3)
        assert layer.scaling["default"] == 4.0  # paca_alpha / r, whatever the count

    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"r": 7}, "cannot be larger than in_features"),
            ({"paca_indices_pattern": {"": [6]}}, "must be smaller than in_features"),
        ],
    )
    def test_what_does_not_fit_the_weight_is_refused(
        self, kw: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            _layer(**kw)  # type: ignore[arg-type]

    def test_the_delta_weight_is_zero_outside_the_columns(self, device: str) -> None:
        layer, _ = _layer(init_weights=False, paca_indices_pattern={"": [1, 4]})
        layer.to(device)
        delta = layer.get_delta_weight("default")
        assert same(
            delta.index_select(1, lucid.tensor([0, 2, 3, 5], device=device)) * 0,
            delta.index_select(1, lucid.tensor([0, 2, 3, 5], device=device)),
        )
        expected = layer.paca_delta["default"] * layer.scaling["default"]
        outside = delta.index_select(1, lucid.tensor([0, 2, 3, 5], device=device))
        assert bool((outside == 0).all().item())
        expected = layer.paca_delta["default"] * layer.scaling["default"]
        assert same(delta.index_select(1, layer.paca_indices["default"]), expected)

    def test_the_forward_pass_is_the_updated_weight(self, device: str) -> None:
        layer, base = _layer(init_weights=False)
        layer.to(device)
        x = lucid.randn(3, 6, device=device)
        weight = base.weight + layer.get_delta_weight("default")
        assert bool(lucid.allclose(layer(x), x @ weight.mT + base.bias, atol=1e-6))

    def test_merging_and_unmerging(self, device: str) -> None:
        layer, base = _layer(init_weights=False)
        layer.to(device)
        x = lucid.randn(3, 6, device=device)
        before = base.weight.clone()
        adapted = layer(x)
        layer.merge()
        assert bool(lucid.allclose(layer(x), adapted, atol=1e-6))
        layer.unmerge()
        assert bool(lucid.allclose(base.weight, before, atol=1e-6))


class TestModel:
    def test_each_layer_draws_its_own_columns_and_again_the_same(self) -> None:
        def columns() -> list[list[object]]:
            net = nn.Sequential(nn.Linear(64, 4), nn.Linear(64, 4))
            config = PacaConfig(r=8, random_seed=3, target_modules=["0", "1"])
            get_peft_model(net, config)
            return [net[i].paca_indices["default"].tolist() for i in (0, 1)]

        first = columns()
        assert first[0] != first[1] and columns() == first

    def test_a_pattern_gives_one_module_its_columns(self) -> None:
        net = _net()
        config = PacaConfig(r=2, target_modules=["0", "2"], paca_indices_pattern={"2": [0, 7]})
        get_peft_model(net, config)
        assert net[2].paca_indices["default"].tolist() == [0, 7]
        assert len(net[0].paca_indices["default"].tolist()) == 2
        assert config.paca_indices_pattern == {"2": [0, 7]}

    def test_a_file_round_trips(self, tmp_path: Path) -> None:
        config = PacaConfig(r=2, random_seed=5, target_modules=["0", "2"], init_weights=False)
        peft = get_peft_model(_net(), config)
        peft.save_pretrained(tmp_path)
        saved = load_safetensors(tmp_path / "adapter_model.safetensors")
        assert sorted(saved) == [
            f"base_model.model.{i}.paca_{name}" for i in (0, 2) for name in ("delta", "indices")
        ]
        x = lucid.randn(2, 6)
        loaded = PeftModel.from_pretrained(_net(), tmp_path)
        assert bool(lucid.allclose(loaded(x), peft(x), atol=1e-6))


def _twin(ref: ModuleType, net: nn.Sequential) -> object:
    twin = ref.nn.Sequential(ref.nn.Linear(6, 8), ref.nn.ReLU(), ref.nn.Linear(8, 3))
    with ref.no_grad():
        for index in (0, 2):
            twin[index].weight.copy_(ref.tensor(net[index].weight.tolist()))
            twin[index].bias.copy_(ref.tensor(net[index].bias.tolist()))
    return twin


@pytest.mark.parity
@pytest.mark.parametrize("seed", [0, 5, 2**40 + 7])
def test_the_columns_are_the_references(ref: ModuleType, seed: int) -> None:
    library = adapter_library()
    net = _net()
    twin = _twin(ref, net)
    get_peft_model(net, PacaConfig(r=3, random_seed=seed, target_modules=["0", "2"]))
    library.get_peft_model(
        twin, library.PacaConfig(r=3, random_seed=seed, target_modules=["0", "2"])
    )
    for index in (0, 2):
        assert net[index].paca_indices["default"].tolist() == (
            twin[index].paca_indices["default"].tolist()
        )


@pytest.mark.parity
def test_values_gradients_merge_and_files_match_the_reference(
    ref: ModuleType, tmp_path: Path
) -> None:
    library = adapter_library()
    net = _net()
    twin = _twin(ref, net)
    kw = {"r": 2, "paca_alpha": 6, "random_seed": 4, "target_modules": ["0", "2"]}
    mine = get_peft_model(net, PacaConfig(**kw, init_weights=False))  # type: ignore[arg-type]
    mine.save_pretrained(tmp_path / "lucid")
    theirs = library.PeftModel.from_pretrained(twin, tmp_path / "lucid", is_trainable=True)
    x = lucid.randn(5, 6)
    other = ref.tensor(x.tolist())
    assert gap(ref, mine(x), theirs(other)) < 1e-5
    mine(x).sum().backward()
    theirs(other).sum().backward()
    for index in (0, 2):
        grad = mine.base_model.model[index].paca_delta["default"].grad
        assert gap(ref, grad, theirs.base_model.model[index].paca_delta["default"].grad) < 1e-5
    theirs.merge_adapter()
    mine.merge_adapter()
    for index in (0, 2):
        assert gap(ref, net[index].base_layer.weight, twin[index].base_layer.weight) < 1e-5
    mine.unmerge_adapter()
    theirs.unmerge_adapter()
    # A file the reference writes loads here.
    theirs.save_pretrained(tmp_path / "ref")
    fresh = PeftModel.from_pretrained(_net(), tmp_path / "ref")
    assert gap(ref, fresh(x), theirs(other)) < 1e-5
