"""``layers_to_transform`` / ``layers_pattern`` take a list of names, not a regex, as in the reference."""

import pytest

from lucid.peft import BOFTConfig, LoraConfig, PeftConfig
from lucid.test.unit.peft._parity import adapter_library

_REFUSED = [
    ({"layers_to_transform": [0]}, "`layers_to_transform` cannot be used"),
    ({"layers_to_transform": 0}, "`layers_to_transform` cannot be used"),
    ({"layers_pattern": "h", "layers_to_transform": [0]}, "cannot be used when"),
]


@pytest.mark.parametrize("kind", [LoraConfig, BOFTConfig])
@pytest.mark.parametrize("targets", [r".*\.proj", "all-linear"])
@pytest.mark.parametrize(("layers", "match"), _REFUSED)
def test_a_regex_target_takes_no_layer_filter(
    kind: type[PeftConfig], targets: str, layers: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        kind(target_modules=targets, **layers)  # type: ignore[call-arg]


@pytest.mark.parity
@pytest.mark.parametrize("name", ["LoraConfig", "BOFTConfig"])
@pytest.mark.parametrize("targets", [r".*\.proj", "all-linear"])
@pytest.mark.parametrize(("layers", "match"), _REFUSED)
def test_the_reference_refuses_it_too(
    name: str, targets: str, layers: dict[str, object], match: str
) -> None:
    library = adapter_library()
    if name == "BOFTConfig" and "layers_pattern" in layers:
        layers = {"layers_to_transform": layers["layers_to_transform"]}
    with pytest.raises(ValueError, match="cannot be used when"):
        getattr(library, name)(target_modules=targets, **layers)
