"""LCD-1214: values the reference framework scores where Lucid answered ``-inf`` or ``nan``.

* A count law with ``validate_args=False`` evaluates its formula below the support: ``lgamma`` of
  the whole line, not held at the pole.
* ``Kumaraswamy.cdf`` at ``value = 1`` has the density's slope, not ``0 * inf``.
"""

import math
from collections.abc import Callable
from types import ModuleType

import pytest

import lucid
import lucid.distributions as D

_N = 70

# (law of (module, leaf), values)
_LAWS: dict[str, Callable[..., tuple[object, list[object]]]] = {
    "poisson": lambda dist, leaf: (dist.Poisson(rate := leaf(3.0), validate_args=False), [rate]),
    "binomial": lambda dist, leaf: (
        dist.Binomial(n := leaf(5.0), probs=(p := leaf(0.3)), validate_args=False),
        [n, p],
    ),
    "binomial-large": lambda dist, leaf: (
        dist.Binomial(n := leaf(50.0), probs=(p := leaf(0.3)), validate_args=False),
        [n, p],
    ),
    "negative-binomial": lambda dist, leaf: (
        dist.NegativeBinomial(n := leaf(5.0), probs=(p := leaf(0.3)), validate_args=False),
        [n, p],
    ),
    "geometric": lambda dist, leaf: (
        dist.Geometric(probs=(p := leaf(0.3)), validate_args=False),
        [p],
    ),
}
_COUNTS = [-1.5, -0.5, -3.0, 6.5, -12.5]


def _check(got: list[float], want: list[float], what: str) -> None:
    for g, w in zip(got, want, strict=True):
        same = (math.isnan(g) and math.isnan(w)) or g == w
        assert same or math.isclose(g, w, rel_tol=2e-5, abs_tol=2e-5), f"{what}: {g} != {w}"


def _score(
    fw: ModuleType, dist: ModuleType, law: str, values: list[object], device: str
) -> list[list[float]]:
    def leaf(v: object) -> object:
        return fw.tensor(v, dtype=fw.float32, device=device, requires_grad=True)

    value = leaf(values)
    d, params = _LAWS[law](dist, leaf)
    out = d.log_prob(value)  # type: ignore[attr-defined]
    grads = fw.autograd.grad(out.sum(), [value, *params])
    return [out.reshape(-1).tolist(), *(g.reshape(-1).tolist() for g in grads)]


@pytest.mark.parity
@pytest.mark.parametrize("law", list(_LAWS))
def test_counts_outside_the_support(ref: ModuleType, device: str, law: str) -> None:
    values = _COUNTS * (_N // len(_COUNTS))
    got = _score(lucid, D, law, values, device)
    want = _score(ref, ref.distributions, law, values, "cpu")
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        _check(g, w, f"{law} output {i}")


@pytest.mark.parity
def test_multinomial_counts_below_zero(ref: ModuleType, device: str) -> None:
    values = [[-1.5, 2.0], [6.5, -1.5], [-3.0, 8.0], [-1.5, -2.5]] * 16

    def run(fw: ModuleType, dist: ModuleType, where: str) -> list[list[float]]:
        probs = fw.tensor([0.3, 0.7], device=where, requires_grad=True)
        value = fw.tensor(values, device=where, requires_grad=True)
        out = dist.Multinomial(5, probs=probs, validate_args=False).log_prob(value)
        grads = fw.autograd.grad(out.sum(), [probs, value])
        return [out.tolist(), *(g.reshape(-1).tolist() for g in grads)]

    got, want = run(lucid, D, device), run(ref, ref.distributions, "cpu")
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        _check(g, w, f"multinomial output {i}")


@pytest.mark.parametrize("law", [D.Poisson(3.0), D.Binomial(5, probs=0.3)])
def test_validation_still_refuses_a_value_below_the_support(law: D.Distribution) -> None:
    with pytest.raises(ValueError):
        law.log_prob(lucid.tensor(-1.0))


@pytest.mark.parity
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("a", "b"), [(2.0, 3.0), (2.0, 1.0), (2.0, 0.5), (0.5, 3.0), (1.0, 1.0), (3.0, 2.0)]
)
def test_kumaraswamy_cdf_at_the_ends(
    ref: ModuleType, device: str, dtype: str, a: float, b: float
) -> None:
    if device == "metal" and dtype == "float64":
        pytest.skip("no float64 on the GPU")

    def run(fw: ModuleType, dist: ModuleType, where: str) -> list[list[float]]:
        def leaf(v: float) -> object:
            return fw.tensor([v] * _N, dtype=getattr(fw, dtype), device=where, requires_grad=True)

        results = []
        for v in (1.0, 0.0, 0.5, 0.999999):
            x, c1, c0 = leaf(v), leaf(a), leaf(b)
            out = dist.Kumaraswamy(c1, c0, validate_args=False).cdf(x)
            grads = fw.autograd.grad(out.sum(), [x, c1, c0])
            results.append([out.tolist()[0], *(g.tolist()[0] for g in grads)])
        return results

    got, want = run(lucid, D, device), run(ref, ref.distributions, "cpu")
    for g, w in zip(got, want, strict=True):
        _check(g, w, f"Kumaraswamy({a}, {b}) {dtype}")


def test_kumaraswamy_cdf_above_the_support_has_no_slope(device: str) -> None:
    x = lucid.tensor([1.5] * _N, device=device, requires_grad=True)
    law = D.Kumaraswamy(2.0, 0.5, validate_args=False)
    law.cdf(x).sum().backward()
    assert x.grad is not None
    assert x.grad.tolist() == [0.0] * _N
