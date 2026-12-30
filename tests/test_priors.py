import json
import math

import numpy as np
import pymc as pm
import pytest

from sazerac import priors
from sazerac.priors import (
    Beta,
    Dirichlet,
    HalfCauchy,
    HalfNormal,
    Normal,
    TanAngle,
    TruncatedNormal,
    Uniform,
    from_spec,
    ordered_normal,
)

# Numba cannot compile some draws and runs them in Python; PyTensor says so.
pytestmark = pytest.mark.filterwarnings("ignore:Numba will use object mode")


def test_normal_creates_named_variable():
    with pm.Model() as m:
        Normal(0.0, 1.0).to_pymc("a")
    assert "a" in m.named_vars


def test_dims_are_applied():
    with pm.Model(coords={"sn": range(3)}) as m:
        HalfNormal(1.0).to_pymc("s", dims="sn")
    assert m.named_vars_to_dims["s"] == ("sn",)


def test_tan_angle_is_deterministic_of_angle():
    with pm.Model() as m:
        TanAngle(-1.4, 1.4).to_pymc("slope")
    assert "slope_angle" in m.named_vars
    assert "slope" in [v.name for v in m.deterministics]


def test_tan_angle_returns_the_deterministic():
    with pm.Model() as m:
        v = TanAngle(-1.4, 1.4).to_pymc("slope")
    assert v is m["slope"]


@pytest.mark.parametrize(
    "make",
    [
        lambda: Uniform(1.0, 0.0),
        lambda: Uniform(1.0, 1.0),
        lambda: HalfNormal(-1.0),
        lambda: HalfNormal(0.0),
        lambda: HalfCauchy(0.0),
        lambda: Normal(0.0, 0.0),
        lambda: Normal(math.nan, 1.0),
        lambda: Normal(0.0, math.inf),
        lambda: Uniform(-math.inf, 1.0),
        lambda: TanAngle(-2.0, 1.0),
        lambda: TanAngle(-1.0, 1.6),
        lambda: TanAngle(-math.pi / 2, 1.0),
        lambda: TanAngle(0.5, 0.1),
    ],
)
def test_invalid_parameters_raise(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize(
    "p",
    [
        Normal(0.0, 1.0),
        HalfNormal(2.0),
        HalfCauchy(0.1),
        Uniform(-1.0, 1.0),
        TanAngle(-1.4, 1.4),
    ],
)
def test_prior_spec_roundtrip(p):
    spec = p.to_spec()
    assert spec["dist"] == type(p).__name__
    assert from_spec(json.loads(json.dumps(spec))) == p


def test_integers_become_floats():
    p = Normal(0, 1)
    assert p == Normal(0.0, 1.0)
    assert all(type(v) is float for k, v in p.to_spec().items() if k != "dist")


def test_prior_spec_unknown_dist_raises():
    with pytest.raises(ValueError, match="Gamma"):
        from_spec({"dist": "Gamma", "alpha": 1.0})


def test_prior_spec_missing_dist_raises():
    with pytest.raises(ValueError, match="dist"):
        from_spec({"mu": 0.0})


def test_prior_spec_unknown_field_raises():
    with pytest.raises(ValueError, match="tau"):
        from_spec({"dist": "Normal", "mu": 0.0, "sigma": 1.0, "tau": 2.0})


def test_prior_spec_missing_field_raises():
    with pytest.raises(ValueError, match="sigma"):
        from_spec({"dist": "Normal", "mu": 0.0})


def test_priors_module_is_documented():
    text = open("docs/reference.md").read()
    assert priors.__name__ in text


def test_truncated_normal_round_trip_and_bounds():
    p = TruncatedNormal(0.5, 1.0, 0.2, 2.0)
    assert from_spec(json.loads(json.dumps(p.to_spec()))) == p
    with pm.Model():
        draws = pm.draw(p.to_pymc("t"), draws=2_000, random_seed=1)
    assert 0.2 <= draws.min() < 0.25 and 1.9 < draws.max() <= 2.0
    for bad in ((0.0, 1.0, 1.0, 1.0), (0.0, 1.0, 2.0, 1.0)):
        with pytest.raises(ValueError, match="lower < upper"):
            TruncatedNormal(*bad)
    with pytest.raises(ValueError, match="sigma"):
        TruncatedNormal(0.0, 0.0, -1.0, 1.0)


def test_beta_draws_and_round_trip():
    p = Beta(1.0, 99.0)
    assert from_spec(json.loads(json.dumps(p.to_spec()))) == p
    with pm.Model():
        draws = pm.draw(p.to_pymc("f"), draws=20_000, random_seed=1)
    assert np.all((draws > 0) & (draws < 1))
    np.testing.assert_allclose(draws.mean(), 0.01, rtol=0.05)
    for name, bad in (("alpha", (0.0, 1.0)), ("beta", (1.0, -1.0))):
        with pytest.raises(ValueError, match=f"Beta.{name} must be > 0"):
            Beta(*bad)


def test_dirichlet_is_symmetric():
    p = Dirichlet()
    assert p.concentration == 1.0
    assert from_spec(json.loads(json.dumps(p.to_spec()))) == p
    with pm.Model(coords={"population": ["a", "b", "c"]}) as m:
        f = p.to_pymc("fraction", dims="population")
        draws = pm.draw(f, draws=20_000, random_seed=1)
    assert m.named_vars_to_dims["fraction"] == ("population",)
    np.testing.assert_allclose(draws.sum(axis=1), 1.0)
    np.testing.assert_allclose(draws.mean(axis=0), 1 / 3, atol=0.01)
    # Var = (1/3)(2/3)/(3 a + 1), which depends on the concentration a = 1.
    np.testing.assert_allclose(draws.var(axis=0), 1 / 18, rtol=0.05)
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="concentration"):
            Dirichlet(bad)


def test_dirichlet_needs_one_dimension():
    with pm.Model(), pytest.raises(ValueError, match="dimension"):
        Dirichlet().to_pymc("fraction")


def test_ordered_normal_draws_and_density_agree():
    declared = [Normal(0.0, 1.0), Normal(0.0, 1.0), Normal(0.5, 2.0)]
    mu, sigma = np.array([0.0, 0.0, 0.5]), np.array([1.0, 1.0, 2.0])
    with pm.Model(coords={"population": ["a", "b", "c"]}) as model:
        ordered_normal("x", declared, dims="population")
        prior = pm.sample_prior_predictive(draws=40_000, random_seed=1)
        nuts = pm.sample(
            draws=5_000,
            tune=1_000,
            chains=4,
            nuts_sampler="nutpie",
            random_seed=2,
            progressbar=False,
        )
    prior_draws = prior.prior["x"].values.reshape(-1, 3)
    density_draws = nuts.posterior["x"].values.reshape(-1, 3)

    raw = np.random.default_rng(3).normal(mu, sigma, (400_000, 3))
    reference = raw[(np.diff(raw, axis=1) > 0).all(axis=1)]
    assert (np.diff(prior_draws, axis=1) > 0).all()
    np.testing.assert_allclose(prior_draws.mean(0), reference.mean(0), atol=0.03)
    np.testing.assert_allclose(prior_draws.std(0), reference.std(0), atol=0.03)
    np.testing.assert_allclose(density_draws.mean(0), reference.mean(0), atol=0.06)
    np.testing.assert_allclose(density_draws.std(0), reference.std(0), atol=0.06)
    assert np.isfinite(model.compile_logp()(model.initial_point()))


def test_ordered_normal_starts_increasing_and_finite():
    # Decreasing and equal prior means, with a narrow prior setting the step.
    declared = [Normal(1.0, 0.2), Normal(1.0, 1.0), Normal(-1.0, 1.0)]
    with pm.Model(coords={"population": ["a", "b", "c"]}) as model:
        x = ordered_normal("x", declared, dims="population")
        start = model.initial_point()
    transform = model.rvs_to_transforms[x]
    value = transform.backward(start[model.rvs_to_values[x].name]).eval()
    np.testing.assert_allclose(value, [-1.1, 1.0, 1.1])
    assert np.isfinite(model.compile_logp()(start))


def test_ordered_normal_draws_reject_contradictory_priors():
    with pm.Model(coords={"population": ["a", "b"]}):
        x = ordered_normal("x", [Normal(50.0, 0.1), Normal(-50.0, 0.1)], "population")
        with pytest.raises(ValueError, match="contradict"):
            pm.draw(x, random_seed=1)
