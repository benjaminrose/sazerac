"""Tests for models with several SN Ia populations."""

import warnings
from collections.abc import Mapping

import numpy as np
import pymc as pm
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from scipy import special, stats
from synthetic import TWO_TRUTH, make_two_populations
from test_sazerac import obs_logp, to_point

from sazerac import (
    FlatLambdaCDM,
    LambdaCDM,
    Sazerac,
    SNData,
    SNPopulation,
    SNTheory,
    priors,
)
from sazerac.builder import component_names, parameter_groups, parameter_priors
from sazerac.diagnostics import PerformanceWarning, check_convergence
from sazerac.populations import Normal
from sazerac.standardizations import BrokenLinear, Linear, Quadratic, Standardization

# A CustomDist's Python ``random`` cannot be compiled by numba; PyTensor says so.
pytestmark = pytest.mark.filterwarnings("ignore:Numba will use object mode")

OFFSET = 0.07


def two_theory(
    offset: bool = False,
    fast_slope: Standardization | None = None,
    **options: object,
) -> SNTheory:
    """Fast and slow populations with their own x1 distribution."""
    options = options or {"order_by": "x1"}
    return SNTheory(
        distributions={"c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        populations=[
            SNPopulation(
                "fast",
                distributions={"x1": Normal()},
                slopes={} if fast_slope is None else {"x1": fast_slope},
                magnitude_offset=priors.Normal(0.0, 0.1) if offset else None,
            ),
            SNPopulation("slow", distributions={"x1": Normal()}),
        ],
        **options,
    )


def two_values(**overrides: object) -> dict[str, object]:
    """Untransformed free-variable values of the ordered model at TWO_TRUTH."""
    t = TWO_TRUTH
    values: dict[str, object] = {
        k: t[k]
        for k in ("M_B", "sigma_int", "Om0", "c_mu", "c_sigma")
        + ("x1_sigma_fast", "x1_sigma_slow", "x1_mu_fast", "x1_mu_slow")
    }
    values["x1_mu_ordered"] = [t["x1_mu_fast"], t["x1_mu_slow"]]
    values["fraction"] = [t["fraction_fast"], 1 - t["fraction_fast"]]
    values["x1_slope_angle"] = np.arctan(t["x1_slope"])
    values["c_slope_angle"] = np.arctan(t["c_slope"])
    return values | overrides


def one_values(population: str, **overrides: float) -> dict[str, float]:
    """The same values for a one-population model of ``population``."""
    values = {
        k: v for k, v in two_values().items() if not k.endswith(("_fast", "_slow"))
    }
    del values["x1_mu_ordered"], values["fraction"]
    values["x1_mu"] = TWO_TRUTH[f"x1_mu_{population}"]
    values["x1_sigma"] = TWO_TRUTH[f"x1_sigma_{population}"]
    return values | overrides


def one_theory(x1_slope: Standardization) -> SNTheory:
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": x1_slope, "c": Linear()},
    )


def scipy_terms(data: SNData, truth: Mapping[str, float], offset: float = 0.0):
    """Per-SN weighted log-densities (n_sn, 2) of the two linear populations."""
    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=truth["Om0"]).distmod(data.z).value
    slopes = np.array([truth["x1_slope"], truth["c_slope"]])
    a = np.vstack([slopes, np.eye(2)])
    weights = {"fast": truth["fraction_fast"], "slow": 1 - truth["fraction_fast"]}
    out = np.empty((data.n_sn, 2))
    for k, (pop, shift) in enumerate({"fast": offset, "slow": 0.0}.items()):
        mean = np.array([truth[f"x1_mu_{pop}"], truth["c_mu"]])
        var = np.array([truth[f"x1_sigma_{pop}"], truth["c_sigma"]]) ** 2
        scatter = a @ np.diag(var) @ a.T
        scatter[0, 0] += truth["sigma_int"] ** 2
        for i in range(data.n_sn):
            m = np.array([mu[i] + truth["M_B"] + shift + slopes @ mean, *mean])
            density = stats.multivariate_normal(m, data.covariance[i] + scatter)
            out[i, k] = np.log(weights[pop]) + density.logpdf(data.values[i])
    return out


def with_values(data: SNData, values: np.ndarray) -> SNData:
    """Return the data with its observed (m_B, x1, c) replaced."""
    table = data.table.copy()
    for k, name in enumerate(data.observables):
        table[name] = values[:, k]
    return SNData(table, list(data.observables), data.covariance)


@pytest.mark.parametrize("offset", [False, True])
def test_mixture_matches_scipy(offset):
    data = make_two_populations(20, seed=1)
    model = Sazerac(data, two_theory(offset), FlatLambdaCDM()).model
    shift = {"M_B_offset_fast": OFFSET} if offset else {}
    got = obs_logp(model, two_values(**shift))
    expected = scipy_terms(data, TWO_TRUTH, OFFSET if offset else 0.0)
    assert got.shape == (20,)
    np.testing.assert_allclose(got, special.logsumexp(expected, axis=1), rtol=1e-10)


def test_identical_populations_equal_one_population():
    data = make_two_populations(20, seed=2)
    two = Sazerac(data, two_theory(identified_by_priors=True), FlatLambdaCDM()).model
    same = {"x1_mu_slow": -1.2, "x1_sigma_slow": 0.6}
    one = Sazerac(data, one_theory(Linear()), FlatLambdaCDM()).model
    two_logp = obs_logp(two, two_values(**same))
    one_logp = obs_logp(one, one_values("fast"))
    np.testing.assert_allclose(two_logp, one_logp, rtol=1e-10)


@pytest.mark.parametrize(
    ("slope", "params"),
    [
        (
            BrokenLinear(),
            {
                "slope_low_angle": np.arctan(-0.3),
                "slope_high_angle": np.arctan(-0.1),
                "break_point": -1.0,
            },
        ),
        (Quadratic(), {"slope_angle": np.arctan(-0.2), "curvature": 0.05}),
    ],
    ids=["broken", "quadratic"],
)
def test_own_nonlinear_slope_matches_one_population_models(slope, params):
    data = make_two_populations(20, seed=3)
    model = Sazerac(data, two_theory(fast_slope=slope), FlatLambdaCDM()).model
    own = {
        f"x1_{p.removesuffix('_angle')}_fast" + ("_angle" * p.endswith("_angle")): v
        for p, v in params.items()
    }
    got = obs_logp(model, two_values(**own))

    terms = []
    for pop, std, extra in (
        ("fast", slope, {f"x1_{p}": v for p, v in params.items()}),
        ("slow", Linear(), {}),
    ):
        one = Sazerac(data, one_theory(std), FlatLambdaCDM()).model
        terms.append(obs_logp(one, one_values(pop, **extra)))
    log_weights = np.log([TWO_TRUTH["fraction_fast"], 1 - TWO_TRUTH["fraction_fast"]])
    expected = special.logsumexp(np.stack(terms, axis=1) + log_weights, axis=1)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_sn_far_from_populations_has_finite_value_and_gradient():
    data = make_two_populations(5, seed=4)
    observed = data.values.copy()
    sd = np.hypot(TWO_TRUTH["x1_sigma_fast"], 0.2)
    narrow = {"x1_sigma_slow": 40.0}
    observed[0, 1] = TWO_TRUTH["x1_mu_fast"] + 50 * sd  # near the wide slow one
    observed[1, 0] += 100.0  # far from both, where every density underflows
    model = Sazerac(with_values(data, observed), two_theory(), FlatLambdaCDM()).model
    values = two_values(**narrow)
    got = obs_logp(model, values)
    assert np.all(np.isfinite(got)) and got[1] < -1_000
    assert np.all(np.isfinite(model.compile_dlogp()(to_point(model, values))))


def test_impossible_universe_has_zero_likelihood():
    base = make_two_populations(5, seed=0)
    table = base.table.copy()
    table["z"][0] = 2.5
    data = SNData(table, ["m_B", "x1", "c"], base.covariance)
    model = Sazerac(data, two_theory(), LambdaCDM()).model
    gradient = model.compile_dlogp()

    impossible = two_values(Om0=0.1, Ok0=-1.1)
    assert np.all(np.isneginf(obs_logp(model, impossible)))
    assert np.all(np.isfinite(gradient(to_point(model, impossible))))
    possible = two_values(Ok0=0.0)
    assert np.all(np.isfinite(obs_logp(model, possible)))
    assert np.all(np.isfinite(gradient(to_point(model, possible))))


def test_model_has_no_discrete_or_per_sn_parameters():
    model = Sazerac(make_two_populations(30, 1), two_theory(), FlatLambdaCDM()).model
    assert model.discrete_value_vars == []
    dims = {rv.name: model.named_vars_to_dims.get(rv.name) for rv in model.free_RVs}
    assert {k: v for k, v in dims.items() if v} == {
        "fraction": ("population",),
        "x1_mu_ordered": ("population",),
    }
    assert model.coords["population"] == ("fast", "slow")
    assert model.named_vars_to_dims["obs"] == ("sn",)


def test_parameters_and_groups_of_two_populations():
    theory = two_theory(offset=True, fast_slope=Quadratic())
    mean = priors.Normal(0.0, 1.0)
    listed = parameter_priors(theory, FlatLambdaCDM())
    assert listed["x1_mu_fast"] == listed["x1_mu_slow"] == mean
    assert listed["fraction"] == priors.Dirichlet()
    assert "x1_mu_ordered" not in listed
    groups = parameter_groups(theory, FlatLambdaCDM())
    assert list(groups.items()) == [
        ("M_B", "Intrinsic SN"),
        ("sigma_int", "Intrinsic SN"),
        ("Om0", "Cosmology: FlatLambdaCDM"),
        ("fraction", "Populations"),
        ("x1_mu_ordered", "Populations"),
        ("M_B_offset_fast", "Population: fast"),
        ("c_mu", "c population: Normal"),
        ("c_sigma", "c population: Normal"),
        ("c_slope", "c standardization: Linear"),
        ("x1_mu_fast", "Population: fast"),
        ("x1_sigma_fast", "Population: fast"),
        ("x1_slope_fast", "Population: fast"),
        ("x1_curvature_fast", "Population: fast"),
        ("x1_mu_slow", "Population: slow"),
        ("x1_sigma_slow", "Population: slow"),
        ("x1_slope", "x1 standardization: Linear"),
    ]
    model = Sazerac(make_two_populations(5, 1), theory, FlatLambdaCDM()).model
    assert set(groups) <= set(model.named_vars)


def test_shared_component_used_by_no_population_has_no_parameters():
    theory = two_theory().replace(distributions={"x1": Normal()})
    names = parameter_priors(theory, FlatLambdaCDM())
    assert "x1_mu" not in names and "x1_mu_fast" in names


def test_one_declared_population_keeps_its_suffix():
    data = make_two_populations(20, seed=5)
    theory = two_theory().replace(
        populations=[SNPopulation("fast", distributions={"x1": Normal()})]
    )
    assert component_names(theory) == ("fast",)
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    names = set(model.named_vars)
    assert {"x1_mu_fast", "x1_sigma_fast"} <= names
    assert not {"fraction", "x1_mu_ordered", "x1_mu"} & names
    one = Sazerac(data, one_theory(Linear()), FlatLambdaCDM()).model
    np.testing.assert_allclose(
        obs_logp(model, two_values()), obs_logp(one, one_values("fast")), rtol=1e-12
    )


def test_missing_identification_fails_the_build():
    theory = two_theory(order_by=None)
    with pytest.raises(ValueError, match="order_by.*identified_by_priors"):
        Sazerac(make_two_populations(5, 1), theory, FlatLambdaCDM())


def test_population_name_clash_raises():
    def names(first: str, slope: Standardization, second: str = "rest") -> None:
        theory = SNTheory(
            slopes={"x1": slope},
            populations=[
                SNPopulation(
                    first, distributions={"x1": Normal()}, slopes={"x1": Linear()}
                ),
                SNPopulation(second, distributions={"x1": Normal()}),
            ],
            order_by="x1",
        )
        parameter_priors(theory, FlatLambdaCDM())

    # x1_slope_low is both the own slope of "low" and the shared low-side slope.
    with pytest.raises(ValueError, match=r"'x1_slope_low'.*'low'.*BrokenLinear"):
        names("low", BrokenLinear())
    # x1_slope_angle is both the slope of "angle" and the angle of the shared slope.
    with pytest.raises(ValueError, match=r"'x1_slope_angle'.*'angle'"):
        names("angle", Linear())
    # x1_mu_ordered is both the mean of "ordered" and the ordered vector.
    with pytest.raises(ValueError, match=r"'x1_mu_ordered'.*order.*'ordered'"):
        names("ordered", Linear())


def test_performance_warning_names_each_slow_population():
    def x1_pop(name: str, **slopes: Standardization) -> SNPopulation:
        return SNPopulation(name, distributions={"x1": Normal()}, slopes=slopes)

    theory = SNTheory(
        distributions={"c": Normal()},
        slopes={"x1": BrokenLinear(), "c": BrokenLinear()},
        populations=[
            x1_pop("fast"),
            x1_pop("medium", c=Linear()),
            x1_pop("slow"),
        ],
        order_by="x1",
    )
    with pytest.warns(PerformanceWarning) as caught:
        Sazerac(make_two_populations(4, 1), theory, FlatLambdaCDM())
    (message,) = [str(w.message) for w in caught]
    assert "'fast'" in message and "'slow'" in message and "'medium'" not in message
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerformanceWarning)
        # A break in each of two populations is not a slow combination.
        theory = two_theory(fast_slope=BrokenLinear())
        Sazerac(make_two_populations(4, 1), theory, FlatLambdaCDM())


def test_summary_shows_the_ordering():
    s = Sazerac(make_two_populations(5, 1), two_theory(), FlatLambdaCDM())
    text = s.summary()
    assert "ordered: x1_mu_fast < x1_mu_slow (sampled as x1_mu_ordered)" in text
    assert "Dirichlet(concentration=1.0)" in text
    by_priors = s.replace(theory=two_theory(identified_by_priors=True))
    assert "ordered" not in by_priors.summary()


@pytest.mark.parametrize("slope", [Linear(), Quadratic()], ids=["linear", "quadratic"])
def test_mixture_draws_match_likelihood(slope):
    data = make_two_populations(1, seed=6)
    model = Sazerac(data, two_theory(True, slope), FlatLambdaCDM()).model
    t = TWO_TRUTH
    curvature = 0.1 if isinstance(slope, Quadratic) else 0.0
    values = two_values(M_B_offset_fast=0.5)
    fixed = {k: v for k, v in values.items() if k in model.named_vars}
    fixed |= {"x1_slope_angle": np.arctan(-0.1), "x1_slope_fast_angle": np.arctan(-0.4)}
    if curvature:
        fixed["x1_curvature_fast"] = curvature
    fixed = {k: v for k, v in fixed.items() if model[k] in model.free_RVs}
    n = 200_000
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=n, random_seed=7)[:, 0]

    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=t["Om0"]).distmod(data.z).value[0]
    base = mu + t["M_B"] + t["c_slope"] * t["c_mu"]
    common = (
        t["sigma_int"] ** 2
        + (t["c_slope"] * t["c_sigma"]) ** 2
        + data.covariance[0, 0, 0]
    )
    m, s = t["x1_mu_fast"], t["x1_sigma_fast"]
    means = np.array(
        [
            base + 0.5 - 0.4 * m + curvature * (m**2 + s**2),
            base - 0.1 * t["x1_mu_slow"],
        ]
    )
    # Var(a u + b u^2) = (a + 2 b m)^2 s^2 + 2 b^2 s^4 for u ~ N(m, s^2).
    variances = common + np.array(
        [
            (-0.4 + 2 * curvature * m) ** 2 * s**2 + 2 * curvature**2 * s**4,
            (0.1 * t["x1_sigma_slow"]) ** 2,
        ]
    )
    weights = np.array([t["fraction_fast"], 1 - t["fraction_fast"]])
    mean = weights @ means
    var = weights @ (variances + means**2) - mean**2
    assert abs(draws.mean() - mean) < 5 * np.sqrt(var / n)
    squared = (draws - draws.mean()) ** 2
    assert abs(draws.var() - var) < 5 * squared.std() / np.sqrt(n)


def test_predictive_shapes():
    model = Sazerac(make_two_populations(20, 1), two_theory(), FlatLambdaCDM()).model
    with model:
        prior = pm.sample_prior_predictive(draws=50, random_seed=1)
        posterior = pm.sample_posterior_predictive(
            prior.prior, random_seed=2, progressbar=False
        )
    assert np.all(prior.prior["x1_mu_fast"] < prior.prior["x1_mu_slow"])
    for draws in (
        prior.prior_predictive["obs"],
        posterior.posterior_predictive["obs"],
    ):
        assert draws.shape == (1, 50, 20)
        assert np.isfinite(draws).all()


@pytest.mark.slow
def test_recovers_two_populations():
    s = Sazerac(make_two_populations(1_000, seed=3), two_theory(), FlatLambdaCDM())
    idata = s.sample(draws=1_000, tune=1_000, chains=4, random_seed=1)
    report = check_convergence(idata)
    assert report.ok, report
    posterior = idata.posterior
    for name, true in TWO_TRUTH.items():
        if name == "fraction_fast":
            draws = posterior["fraction"].sel(population="fast")
        else:
            draws = posterior[name]
        assert abs(float(draws.mean()) - true) < 4 * float(draws.std()), name
