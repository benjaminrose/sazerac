"""Tests for models with several SN Ia populations."""

import warnings

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from scipy import integrate, special, stats
from synthetic import NO_TYPES, TWO_TRUTH, make_two_populations
from test_sazerac import obs_logp, to_point

from sazerac import (
    FlatLambdaCDM,
    LambdaCDM,
    Sazerac,
    SNData,
    SNPopulation,
    SNTheory,
    components,
    priors,
)
from sazerac.builder import component_names, parameter_groups, parameter_priors
from sazerac.diagnostics import PerformanceWarning, check_convergence
from sazerac.populations import GaussianMixtureForm, Normal, Population
from sazerac.standardizations import BrokenLinear, Linear, Quadratic, Standardization

# A CustomDist's Python ``random`` cannot be compiled by numba; PyTensor says so.
pytestmark = pytest.mark.filterwarnings("ignore:Numba will use object mode")

OFFSET = 0.07
# Unequal widths, so that a swapped or shared width changes the likelihood.
TRUTH = TWO_TRUTH | {"x1_sigma_fast": 0.4, "x1_sigma_slow": 0.9}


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
        outliers=False,
        **options,
    )


def two_values(**overrides: object) -> dict[str, object]:
    """Untransformed free-variable values of the ordered model at TRUTH."""
    t = TRUTH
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
    values["x1_mu"] = TRUTH[f"x1_mu_{population}"]
    values["x1_sigma"] = TRUTH[f"x1_sigma_{population}"]
    return values | overrides


def one_theory(x1_slope: Standardization) -> SNTheory:
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": x1_slope, "c": Linear()},
        outliers=False,
    )


def scipy_term(
    data: SNData,
    weight: float,
    shift: float,
    slopes: tuple[float, float],
    x1: tuple[float, float],
    c: tuple[float, float],
) -> np.ndarray:
    """Per-SN weighted log-density of one linear population.

    ``x1`` and ``c`` are (mean, sd); ``shift`` is its magnitude offset.
    """
    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=TRUTH["Om0"]).distmod(data.z).value
    mean, sd = np.array([x1, c]).T
    a = np.vstack([slopes, np.eye(2)])
    scatter = a @ np.diag(sd**2) @ a.T
    scatter[0, 0] += TRUTH["sigma_int"] ** 2
    out = np.empty(data.n_sn)
    for i in range(data.n_sn):
        magnitude = mu[i] + TRUTH["M_B"] + shift + np.dot(slopes, mean)
        density = stats.multivariate_normal(
            [magnitude, *mean], data.covariance[i] + scatter
        )
        out[i] = np.log(weight) + density.logpdf(data.values[i])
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
    slopes = (TRUTH["x1_slope"], TRUTH["c_slope"])
    c = (TRUTH["c_mu"], TRUTH["c_sigma"])
    f = TRUTH["fraction_fast"]
    fast_x1 = (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"])
    slow_x1 = (TRUTH["x1_mu_slow"], TRUTH["x1_sigma_slow"])
    terms = [
        scipy_term(data, f, shift.get("M_B_offset_fast", 0.0), slopes, fast_x1, c),
        scipy_term(data, 1 - f, 0.0, slopes, slow_x1, c),
    ]
    assert got.shape == (20,)
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def test_three_populations_match_scipy():
    # "a" and "b" own an x1 slope, "b" and "d" an offset, and "d" its c distribution.
    offset = priors.Normal(0.0, 0.1)
    x1 = {"x1": Normal()}
    theory = SNTheory(
        distributions={"c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        populations=[
            SNPopulation("a", distributions=x1, slopes={"x1": Linear()}),
            SNPopulation(
                "b",
                distributions=x1,
                slopes={"x1": Linear()},
                magnitude_offset=offset,
            ),
            SNPopulation(
                "d", distributions=x1 | {"c": Normal()}, magnitude_offset=offset
            ),
        ],
        order_by="x1",
        outliers=False,
    )
    data = make_two_populations(20, seed=8)
    values = two_values(
        x1_mu_ordered=[-1.5, 0.2, 1.0],
        fraction=[0.2, 0.3, 0.5],
        x1_sigma_a=0.4,
        x1_sigma_b=0.7,
        x1_sigma_d=1.1,
        x1_slope_a_angle=np.arctan(-0.3),
        x1_slope_b_angle=np.arctan(-0.05),
        M_B_offset_b=0.1,
        M_B_offset_d=-0.2,
        c_mu_d=0.08,
        c_sigma_d=0.2,
    )
    got = obs_logp(Sazerac(data, theory, FlatLambdaCDM()).model, values)

    c = (TRUTH["c_mu"], TRUTH["c_sigma"])
    c_slope = TRUTH["c_slope"]
    terms = [
        scipy_term(data, 0.2, 0.0, (-0.3, c_slope), (-1.5, 0.4), c),
        scipy_term(data, 0.3, 0.1, (-0.05, c_slope), (0.2, 0.7), c),
        scipy_term(
            data, 0.5, -0.2, (TRUTH["x1_slope"], c_slope), (1.0, 1.1), (0.08, 0.2)
        ),
    ]
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def test_identical_populations_equal_one_population():
    data = make_two_populations(20, seed=2)
    two = Sazerac(data, two_theory(identified_by_priors=True), FlatLambdaCDM()).model
    same = {"x1_mu_slow": -1.2, "x1_sigma_slow": TRUTH["x1_sigma_fast"]}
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
    log_weights = np.log([TRUTH["fraction_fast"], 1 - TRUTH["fraction_fast"]])
    expected = special.logsumexp(np.stack(terms, axis=1) + log_weights, axis=1)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_sn_far_from_populations_has_finite_value_and_gradient():
    data = make_two_populations(5, seed=4)
    observed = data.values.copy()
    sd = np.hypot(TRUTH["x1_sigma_fast"], 0.2)
    narrow = {"x1_sigma_slow": 40.0}
    observed[0, 1] = TRUTH["x1_mu_fast"] + 50 * sd  # near the wide slow one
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
    listed = parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
    assert listed["x1_mu_fast"] == listed["x1_mu_slow"] == mean
    assert listed["fraction"] == priors.Dirichlet()
    assert "x1_mu_ordered" not in listed
    groups = parameter_groups(theory, FlatLambdaCDM(), NO_TYPES)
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
    names = parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
    assert "x1_mu" not in names and "x1_mu_fast" in names


def test_one_declared_population_keeps_its_suffix():
    data = make_two_populations(20, seed=5)
    theory = two_theory().replace(
        populations=[SNPopulation("fast", distributions={"x1": Normal()})]
    )
    assert component_names(theory, NO_TYPES) == ("fast",)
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
        parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)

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
    t = TRUTH
    curvature = 0.1 if isinstance(slope, Quadratic) else 0.0
    values = two_values(M_B_offset_fast=0.5)
    fixed = {k: v for k, v in values.items() if k in model.named_vars}
    # A steep slope on the wide population makes a swapped or shared width visible.
    fixed |= {"x1_slope_angle": np.arctan(-0.4), "x1_slope_fast_angle": np.arctan(-0.1)}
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
            base + 0.5 - 0.1 * m + curvature * (m**2 + s**2),
            base - 0.4 * t["x1_mu_slow"],
        ]
    )
    # Var(a u + b u^2) = (a + 2 b m)^2 s^2 + 2 b^2 s^4 for u ~ N(m, s^2).
    variances = common + np.array(
        [
            (-0.1 + 2 * curvature * m) ** 2 * s**2 + 2 * curvature**2 * s**4,
            (0.4 * t["x1_sigma_slow"]) ** 2,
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


# Fixed weights and width ratio of the test mixture: unequal, like its means.
WEIGHT = 0.3
RATIO = 1.6
GAPS = {"x1": 1.5, "c": 0.12}


# Module level, so that numba's pickling of ``random`` finds the classes by reference
# (a class local to a function is rebuilt and registered twice); then unregistered.
_registry = components._snapshot_registry()


class Bimodal(Population):
    params = {
        "mu": priors.Normal(0.0, 1.0),
        "sigma": priors.HalfNormal(1.0),
        "gap": priors.HalfNormal(1.0),
    }

    def weight(self, params):
        return WEIGHT

    def form(self, **params):
        w, mu, sigma = self.weight(params), params["mu"], params["sigma"]
        return GaussianMixtureForm(
            weights=(w, 1 - w),
            means=(mu, mu + params["gap"]),
            sigmas=(sigma, RATIO * sigma),
        )

    def draw(self, rng, size, **params):
        first = rng.random(size) < self.weight(params)
        mean = np.where(first, params["mu"], params["mu"] + params["gap"])
        sd = np.where(first, 1.0, RATIO) * params["sigma"]
        return rng.normal(mean, sd, size)


class FreeWeight(Bimodal):
    params = Bimodal.params | {"w": priors.Uniform(0.0, 1.0)}

    def weight(self, params):
        return params["w"]


class OneTerm(Population):
    params = dict(Normal.params)

    def form(self, **params):
        return GaussianMixtureForm([1.0], [params["mu"]], [params["sigma"]])

    def draw(self, rng, size, **params):
        return rng.normal(params["mu"], params["sigma"], size)


components._restore_registry(_registry)


def gaussians(obs: str, w: float = WEIGHT) -> list[tuple[float, float, float]]:
    """(weight, mean, sd) of the test mixture at TRUTH's x1 or c values."""
    mu = TRUTH["x1_mu_fast" if obs == "x1" else "c_mu"]
    sd = TRUTH["x1_sigma_fast" if obs == "x1" else "c_sigma"]
    return [(w, mu, sd), (1 - w, mu + GAPS[obs], RATIO * sd)]


def mixture_values(*mixed: str, **overrides: float) -> dict[str, float]:
    """One-population values with the test mixture on the ``mixed`` observables."""
    values = one_values("fast") | {f"{obs}_gap": GAPS[obs] for obs in mixed}
    return values | overrides


SLOPES = (TRUTH["x1_slope"], TRUTH["c_slope"])
C = (TRUTH["c_mu"], TRUTH["c_sigma"])


def test_x1_mixture_matches_scipy():
    data = make_two_populations(20, seed=1)
    theory = one_theory(Linear()).replace(distributions={"x1": Bimodal()})
    got = obs_logp(Sazerac(data, theory, FlatLambdaCDM()).model, mixture_values("x1"))
    terms = [
        scipy_term(data, w, 0.0, SLOPES, (mean, sd), C)
        for w, mean, sd in gaussians("x1")
    ]
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def test_x1_and_c_mixtures_give_the_four_term_product():
    data = make_two_populations(20, seed=2)
    theory = one_theory(Linear()).replace(
        distributions={"x1": Bimodal(), "c": Bimodal()}
    )
    got = obs_logp(
        Sazerac(data, theory, FlatLambdaCDM()).model, mixture_values("x1", "c")
    )
    terms = [
        scipy_term(data, w1 * w2, 0.0, SLOPES, (m1, s1), (m2, s2))
        for w1, m1, s1 in gaussians("x1")
        for w2, m2, s2 in gaussians("c")
    ]
    assert got.shape == (20,)
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def test_one_term_mixture_equals_gaussian_form():
    data = make_two_populations(20, seed=3)
    theory = one_theory(Linear()).replace(
        distributions={"x1": OneTerm(), "c": OneTerm()}
    )
    got = obs_logp(Sazerac(data, theory, FlatLambdaCDM()).model, one_values("fast"))
    expected = scipy_term(
        data, 1.0, 0.0, SLOPES, (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"]), C
    )
    np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_one_population_of_two_with_a_mixture_matches_scipy():
    data = make_two_populations(20, seed=4)
    theory = SNTheory(
        distributions={"c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        populations=[
            SNPopulation("fast", distributions={"x1": Bimodal()}),
            SNPopulation(
                "slow",
                distributions={"x1": Normal()},
                magnitude_offset=priors.Normal(0.0, 0.1),
            ),
        ],
        outliers=False,
    )
    values = two_values(x1_gap_fast=GAPS["x1"], M_B_offset_slow=OFFSET)
    del values["x1_mu_ordered"]
    got = obs_logp(Sazerac(data, theory, FlatLambdaCDM()).model, values)
    f = TRUTH["fraction_fast"]
    slow = (TRUTH["x1_mu_slow"], TRUTH["x1_sigma_slow"])
    terms = [
        scipy_term(data, f * w, 0.0, SLOPES, (mean, sd), C)
        for w, mean, sd in gaussians("x1")
    ]
    terms.append(scipy_term(data, 1 - f, OFFSET, SLOPES, slow, C))
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def scipy_integral(data: SNData, shift, breaks: list[float]) -> np.ndarray:
    """Per-SN log-likelihood with a mixture x1 of nonlinear magnitude ``shift``.

    Integrates over true x1 numerically; c is linear and marginalized exactly.
    """
    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=TRUTH["Om0"]).distmod(data.z).value
    slope = TRUTH["c_slope"]
    a = np.array([slope, 0.0, 1.0])
    scatter = TRUTH["c_sigma"] ** 2 * np.outer(a, a)
    scatter[0, 0] += TRUTH["sigma_int"] ** 2
    out = np.empty(data.n_sn)
    for i in range(data.n_sn):
        cov = data.covariance[i] + scatter

        def density(u: float, i: int = i, cov: np.ndarray = cov) -> float:
            mean = [
                mu[i] + TRUTH["M_B"] + shift(u) + slope * TRUTH["c_mu"],
                u,
                TRUTH["c_mu"],
            ]
            prior = sum(w * stats.norm.pdf(u, m, s) for w, m, s in gaussians("x1"))
            return prior * stats.multivariate_normal.pdf(data.values[i], mean, cov)

        edges = [-12.0, *breaks, 12.0]
        out[i] = np.log(
            sum(
                integrate.quad(
                    density, low, high, points=[data.values[i, 1]], limit=200
                )[0]
                if low < data.values[i, 1] < high
                else integrate.quad(density, low, high, limit=200)[0]
                for low, high in zip(edges[:-1], edges[1:], strict=True)
            )
        )
    return out


BROKEN = {
    "slope_low_angle": np.arctan(-0.3),
    "slope_high_angle": np.arctan(-0.1),
    "break_point": -1.0,
}


@pytest.mark.parametrize(
    ("slope", "params", "shift", "breaks"),
    [
        (
            BrokenLinear(),
            BROKEN,
            lambda u: (-0.3 if u < -1.0 else -0.1) * (u + 1.0) + 0.3,
            [-1.0],
        ),
        (
            Quadratic(),
            {"slope_angle": np.arctan(-0.2), "curvature": 0.05},
            lambda u: -0.2 * u + 0.05 * u**2,
            [],
        ),
    ],
    ids=["broken", "quadratic"],
)
def test_mixture_with_nonlinear_slope(slope, params, shift, breaks):
    data = make_two_populations(10, seed=3)
    own = {f"x1_{p}": v for p, v in params.items()}
    theory = one_theory(slope).replace(distributions={"x1": Bimodal()})
    got = obs_logp(
        Sazerac(data, theory, FlatLambdaCDM()).model, mixture_values("x1", **own)
    )
    single = Sazerac(data, one_theory(slope), FlatLambdaCDM()).model
    terms = [
        np.log(w) + obs_logp(single, one_values("fast", x1_mu=m, x1_sigma=s, **own))
        for w, m, s in gaussians("x1")
    ]
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)
    np.testing.assert_allclose(got, scipy_integral(data, shift, breaks), atol=1e-6)


def test_c_mixture_with_two_broken_slopes():
    """The mixture is on the kinked latent that is integrated numerically."""
    data = make_two_populations(10, seed=5)
    own = {f"x1_{p}": v for p, v in BROKEN.items()}
    own |= {
        "c_slope_low_angle": np.arctan(2.0),
        "c_slope_high_angle": np.arctan(3.5),
        "c_break_point": 0.02,
    }
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": BrokenLinear(), "c": BrokenLinear()},
        outliers=False,
    )
    with pytest.warns(PerformanceWarning):
        single = Sazerac(data, theory, FlatLambdaCDM()).model
    with pytest.warns(PerformanceWarning):
        mixed = Sazerac(
            data, theory.replace(distributions={"c": Bimodal()}), FlatLambdaCDM()
        ).model
    got = obs_logp(mixed, mixture_values("c", **own))
    terms = [
        np.log(w) + obs_logp(single, one_values("fast", c_mu=m, c_sigma=s, **own))
        for w, m, s in gaussians("c")
    ]
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def test_sampled_weights_match_scipy_with_finite_gradient():
    base = make_two_populations(20, seed=6)
    theory = one_theory(Linear()).replace(distributions={"x1": FreeWeight()})
    model = Sazerac(base, theory, FlatLambdaCDM()).model
    values = mixture_values("x1", x1_w=0.2)
    terms = [
        scipy_term(base, w, 0.0, SLOPES, (mean, sd), C)
        for w, mean, sd in gaussians("x1", 0.2)
    ]
    np.testing.assert_allclose(
        obs_logp(model, values), special.logsumexp(terms, axis=0), rtol=1e-10
    )
    gradient = model.compile_dlogp(vars=[model["x1_w"]])(to_point(model, values))
    assert np.all(np.isfinite(gradient)) and np.all(gradient != 0)

    table = base.table.copy()
    table["z"][0] = 2.5
    data = SNData(table, ["m_B", "x1", "c"], base.covariance)
    model = Sazerac(data, theory, LambdaCDM()).model
    impossible = mixture_values("x1", x1_w=0.2, Om0=0.1, Ok0=-1.1)
    assert np.all(np.isneginf(obs_logp(model, impossible)))
    assert np.all(np.isfinite(model.compile_dlogp()(to_point(model, impossible))))


def test_mixture_population_draws_match_likelihood():
    data = make_two_populations(1, seed=6)
    theory = one_theory(Linear()).replace(
        distributions={"x1": Bimodal(), "c": Bimodal()}
    )
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    t = TRUTH
    slopes = (-0.4, t["c_slope"])
    values = mixture_values("x1", "c", x1_slope_angle=np.arctan(slopes[0]))
    fixed = {k: v for k, v in values.items() if k in model.named_vars}
    fixed = {k: v for k, v in fixed.items() if model[k] in model.free_RVs}
    n = 200_000
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=n, random_seed=7)[:, 0]

    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=t["Om0"]).distmod(data.z).value[0]
    weights, means, variances = [], [], []
    for w1, m1, s1 in gaussians("x1"):
        for w2, m2, s2 in gaussians("c"):
            weights.append(w1 * w2)
            means.append(mu + t["M_B"] + slopes[0] * m1 + slopes[1] * m2)
            variances.append(
                t["sigma_int"] ** 2
                + data.covariance[0, 0, 0]
                + (slopes[0] * s1) ** 2
                + (slopes[1] * s2) ** 2
            )
    weights, means = np.array(weights), np.array(means)
    mean = weights @ means
    var = weights @ (np.array(variances) + means**2) - mean**2
    assert abs(draws.mean() - mean) < 5 * np.sqrt(var / n)
    squared = (draws - draws.mean()) ** 2
    assert abs(draws.var() - var) < 5 * squared.std() / np.sqrt(n)


@pytest.mark.parametrize(
    ("weights", "means", "sigmas", "match"),
    [
        ([0.3, 0.7], [0.0], [1.0, 2.0], "same length"),
        ([0.3, 0.7], [0.0, 1.0], [1.0], "same length"),
        ([1.0], [0.0, 1.0], [1.0, 2.0], "same length"),
        ([], [], [], "at least one"),
        ([0.3, 0.6], [0.0, 1.0], [1.0, 2.0], "sum to 1"),
        ([1.2, -0.2], [0.0, 1.0], [1.0, 2.0], "positive"),
        ([0.0, 1.0], [0.0, 1.0], [1.0, 2.0], "positive"),
        (np.array([np.nan, 1.0]), [0.0, 1.0], [1.0, 2.0], "positive"),
    ],
)
def test_mixture_form_rejects_bad_terms(weights, means, sigmas, match):
    with pytest.raises(ValueError, match=match):
        GaussianMixtureForm(weights, means, sigmas)


def test_mixture_form_does_not_check_symbolic_weights():
    GaussianMixtureForm([pt.dscalar("w"), 0.9], [0.0, 1.0], [1.0, 2.0])


def test_mixture_population_cannot_be_ordered():
    populations = [
        SNPopulation(name, distributions={"x1": Bimodal()}) for name in ("a", "b")
    ]
    with pytest.raises(ValueError, match="declares no location parameter"):
        SNTheory(distributions={"c": Normal()}, populations=populations, order_by="x1")


@pytest.mark.slow
def test_recovers_two_populations():
    s = Sazerac(
        make_two_populations(1_000, seed=3, truth=TRUTH), two_theory(), FlatLambdaCDM()
    )
    idata = s.sample(draws=1_000, tune=1_000, chains=4, random_seed=1)
    report = check_convergence(idata)
    assert report.ok, report
    posterior = idata.posterior
    for name, true in TRUTH.items():
        if name == "fraction_fast":
            draws = posterior["fraction"].sel(population="fast")
        else:
            draws = posterior[name]
        assert abs(float(draws.mean()) - true) < 4 * float(draws.std()), name
