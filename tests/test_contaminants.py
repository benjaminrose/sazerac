"""Tests for the outlier component, which every model has by default."""

import json

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from astropy.table import Table
from scipy import special, stats
from synthetic import TRUTH as ONE_TRUTH
from synthetic import (
    add_outliers,
    make_single_population,
    make_two_populations,
)
from test_mixtures import (
    OFFSET,
    SLOPES,
    TRUTH,
    Bimodal,
    gaussians,
    mixture_values,
    one_theory,
    one_values,
    scipy_term,
    two_theory,
    two_values,
)
from test_quadrature import X1_CURV, quadratic_x1_reference
from test_quadrature import theory as slopes_theory
from test_quadrature import values as quadrature_values
from test_sazerac import (
    broken_reference,
    broken_theory,
    broken_values,
    obs_logp,
    to_point,
)

from sazerac import (
    FlatLambdaCDM,
    LambdaCDM,
    Outliers,
    Sazerac,
    SNData,
    SNPopulation,
    SNTheory,
    components,
    priors,
)
from sazerac.builder import (
    check_observables,
    component_logps,
    component_names,
    parameter_groups,
    parameter_priors,
)
from sazerac.diagnostics import check_convergence
from sazerac.populations import Normal
from sazerac.spec import model_from_spec, model_to_spec
from sazerac.standardizations import Linear, Quadratic

# A CustomDist's Python ``random`` cannot be compiled by numba; PyTensor says so.
pytestmark = pytest.mark.filterwarnings("ignore:Numba will use object mode")

F = 0.03
# Unequal widths, so that swapped ones change the likelihood.
OUTLIERS = {
    "outlier_fraction": F,
    "outlier_sigma": 0.7,
    "outlier_x1_sigma": 2.5,
    "outlier_c_sigma": 0.4,
}
C = (0.05, TRUTH["c_sigma"])
NAMES = tuple(OUTLIERS)
WIDTH = priors.TruncatedNormal(1.0, 1.0, 0.1, 5.0)


def correlated_covariance(n_sn: int) -> np.ndarray:
    """A different measurement covariance per SN, with every off-diagonal term."""
    correlation = np.array([[1.0, 0.3, 0.5], [0.3, 1.0, -0.4], [0.5, -0.4, 1.0]])
    scale = np.linspace(0.7, 1.6, n_sn)[:, None]
    errors = scale * np.array([0.06, 0.25, 0.04])
    return errors[:, :, None] * correlation * errors[:, None, :]


def correlated(data: SNData) -> SNData:
    """Use correlated measurements, and shift three SNe so that outliers matter."""
    table = data.table.copy()
    table["m_B"][:3] += [1.5, -2.0, 0.6]
    return SNData(table, list(data.observables), correlated_covariance(data.n_sn))


def distmod(data: SNData, truth: dict[str, float] = TRUTH) -> np.ndarray:
    return AstropyFlatLambdaCDM(H0=70.0, Om0=truth["Om0"]).distmod(data.z).value


def outlier_term(data: SNData, m_b: float = TRUTH["M_B"]) -> np.ndarray:
    """Per-SN weighted log-density of the outliers at OUTLIERS."""
    widths = [OUTLIERS[n] for n in NAMES[1:]]
    out = np.empty(data.n_sn)
    for i, mu in enumerate(distmod(data)):
        cov = data.covariance[i] + np.diag(np.square(widths))
        density = stats.multivariate_normal([mu + m_b, 0.0, 0.0], cov)
        out[i] = np.log(F) + density.logpdf(data.values[i])
    return out


def with_outliers(theory: SNTheory) -> SNTheory:
    return theory.replace(outliers=Outliers())


def logp_columns(
    data: SNData, theory: SNTheory, values: dict[str, object]
) -> np.ndarray:
    """Evaluate ``component_logps`` at untransformed parameter values."""
    params = {k: pt.as_tensor(np.asarray(v, float)) for k, v in values.items()}
    offset = pt.as_tensor(distmod(data) + values["M_B"])
    order = [data.observables.index(o) for o in check_observables(data, theory)]
    o = pt.as_tensor(data.values[:, order])
    cov = data.covariance[:, order][:, :, order]
    return component_logps(o, cov, offset, params, theory).eval()


def test_outliers_are_on_by_default():
    theory = SNTheory(distributions={"x1": Normal(), "c": Normal()})
    assert isinstance(theory.outliers, Outliers)
    assert component_names(theory) == ("all", "outlier")
    listed = parameter_priors(theory, FlatLambdaCDM())
    assert {k: v for k, v in listed.items() if k.startswith("outlier")} == {
        "outlier_fraction": priors.Beta(1.0, 99.0),
        "outlier_sigma": priors.TruncatedNormal(0.5, 0.5, 0.2, 2.0),
        "outlier_x1_sigma": priors.TruncatedNormal(3.0, 3.0, 1.0, 10.0),
        "outlier_c_sigma": priors.TruncatedNormal(0.5, 0.5, 0.1, 1.0),
    }
    model = Sazerac(make_single_population(5, 1), theory, FlatLambdaCDM()).model
    assert set(NAMES) <= {rv.name for rv in model.free_RVs}
    assert "fraction" not in model.named_vars
    assert "population" not in model.coords
    assert np.isfinite(model.compile_logp()(model.initial_point()))


def test_one_population_with_outliers_matches_scipy():
    data = correlated(make_two_populations(20, seed=1))
    model = Sazerac(data, with_outliers(one_theory(Linear())), FlatLambdaCDM()).model
    got = obs_logp(model, one_values("fast", c_mu=C[0], **OUTLIERS))
    x1 = (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"])
    terms = [scipy_term(data, 1 - F, 0.0, SLOPES, x1, C), outlier_term(data)]
    assert got.shape == (20,)
    assert np.any(terms[1] > terms[0]) and np.any(terms[1] < terms[0])
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


@pytest.mark.parametrize("shifted", ["fast", "slow"])
def test_two_populations_with_offset_and_outliers_match_scipy(shifted):
    data = correlated(make_two_populations(20, seed=2))
    offset = priors.Normal(0.0, 0.1)
    theory = with_outliers(two_theory()).replace(
        populations=[
            SNPopulation(
                name,
                distributions={"x1": Normal()},
                magnitude_offset=offset if name == shifted else None,
            )
            for name in ("fast", "slow")
        ]
    )
    # The outliers follow the reference population, whichever one that is.
    shift = {"fast": 0.0, "slow": 0.0, shifted: OFFSET}
    values = two_values(c_mu=C[0], **OUTLIERS) | {f"M_B_offset_{shifted}": OFFSET}
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    fast = (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"])
    slow = (TRUTH["x1_mu_slow"], TRUTH["x1_sigma_slow"])
    w = (1 - F) * TRUTH["fraction_fast"]
    terms = [
        scipy_term(data, w, shift["fast"], SLOPES, fast, C),
        scipy_term(data, 1 - F - w, shift["slow"], SLOPES, slow, C),
        outlier_term(data),
    ]
    np.testing.assert_allclose(
        obs_logp(model, values), special.logsumexp(terms, axis=0), rtol=1e-10
    )
    values |= {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    assert component_names(theory) == ("fast", "slow", "outlier")
    np.testing.assert_allclose(
        logp_columns(data, theory, values), np.stack(terms, axis=1), rtol=1e-10
    )


def test_broken_linear_slope_with_outliers_matches_numerical_integral():
    data = correlated(make_single_population(12, seed=5))
    model = Sazerac(data, with_outliers(broken_theory(0.2)), FlatLambdaCDM()).model
    terms = [np.log1p(-F) + broken_reference(data, 0.2), outlier_term(data)]
    np.testing.assert_allclose(
        obs_logp(model, broken_values(**OUTLIERS)),
        special.logsumexp(terms, axis=0),
        rtol=0,
        atol=1e-8,
    )


def test_quadratic_slope_with_outliers_matches_numerical_integral():
    data = correlated(make_single_population(12, seed=6))
    theory = with_outliers(slopes_theory(Quadratic(), Linear()))
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    terms = [np.log1p(-F) + quadratic_x1_reference(data), outlier_term(data)]
    np.testing.assert_allclose(
        obs_logp(model, quadrature_values(x1_curvature=X1_CURV, **OUTLIERS)),
        special.logsumexp(terms, axis=0),
        rtol=0,
        atol=1e-6,
    )


def test_mixture_form_with_outliers_matches_scipy():
    data = correlated(make_two_populations(20, seed=7))
    theory = with_outliers(one_theory(Linear())).replace(
        distributions={"x1": Bimodal()}
    )
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    got = obs_logp(model, mixture_values("x1", c_mu=C[0], **OUTLIERS))
    terms = [
        scipy_term(data, (1 - F) * w, 0.0, SLOPES, (mean, sd), C)
        for w, mean, sd in gaussians("x1")
    ]
    terms.append(outlier_term(data))
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


@pytest.mark.parametrize("logit", [-30.0, 30.0])
def test_extreme_fractions_are_finite(logit):
    data = correlated(make_two_populations(10, seed=8))
    model = Sazerac(data, with_outliers(one_theory(Linear())), FlatLambdaCDM()).model
    point = to_point(model, one_values("fast", **OUTLIERS))
    name = model.rvs_to_values[model["outlier_fraction"]].name
    assert name == "outlier_fraction_logodds__"
    point[name] = np.asarray(logit)
    assert np.isfinite(model.compile_logp()(point))
    assert np.all(np.isfinite(model.compile_dlogp()(point)))


def test_intrinsic_dispersion_is_not_in_the_outlier_term():
    data = correlated(make_two_populations(6, seed=3))
    theory = with_outliers(one_theory(Linear()))
    values = one_values("fast", **OUTLIERS)
    values |= {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    first = logp_columns(data, theory, values)
    second = logp_columns(data, theory, values | {"sigma_int": 0.6})
    np.testing.assert_array_equal(first[:, 1], second[:, 1])
    assert np.all(first[:, 0] != second[:, 0])


def test_bright_and_faint_outliers_are_treated_alike():
    data = make_single_population(2, seed=4)
    table = data.table.copy()
    table["m_B"] = distmod(data) + TRUTH["M_B"] + np.array([5.0, -5.0])
    table["x1"], table["c"] = 0.0, 0.0
    cov = np.broadcast_to(correlated_covariance(2)[0], (2, 3, 3))
    data = SNData(table, list(data.observables), cov)
    theory = with_outliers(one_theory(Linear()))
    values = one_values("fast", **OUTLIERS)
    slopes = {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    columns = logp_columns(data, theory, values | slopes)
    np.testing.assert_allclose(columns[0, 1], columns[1, 1], rtol=1e-12)
    assert np.all(columns[:, 1] > columns[:, 0] + 20)

    model = Sazerac(data, theory, FlatLambdaCDM()).model
    gradient = model.compile_dlogp()(to_point(model, values))
    assert np.all(np.isfinite(gradient))


def test_outliers_false_removes_the_component():
    theory = SNTheory(distributions={"x1": Normal(), "c": Normal()})
    without = theory.replace(outliers=False)
    assert without.outliers is False
    assert component_names(without) == ("all",)
    names = list(parameter_priors(theory, FlatLambdaCDM()))
    kept = [n for n in names if n not in NAMES]
    assert list(parameter_priors(without, FlatLambdaCDM())) == kept
    analysis = Sazerac(make_single_population(5, 1), theory, FlatLambdaCDM())
    removed = analysis.replace(outliers=False)
    assert removed.theory.outliers is False
    assert not set(NAMES) & set(removed.model.named_vars)
    assert set(NAMES) <= set(analysis.model.named_vars)


def test_replace_keeps_and_changes_the_outliers():
    custom = Outliers(priors={"fraction": priors.Beta(1.0, 19.0)})
    theory = SNTheory(distributions={"x1": Normal()}, outliers=custom)
    assert theory.replace(magnitude="mag").outliers is custom
    assert theory.replace(outliers=False).replace(magnitude="mag").outliers is False
    analysis = Sazerac(make_single_population(5, 1), theory, FlatLambdaCDM())
    assert analysis.replace(name="other").theory.outliers is custom
    new = Outliers()
    assert analysis.replace(outliers=new).theory.outliers is new


@pytest.mark.parametrize("bad", [True, 0, None, "yes", Outliers, Normal()])
def test_outliers_argument_is_type_checked(bad):
    with pytest.raises(TypeError, match="outliers must be an Outliers.*or False"):
        SNTheory(outliers=bad)


def test_outlier_priors_and_widths_can_be_changed():
    fraction = priors.Uniform(0.0, 0.2)
    sigma = priors.HalfNormal(2.0)
    outliers = Outliers(
        widths={"x1": WIDTH}, priors={"fraction": fraction, "sigma": sigma}
    )
    theory = one_theory(Linear()).replace(outliers=outliers)
    listed = parameter_priors(theory, FlatLambdaCDM())
    assert listed["outlier_fraction"] == fraction
    assert listed["outlier_sigma"] == sigma
    assert listed["outlier_x1_sigma"] == WIDTH
    assert listed["outlier_c_sigma"] == Outliers().widths["c"]
    with pytest.raises(ValueError, match=r"x1_sigma.*\['fraction', 'sigma'\]"):
        Outliers(priors={"x1_sigma": WIDTH})
    with pytest.raises(TypeError, match="widths.*'x1'.*Prior.*float"):
        Outliers(widths={"x1": 3.0})


def test_observable_without_a_width_raises():
    distributions = {"x1": Normal(), "s": Normal()}
    with pytest.raises(ValueError, match="'s'") as error:
        SNTheory(distributions=distributions)
    assert "widths={'s': " in str(error.value)
    # A misspelled observable ends up here too.
    with pytest.raises(ValueError, match=r"'X1'.*spelling.*\['x1', 'c'\]"):
        SNTheory(distributions={"X1": Normal(), "c": Normal()})
    theory = SNTheory(
        distributions=distributions, outliers=Outliers(widths={"s": WIDTH})
    )
    listed = parameter_priors(theory, FlatLambdaCDM())
    assert listed["outlier_s_sigma"] == WIDTH
    assert "outlier_x1_sigma" in listed
    # The default width for c is ignored, because the theory does not use c.
    assert "outlier_c_sigma" not in listed
    SNTheory(distributions=distributions, outliers=False)


def test_width_for_an_unused_observable_raises():
    with pytest.raises(ValueError, match="'X1'"):
        SNTheory(
            distributions={"x1": Normal()}, outliers=Outliers(widths={"X1": WIDTH})
        )
    # Also when the user passes one that has a default.
    with pytest.raises(ValueError, match="'c'"):
        SNTheory(distributions={"x1": Normal()}, outliers=Outliers(widths={"c": WIDTH}))
    with pytest.raises(ValueError, match=r"'m_B'.*priors=\{'sigma': "):
        SNTheory(outliers=Outliers(widths={"m_B": WIDTH}))


def test_unused_width_equal_to_its_default_is_ignored():
    default = Outliers().widths["c"]
    theory = SNTheory(
        distributions={"x1": Normal()}, outliers=Outliers(widths={"c": default})
    )
    assert list(theory.outlier_widths()) == ["x1"]


def test_theory_rebuilt_from_its_spec_can_drop_its_populations():
    # x1 is declared only in the populations, so it goes when they do.
    theory = SNTheory(
        distributions={"c": Normal()},
        slopes={"c": Linear()},
        populations=two_theory().populations,
        order_by="x1",
    )
    rebuilt = SNTheory.from_spec(json.loads(json.dumps(theory.to_spec())))
    assert "x1" in rebuilt.outlier_widths()
    one = rebuilt.replace(populations=())
    assert one.standardized_observables() == ("c",)
    assert one.to_spec() == theory.replace(populations=()).to_spec()


@pytest.mark.parametrize(
    "prior",
    [
        priors.Beta(2.0, 5.0),
        priors.Uniform(0.0, 1.0),
        priors.Uniform(0.0, 0.1),
        priors.TruncatedNormal(0.02, 0.01, 0.0, 1.0),
    ],
)
def test_fraction_priors_within_zero_and_one_are_accepted(prior):
    outliers = Outliers(priors={"fraction": prior})
    rebuilt = components.from_spec("outliers", outliers.to_spec())
    assert rebuilt.resolved_priors()["fraction"] == prior


@pytest.mark.parametrize(
    "prior",
    [
        priors.HalfNormal(0.01),
        priors.Normal(0.01, 0.001),
        priors.Uniform(0.0, 1.5),
        priors.Uniform(-0.1, 0.5),
        priors.TruncatedNormal(0.02, 0.01, 0.0, 1.1),
        priors.TruncatedNormal(0.02, 0.01, -0.1, 1.0),
        priors.Dirichlet(),
    ],
)
def test_other_fraction_priors_raise(prior):
    name = type(prior).__name__
    message = rf"fraction.*{name}\(.*Beta.*Uniform.*TruncatedNormal.*\[0, 1\]"
    with pytest.raises(ValueError, match=message):
        Outliers(priors={"fraction": prior})
    spec = with_outliers(one_theory(Linear())).to_spec()
    spec["outliers"]["priors"]["fraction"] = prior.to_spec()
    with pytest.raises(ValueError, match=message):
        SNTheory.from_spec(spec)


def test_parameter_name_clash_with_outliers_raises():
    theory = SNTheory(
        distributions={"outlier": Normal()},
        outliers=Outliers(widths={"outlier": WIDTH}),
    )
    with pytest.raises(ValueError, match=r"'outlier_sigma'.*Normal.*outliers"):
        parameter_priors(theory, FlatLambdaCDM())


def test_groups_and_summary():
    theory = with_outliers(one_theory(Linear()))
    groups = parameter_groups(theory, FlatLambdaCDM())
    assert tuple(k for k, v in groups.items() if v == "Outliers") == NAMES
    analysis = Sazerac(make_single_population(5, 1), theory, FlatLambdaCDM())
    text = analysis.summary()
    for name in NAMES:
        assert name in text
    assert "Beta(alpha=1.0, beta=99.0)" in text
    assert "outliers: included" in theory.summary().splitlines()
    without = theory.replace(outliers=False).summary()
    assert "outliers: none" in without.splitlines()


@pytest.mark.parametrize(
    "outliers",
    [
        False,
        Outliers(),
        Outliers(
            widths={"s": WIDTH, "x1": priors.HalfNormal(4.0)},
            priors={"fraction": priors.Beta(2.0, 50.0)},
        ),
    ],
    ids=["none", "default", "custom"],
)
def test_spec_round_trip(outliers):
    observables = ["x1"] if not outliers or "s" not in outliers.widths else ["x1", "s"]
    theory = SNTheory(
        distributions={obs: Normal() for obs in observables}, outliers=outliers
    )
    spec = json.loads(json.dumps(model_to_spec(theory, FlatLambdaCDM())))
    rebuilt, cosmology = model_from_spec(spec)
    assert model_to_spec(rebuilt, cosmology) == spec
    assert parameter_priors(rebuilt, cosmology) == parameter_priors(theory, cosmology)
    if outliers is False:
        assert spec["theory"]["outliers"] is False and rebuilt.outliers is False
    else:
        # Every prior in use is written, so a changed default cannot change the model.
        assert list(spec["theory"]["outliers"]["widths"]) == observables
        assert set(spec["theory"]["outliers"]["priors"]) == {"fraction", "sigma"}


def test_component_round_trip_keeps_custom_widths():
    outliers = Outliers(widths={"s": WIDTH})
    spec = json.loads(json.dumps(outliers.to_spec()))
    rebuilt = components.from_spec("outliers", spec)
    assert isinstance(rebuilt, Outliers)
    assert rebuilt.widths == outliers.widths
    assert rebuilt.to_spec() == spec


@pytest.mark.parametrize("bad", [True, None, "Outliers", 1])
def test_malformed_outliers_spec_raises(bad):
    spec = one_theory(Linear()).to_spec() | {"outliers": bad}
    with pytest.raises(ValueError, match="'outliers' in theory spec"):
        SNTheory.from_spec(spec)


def test_malformed_widths_spec_raises():
    spec = with_outliers(one_theory(Linear())).to_spec()
    spec["outliers"]["widths"] = [1.0]
    with pytest.raises(ValueError, match="widths"):
        SNTheory.from_spec(spec)


@pytest.mark.parametrize("two", [False, True])
def test_impossible_universe_has_zero_likelihood(two):
    base = make_two_populations(5, seed=0)
    table = base.table.copy()
    table["z"][0] = 2.5
    data = SNData(table, ["m_B", "x1", "c"], base.covariance)
    theory = with_outliers(two_theory() if two else one_theory(Linear()))
    values = two_values(**OUTLIERS) if two else one_values("fast", **OUTLIERS)
    model = Sazerac(data, theory, LambdaCDM()).model
    gradient = model.compile_dlogp()
    impossible = values | {"Om0": 0.1, "Ok0": -1.1}
    assert np.all(np.isneginf(obs_logp(model, impossible)))
    assert np.all(np.isfinite(gradient(to_point(model, impossible))))
    possible = values | {"Ok0": 0.0}
    assert np.all(np.isfinite(obs_logp(model, possible)))
    assert np.all(np.isfinite(gradient(to_point(model, possible))))


def test_nan_distances_stay_visible():
    snapshot = components._snapshot_registry()
    try:

        class NaNDistancesWithOutliers(FlatLambdaCDM):
            """A broken cosmology whose distance moduli are all NaN."""

            def distmod(self, z, **params):
                return super().distmod(z, **params) * np.nan

        theory = with_outliers(one_theory(Linear()))
        data = make_single_population(5, seed=0)
        model = Sazerac(data, theory, NaNDistancesWithOutliers()).model
        assert np.all(np.isnan(obs_logp(model, one_values("fast", **OUTLIERS))))
    finally:
        components._restore_registry(snapshot)


@pytest.mark.parametrize("two", [False, True], ids=["one", "two"])
def test_draws_match_likelihood(two):
    data = make_two_populations(1, seed=6)
    slopes = (-0.4, TRUTH["c_slope"])
    f, width = 0.3, 0.9
    theory = with_outliers(two_theory(True) if two else one_theory(Linear()))
    values = two_values(M_B_offset_fast=0.5) if two else one_values("fast")
    values |= OUTLIERS | {
        "outlier_fraction": f,
        "outlier_sigma": width,
        "sigma_int": 0.3,
        "x1_slope_angle": np.arctan(slopes[0]),
    }
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    free = {rv.name for rv in model.free_RVs}
    fixed = {k: v for k, v in values.items() if k in free}
    n = 200_000
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=n, random_seed=7)[:, 0]

    base = distmod(data)[0] + TRUTH["M_B"]
    noise = data.covariance[0, 0, 0]
    populations = [("fast", 0.5, TRUTH["fraction_fast"])] if two else [("fast", 0, 1)]
    if two:
        populations.append(("slow", 0.0, 1 - TRUTH["fraction_fast"]))
    weights, means, variances = [f], [base], [width**2 + noise]
    for name, shift, w in populations:
        weights.append((1 - f) * w)
        means.append(
            base
            + shift
            + slopes[0] * TRUTH[f"x1_mu_{name}"]
            + slopes[1] * TRUTH["c_mu"]
        )
        variances.append(
            0.3**2
            + noise
            + (slopes[0] * TRUTH[f"x1_sigma_{name}"]) ** 2
            + (slopes[1] * TRUTH["c_sigma"]) ** 2
        )
    # Compare the whole distribution, not only its mean and variance.
    edges = base + np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5])
    expected = sum(
        w * stats.norm.cdf(edges, m, np.sqrt(v))
        for w, m, v in zip(weights, means, variances, strict=True)
    )
    below = (draws[:, None] < edges).mean(axis=0)
    error = np.sqrt(expected * (1 - expected) / n)
    assert np.all(np.abs(below - expected) < 5 * error)


def test_predictive_shapes():
    theory = with_outliers(two_theory(fast_slope=Quadratic()))
    model = Sazerac(make_two_populations(20, 1), theory, FlatLambdaCDM()).model
    with model:
        prior = pm.sample_prior_predictive(draws=50, random_seed=1)
        posterior = pm.sample_posterior_predictive(
            prior.prior, random_seed=2, progressbar=False
        )
    for draws in (
        prior.prior_predictive["obs"],
        posterior.posterior_predictive["obs"],
    ):
        assert draws.shape == (1, 50, 20)
        assert np.isfinite(draws).all()


def test_no_discrete_or_per_sn_parameters():
    theory = with_outliers(one_theory(Linear()))
    model = Sazerac(make_two_populations(30, 1), theory, FlatLambdaCDM()).model
    assert model.discrete_value_vars == []
    assert all(rv.ndim == 0 for rv in model.free_RVs)
    assert model.named_vars_to_dims["obs"] == ("sn",)


def test_synthetic_outliers_are_half_bright_and_half_faint():
    clean = make_single_population(100, seed=1)
    data = add_outliers(clean, 10, seed=2)
    assert isinstance(data.table, Table) and data.n_sn == 100
    changed = np.any(data.values != clean.values, axis=1)
    assert changed.sum() == 10
    residual = data.values[changed, 0] - distmod(data)[changed] - ONE_TRUTH["M_B"]
    assert np.sum(residual > 0.5) == np.sum(residual < -0.5) == 5


@pytest.mark.slow
def test_recovers_outlier_fraction():
    data = add_outliers(make_single_population(1_000, seed=4), 10, seed=5)
    theory = with_outliers(one_theory(Linear()))
    analysis = Sazerac(data, theory, FlatLambdaCDM())
    idata = analysis.sample(draws=1_000, tune=1_000, chains=4, random_seed=1)
    report = check_convergence(idata)
    assert report.ok, report
    for name, true in (ONE_TRUTH | {"outlier_fraction": 0.01}).items():
        draws = idata.posterior[name]
        assert abs(float(draws.mean()) - true) < 4 * float(draws.std()), name
