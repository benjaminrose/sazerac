"""Tests for the outlier and contaminant components."""

import json
import warnings

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from astropy.table import Table
from scipy import special, stats
from synthetic import (
    CONTAMINANT_TRUTH,
    NO_TYPES,
    add_outliers,
    make_photometric,
    make_single_population,
    make_two_populations,
)
from synthetic import TRUTH as ONE_TRUTH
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
    PolynomialContaminants,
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
from sazerac.contaminants import (
    Contaminants,
    ContaminantTerm,
    contaminant_weight,
)
from sazerac.diagnostics import PerformanceWarning, check_convergence
from sazerac.populations import GaussianForm, Normal
from sazerac.spec import model_from_spec, model_to_spec
from sazerac.standardizations import BrokenLinear, Linear, Quadratic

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
    return component_logps(
        o, cov, data.z, data.type_probability, offset, params, theory
    ).eval()


def test_outliers_are_on_by_default():
    theory = SNTheory(distributions={"x1": Normal(), "c": Normal()})
    assert isinstance(theory.outliers, Outliers)
    assert component_names(theory, NO_TYPES) == ("all", "outlier")
    listed = parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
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
    assert component_names(theory, NO_TYPES) == ("fast", "slow", "outlier")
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
    assert component_names(without, NO_TYPES) == ("all",)
    names = list(parameter_priors(theory, FlatLambdaCDM(), NO_TYPES))
    kept = [n for n in names if n not in NAMES]
    assert list(parameter_priors(without, FlatLambdaCDM(), NO_TYPES)) == kept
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
    listed = parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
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
    listed = parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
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
        parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)


def test_groups_and_summary():
    theory = with_outliers(one_theory(Linear()))
    groups = parameter_groups(theory, FlatLambdaCDM(), NO_TYPES)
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
    assert parameter_priors(rebuilt, cosmology, NO_TYPES) == parameter_priors(
        theory, cosmology, NO_TYPES
    )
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


# Contaminants. Unequal values everywhere, so that swapped ones change the likelihood.
OWN = {
    "contaminant_offset": [0.8, 1.3, 0.9],
    "contaminant_sigma": [0.5, 0.9, 0.7],
    "contaminant_scale": 2.5,
    "contaminant_x1_mu": -0.4,
    "contaminant_x1_sigma": 1.7,
    "contaminant_c_mu": 0.12,
    "contaminant_c_sigma": 0.25,
}
X1_OWN, C_OWN = (-0.4, 1.7), (0.12, 0.25)
LIMIT = 0.001
OBSERVABLES = ["m_B", "x1", "c"]
UNUSED_TYPES = "ignore:The data has type probabilities below 1"


def photometric(data: SNData, type_probability: object = None) -> SNData:
    """Add type probabilities, by default 0, NaN, 1 and values between them."""
    table = data.table.copy()
    if type_probability is None:
        type_probability = np.resize([0.0, np.nan, 1.0, 0.35, 0.8], data.n_sn)
    table["p_ia"] = type_probability
    names = list(data.observables)
    return SNData(table, names, data.covariance, type_probability="p_ia")


def with_contaminants(theory: SNTheory, **options: object) -> SNTheory:
    return theory.replace(contaminants=PolynomialContaminants(**options))


def expected_weight(
    data: SNData, scale: object = OWN["contaminant_scale"], limit: float = LIMIT
) -> np.ndarray:
    """Kessler & Scolnic (2017), Eqs. 6 and 7; zero without a type probability."""
    q = np.clip(1 - data.type_probability, limit, 1 - limit)
    return np.nan_to_num(scale * q / (1 - q + scale * q), nan=0.0)


def default_nodes(data: SNData) -> np.ndarray:
    z = data.z[np.isfinite(data.type_probability)]
    high = np.quantile(z, 0.98)
    return np.array([z.min(), (z.min() + high) / 2, high])


def offset_and_scatter(
    z: np.ndarray, nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the quadratics through OWN's three values, constant outside them."""
    z = np.clip(z, nodes[0], nodes[2])
    offset = np.polyfit(nodes, OWN["contaminant_offset"], 2)
    log_sigma = np.polyfit(nodes, np.log(OWN["contaminant_sigma"]), 2)
    return np.polyval(offset, z), np.exp(np.polyval(log_sigma, z))


def contaminant_density(
    data: SNData,
    slopes: tuple[float, float] = SLOPES,
    x1: tuple[float, float] = X1_OWN,
    c: tuple[float, float] = C_OWN,
    shape: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Per-SN log-density of linearly standardized contaminants, without weight."""
    offset, scatter = shape or offset_and_scatter(data.z, default_nodes(data))
    mean, sd = np.array([x1, c]).T
    a = np.vstack([slopes, np.eye(2)])
    out = np.empty(data.n_sn)
    for i, mu in enumerate(distmod(data)):
        cov = data.covariance[i] + a @ np.diag(sd**2) @ a.T
        cov[0, 0] += scatter[i] ** 2
        magnitude = mu + TRUTH["M_B"] + offset[i] + np.dot(slopes, mean)
        density = stats.multivariate_normal([magnitude, *mean], cov)
        out[i] = density.logpdf(data.values[i])
    return out


def log(weight: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(weight)


@pytest.mark.parametrize("scale", [0.1, 1.0, 10.0])
@pytest.mark.parametrize("limit", [0.001, 0.01])
def test_weight_formula(scale, limit):
    p = np.array([0.0, 1e-8, 0.3, 0.99, 1.0, np.nan])
    s = pt.dscalar("s")
    w = contaminant_weight(p, s, limit)
    got = w.eval({s: scale})
    q = np.clip(1 - p[:5], limit, 1 - limit)
    np.testing.assert_allclose(got[:5], scale * q / (1 - q + scale * q), rtol=1e-12)
    assert got[0] < 1 and got[4] > 0
    assert got[5] == 0
    for k, want in enumerate(q * (1 - q) / (1 - q + scale * q) ** 2):
        gradient = pytensor.grad(w[k], s).eval({s: scale})
        np.testing.assert_allclose(gradient, want, rtol=1e-10)
    assert pytensor.grad(w[5], s).eval({s: scale}) == 0


def test_weight_ignores_the_scale_of_an_sn_without_a_type_probability():
    s = pt.dvector("s")
    w = contaminant_weight(np.array([0.4, np.nan]), s, 0.01)
    scales = {s: np.array([2.0, np.nan])}
    np.testing.assert_allclose(w.eval(scales), [2 * 0.6 / (0.4 + 2 * 0.6), 0])
    gradient = pytensor.grad(w.sum(), s).eval(scales)
    assert np.isfinite(gradient[0]) and gradient[1] == 0


@pytest.mark.parametrize("limit", [0.0, 0.5, -0.1, 1.0, np.nan])
def test_limit_outside_range_raises(limit):
    with pytest.raises(ValueError, match="probability_limit.*0 and 0.5"):
        contaminant_weight(np.array([0.5]), 1.0, limit)
    with pytest.raises(ValueError, match="probability_limit.*0 and 0.5"):
        PolynomialContaminants(probability_limit=limit)


@pytest.mark.parametrize("outliers", [False, True], ids=["alone", "outliers"])
@pytest.mark.parametrize("two", [False, True], ids=["one", "two"])
def test_contaminants_match_scipy(two, outliers):
    data = photometric(correlated(make_two_populations(20, seed=2)))
    theory = with_contaminants(two_theory(True) if two else one_theory(Linear()))
    values = two_values(M_B_offset_fast=OFFSET) if two else one_values("fast")
    values |= {"c_mu": C[0]} | OWN
    f = 0.0
    if outliers:
        theory, values, f = with_outliers(theory), values | OUTLIERS, F
    w = expected_weight(data)
    x1 = {p: (TRUTH[f"x1_mu_{p}"], TRUTH[f"x1_sigma_{p}"]) for p in ("fast", "slow")}
    fast = TRUTH["fraction_fast"] if two else 1.0
    weights = [(1 - f) * (1 - w) * fast]
    densities = [scipy_term(data, 1.0, OFFSET if two else 0.0, SLOPES, x1["fast"], C)]
    names = ["fast" if two else "all"]
    if two:
        weights.append((1 - f) * (1 - w) * (1 - fast))
        densities.append(scipy_term(data, 1.0, 0.0, SLOPES, x1["slow"], C))
        names.append("slow")
    if outliers:
        weights.append(np.full(data.n_sn, f))
        densities.append(outlier_term(data) - np.log(F))
        names.append("outlier")
    # The contaminants ignore the offset of either population.
    weights.append((1 - f) * w)
    densities.append(contaminant_density(data))
    names.append("contaminant")
    np.testing.assert_allclose(sum(weights), 1.0, rtol=1e-12)
    terms = np.stack(densities, axis=1) + log(np.stack(weights, axis=1))

    model = Sazerac(data, theory, FlatLambdaCDM()).model
    np.testing.assert_allclose(
        obs_logp(model, values), special.logsumexp(terms, axis=1), rtol=1e-10
    )
    assert np.all(np.isfinite(model.compile_dlogp()(to_point(model, values))))
    assert component_names(theory, data) == tuple(names)
    values |= {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    got = logp_columns(data, theory, values)
    np.testing.assert_allclose(got, terms, rtol=1e-10)
    assert np.all(np.isneginf(got[np.isnan(data.type_probability), -1]))
    # The scatter replaces the intrinsic dispersion.
    other = logp_columns(data, theory, values | {"sigma_int": 0.4})
    np.testing.assert_array_equal(other[:, -1], got[:, -1])


def integrated_density(
    data: SNData, x1_shift: object, cuts: tuple[float, ...]
) -> np.ndarray:
    """Log-density of contaminants with any x1 shift, integrated over true x1."""
    offset, scatter = offset_and_scatter(data.z, default_nodes(data))
    (mean, sd), (c_mean, c_sd) = X1_OWN, C_OWN
    x, w = np.polynomial.legendre.leggauss(400)
    ends = [mean - 12 * sd, *cuts, mean + 12 * sd]
    u = np.concatenate(
        [(b - a) / 2 * x + (a + b) / 2 for a, b in zip(ends, ends[1:], strict=False)]
    )
    w = np.concatenate([(b - a) / 2 * w for a, b in zip(ends, ends[1:], strict=False)])
    a_c = np.array([SLOPES[1], 0.0, 1.0])
    out = np.empty(data.n_sn)
    for i, mu in enumerate(distmod(data)):
        cov = data.covariance[i] + c_sd**2 * np.outer(a_c, a_c)
        cov[0, 0] += scatter[i] ** 2
        m = mu + TRUTH["M_B"] + offset[i] + SLOPES[1] * c_mean + x1_shift(u)
        residual = data.values[i] - np.stack([m, u, np.full_like(u, c_mean)], axis=1)
        logs = stats.multivariate_normal(np.zeros(3), cov).logpdf(residual)
        out[i] = special.logsumexp(logs + stats.norm.logpdf(u, mean, sd), b=w)
    return out


@pytest.mark.parametrize("kind", ["broken", "quadratic"])
def test_shared_nonlinear_slope_matches_numerical_integral(kind):
    data = photometric(correlated(make_single_population(12, seed=5)))
    if kind == "broken":
        slope = BrokenLinear(break_point=0.2)
        params, cuts, atol = {"slope_low": -0.1, "slope_high": -0.4}, (0.2,), 1e-8
    else:
        slope = Quadratic()
        params, cuts, atol = {"slope": -0.2, "curvature": 0.05}, (), 1e-6
    theory = with_contaminants(one_theory(slope))
    values = one_values("fast") | OWN | {"c_slope": SLOPES[1]}
    values |= {f"x1_{p}": v for p, v in params.items()}
    density = integrated_density(
        data, lambda u: slope.magnitude_shift(u, **params), cuts
    )
    np.testing.assert_allclose(
        logp_columns(data, theory, values)[:, 1],
        density + log(expected_weight(data)),
        rtol=0,
        atol=atol,
    )


def test_own_slope_of_the_contaminants():
    data = photometric(correlated(make_two_populations(20, seed=3)))
    theory = with_contaminants(one_theory(Linear()), slopes={"x1": Linear()})
    names = parameter_priors(theory, FlatLambdaCDM(), data)
    assert names["contaminant_x1_slope"] == Linear().resolved_priors()["slope"]
    assert "x1_slope" in names and "contaminant_c_slope" not in names
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    own_slope = {"contaminant_x1_slope_angle": np.arctan(-0.6)}
    got = obs_logp(model, one_values("fast") | OWN | own_slope)
    w = expected_weight(data)
    x1 = (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"])
    c = (TRUTH["c_mu"], TRUTH["c_sigma"])
    terms = [
        scipy_term(data, 1.0, 0.0, SLOPES, x1, c) + np.log(1 - w),
        contaminant_density(data, slopes=(-0.6, SLOPES[1])) + log(w),
    ]
    np.testing.assert_allclose(got, special.logsumexp(terms, axis=0), rtol=1e-10)


def own_slopes_theory(shared: bool) -> SNTheory:
    """Two populations that both have their own x1 slope."""
    return SNTheory(
        distributions={"c": Normal()},
        slopes={"c": Linear()} | ({"x1": Linear()} if shared else {}),
        populations=[
            SNPopulation(name, distributions={"x1": Normal()}, slopes={"x1": Linear()})
            for name in ("fast", "slow")
        ],
        order_by="x1",
        outliers=False,
        contaminants=PolynomialContaminants(),
    )


def test_populations_with_their_own_slopes_need_one_for_the_contaminants():
    data = photometric(make_two_populations(10, seed=3))
    theory = own_slopes_theory(shared=False)
    with pytest.raises(
        ValueError, match=r"contaminants need a slope for 'x1'.*slopes="
    ):
        Sazerac(data, theory, FlatLambdaCDM())
    # Without type probabilities there is nothing to standardize.
    parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
    own = with_contaminants(theory, slopes={"x1": Linear()})
    assert (
        "contaminant_x1_slope" in Sazerac(data, own, FlatLambdaCDM()).model.named_vars
    )


def test_shared_slope_used_only_by_the_contaminants_is_a_parameter():
    data = photometric(correlated(make_two_populations(20, seed=3)))
    theory = own_slopes_theory(shared=True)
    assert "x1_slope" not in parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
    groups = parameter_groups(theory, FlatLambdaCDM(), data)
    assert groups["x1_slope"] == "x1 standardization: Linear"
    values = two_values() | OWN | {"c_slope": SLOPES[1], "x1_slope": -0.5}
    values |= {"x1_slope_fast": -0.1, "x1_slope_slow": -0.2}
    np.testing.assert_allclose(
        logp_columns(data, theory, values)[:, 2],
        contaminant_density(data, slopes=(-0.5, SLOPES[1]))
        + log(expected_weight(data)),
        rtol=1e-10,
    )


def test_mixture_form_distribution_of_the_contaminants_matches_scipy():
    data = photometric(correlated(make_two_populations(20, seed=7)))
    mixed = {"x1": Bimodal(), "c": Bimodal()}
    theory = with_contaminants(one_theory(Linear()), distributions=mixed)
    values = one_values("fast") | {k: v for k, v in OWN.items() if "_x1_" not in k}
    values |= {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    for obs in ("x1", "c"):
        w, mu, sd = gaussians(obs)[0]
        gap = gaussians(obs)[1][1] - mu
        values |= {
            f"contaminant_{obs}_{p}": v
            for p, v in (("mu", mu), ("sigma", sd), ("gap", gap))
        }
    terms = [
        np.log(wx * wc) + contaminant_density(data, x1=(mx, sx), c=(mc, sc))
        for wx, mx, sx in gaussians("x1")
        for wc, mc, sc in gaussians("c")
    ]
    np.testing.assert_allclose(
        logp_columns(data, theory, values)[:, 1],
        special.logsumexp(terms, axis=0) + log(expected_weight(data)),
        rtol=1e-10,
    )


def curves(
    contaminants: PolynomialContaminants, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate the offset and scatter at OWN."""
    params = {
        name: pt.as_tensor(np.asarray(OWN[f"contaminant_{name}"], float))
        for name in contaminants.priors_for("m_B", ("x1", "c"))
    }
    (term,) = contaminants.terms(z, ("x1", "c"), **params)
    return term.magnitude.mean.eval(), term.magnitude.sigma.eval()


def test_default_redshifts_ignore_a_sparse_high_redshift_tail():
    z = np.append(np.linspace(0.1, 1.0, 199), 2.3)
    names = PolynomialContaminants().dims(z)
    assert list(names) == ["offset", "sigma"]
    for dim, nodes in names.values():
        high = np.quantile(z, 0.98)
        assert dim == "redshift" and high < 1.0
        np.testing.assert_allclose(nodes, [0.1, (0.1 + high) / 2, high], rtol=1e-14)
    offset, scatter = curves(PolynomialContaminants(), z)
    expected = offset_and_scatter(z, np.array(nodes))
    np.testing.assert_allclose((offset, scatter), expected, rtol=1e-12)
    # Constant beyond the 98th percentile, at the last parameter's value.
    np.testing.assert_allclose(offset[z >= high], 0.9, rtol=1e-12)
    np.testing.assert_allclose(scatter[z >= high], 0.7, rtol=1e-12)
    assert np.sum(z >= high) > 1


def test_given_redshifts_set_the_curves_which_are_constant_beyond_them():
    z = np.array([0.05, 0.2, 0.3, 0.5, 0.65, 0.8, 1.7])
    contaminants = PolynomialContaminants(redshifts=(0.2, 0.5, 0.8))
    assert contaminants.redshifts == (0.2, 0.5, 0.8)
    offset, scatter = curves(contaminants, z)
    np.testing.assert_allclose(offset[[0, 1, 3, 5, 6]], [0.8, 0.8, 1.3, 0.9, 0.9])
    np.testing.assert_allclose(scatter[[0, 1, 3, 5, 6]], [0.5, 0.5, 0.9, 0.7, 0.7])
    expected = offset_and_scatter(z, np.array([0.2, 0.5, 0.8]))
    np.testing.assert_allclose((offset, scatter), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "bad", [(0.1, 0.1, 0.5), (0.5, 0.3, 0.9), (0.1, 0.5), (0.1, 0.5, np.nan)]
)
def test_bad_redshifts_raise(bad):
    with pytest.raises(ValueError, match="redshifts must be three.*ascending"):
        PolynomialContaminants(redshifts=bad)


@pytest.mark.parametrize(
    "z", [[0.1, 0.5, 0.1, 0.5], [0.3] * 199 + [0.5, 0.6]], ids=["two", "clumped"]
)
def test_too_few_distinct_redshifts_raise(z):
    base = make_single_population(len(z) + 1, 1)
    table = base.table.copy()
    # The SN without a type probability does not count.
    table["z"] = [*z, 0.9]
    data = photometric(
        SNData(table, OBSERVABLES, base.covariance), [0.5] * len(z) + [np.nan]
    )
    theory = with_contaminants(one_theory(Linear()))
    with pytest.raises(
        ValueError, match="three or more different redshifts.*redshifts="
    ):
        Sazerac(data, theory, FlatLambdaCDM())
    given = with_contaminants(theory, redshifts=(0.1, 0.3, 0.5))
    Sazerac(data, given, FlatLambdaCDM())


def test_contaminant_parameters_and_their_dimension():
    data = photometric(make_single_population(30, seed=1))
    theory = with_contaminants(one_theory(Linear()))
    listed = parameter_priors(theory, FlatLambdaCDM(), data)
    assert {k: v for k, v in listed.items() if k.startswith("contaminant")} == {
        "contaminant_offset": priors.Normal(1.0, 1.0),
        "contaminant_sigma": priors.TruncatedNormal(1.0, 0.5, 0.2, 3.0),
        "contaminant_scale": priors.Uniform(0.0, 10.0),
        "contaminant_x1_mu": priors.Normal(0.0, 1.0),
        "contaminant_x1_sigma": priors.TruncatedNormal(1.0, 1.0, 0.2, 5.0),
        "contaminant_c_mu": priors.Normal(0.0, 0.2),
        "contaminant_c_sigma": priors.TruncatedNormal(0.15, 0.15, 0.02, 1.0),
    }
    groups = parameter_groups(theory, FlatLambdaCDM(), data)
    assert {k for k, v in groups.items() if v == "Contaminants"} == set(OWN)
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    dims = {rv.name: model.named_vars_to_dims.get(rv.name) for rv in model.free_RVs}
    assert {k: v for k, v in dims.items() if v} == {
        "contaminant_offset": ("contaminant_redshift",),
        "contaminant_sigma": ("contaminant_redshift",),
    }
    np.testing.assert_allclose(
        model.coords["contaminant_redshift"], default_nodes(data), rtol=1e-14
    )
    assert model.discrete_value_vars == []
    assert model.named_vars_to_dims["obs"] == ("sn",)


def test_priors_of_the_contaminants_can_be_changed():
    x1 = Normal(priors={"mu": priors.Normal(0.5, 0.1)})
    offset = priors.Normal(1.5, 0.2)
    theory = with_contaminants(
        one_theory(Linear()), distributions={"x1": x1}, priors={"offset": offset}
    )
    listed = theory.contaminant_priors()
    assert listed["offset"] == offset
    assert listed["x1_mu"] == priors.Normal(0.5, 0.1)
    assert listed["c_mu"] == priors.Normal(0.0, 0.2)
    with pytest.raises(ValueError, match="x1_mu.*valid names"):
        PolynomialContaminants(priors={"x1_mu": offset})


@pytest.mark.parametrize("name", ["scale", "sigma"])
def test_priors_that_allow_negative_values_raise(name):
    for prior in (
        priors.HalfNormal(1.0),
        priors.HalfCauchy(1.0),
        priors.Beta(1.0, 1.0),
        priors.Uniform(0.0, 5.0),
        priors.TruncatedNormal(1.0, 1.0, 0.0, 4.0),
    ):
        PolynomialContaminants(priors={name: prior})
    for prior in (
        priors.Normal(1.0, 0.01),
        priors.Uniform(-0.1, 5.0),
        priors.TruncatedNormal(1.0, 1.0, -1.0, 4.0),
    ):
        kind = type(prior).__name__
        message = rf"'{name}'.*{kind}\(.*HalfNormal.*Uniform.*TruncatedNormal"
        with pytest.raises(ValueError, match=message):
            PolynomialContaminants(priors={name: prior})


def test_observable_without_a_contaminant_distribution_raises():
    widths = Outliers(widths={"X1": WIDTH})
    with pytest.raises(ValueError, match=r"'X1'.*spelling.*\['x1', 'c'\]") as error:
        SNTheory(
            distributions={"X1": Normal()},
            outliers=widths,
            contaminants=PolynomialContaminants(),
        )
    assert "distributions={'X1': " in str(error.value)
    theory = SNTheory(
        distributions={"X1": Normal()},
        outliers=widths,
        contaminants=PolynomialContaminants(distributions={"X1": Normal()}),
    )
    assert set(theory.contaminant_priors()) >= {"X1_mu", "X1_sigma"}
    # The default distribution of c is ignored, because the theory does not use c.
    assert "c_mu" not in theory.contaminant_priors()


def test_unused_contaminant_entries_raise_unless_default():
    def build(**options: object) -> SNTheory:
        return SNTheory(
            distributions={"x1": Normal()},
            contaminants=PolynomialContaminants(**options),
        )

    with pytest.raises(ValueError, match="distribution for.*'c'"):
        build(distributions={"c": Normal()})
    with pytest.raises(ValueError, match="slope for.*'c'"):
        build(slopes={"c": Linear()})
    with pytest.raises(ValueError, match=r"'m_B'.*'offset'"):
        build(distributions={"m_B": Normal()})
    default = PolynomialContaminants().distributions["c"]
    assert "c_mu" not in build(distributions={"c": default}).contaminant_priors()
    with pytest.raises(TypeError, match="slopes.*'x1'.*Standardization.*Normal"):
        build(slopes={"x1": Normal()})
    with pytest.raises(TypeError, match="distributions.*'x1'.*Population.*Linear"):
        build(distributions={"x1": Linear()})


@pytest.mark.parametrize("bad", [True, 0, None, PolynomialContaminants, Outliers()])
def test_contaminants_argument_is_type_checked(bad):
    with pytest.raises(TypeError, match="contaminants must be.*or False"):
        SNTheory(contaminants=bad)
    if bad is None:
        return  # unchanged, in replace()
    theory = one_theory(Linear())
    with pytest.raises(TypeError, match="contaminants must be.*or False"):
        theory.replace(contaminants=bad)
    analysis = Sazerac(NO_TYPES, theory, FlatLambdaCDM())
    with pytest.raises(TypeError, match="contaminants must be.*or False"):
        analysis.replace(contaminants=bad)


def test_warnings_for_type_probabilities_and_contaminants():
    plain = make_single_population(12, seed=1)
    typed, all_ones = photometric(plain), photometric(plain, [1.0] * 12)
    blank = photometric(plain, [np.nan] * 12)
    without = one_theory(Linear())
    declared = with_contaminants(without)

    def messages(data: SNData, theory: SNTheory) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = Sazerac(data, theory, FlatLambdaCDM()).model
        active = data is typed and theory is declared
        assert any(n.startswith("contaminant") for n in model.named_vars) == active
        assert "contaminant_redshift" not in model.coords or active
        assert ("contaminant" in component_names(theory, data)) == active
        return [str(w.message) for w in caught if w.category is UserWarning]

    (unused,) = messages(typed, without)
    assert "does not use" in unused and "contaminants=" in unused
    for data in (plain, blank):
        (idle,) = messages(data, declared)
        assert "no type probabilities" in idle
        assert messages(data, without) == []
    assert messages(typed, declared) == []
    assert messages(all_ones, declared) == messages(all_ones, without) == []


def test_replace_data_moves_between_samples():
    plain = make_single_population(12, seed=1)
    spectroscopic, typed = photometric(plain, [1.0] * 12), photometric(plain)
    theory = with_contaminants(with_outliers(one_theory(Linear())))
    first = Sazerac(typed, theory, FlatLambdaCDM())
    second = first.replace(data=spectroscopic)
    third = second.replace(data=typed)
    assert first.theory is second.theory is third.theory
    assert set(OWN) <= set(first.model.named_vars)
    assert not set(OWN) & set(second.model.named_vars)
    assert list(third.model.named_vars) == list(first.model.named_vars)

    text = first.summary()
    assert all(name in text for name in OWN)
    assert "mixture components: all, outlier, contaminant" in text
    assert "contaminants in this model: active, 9 supernovae" in text
    nodes = ", ".join(f"{z:.4g}" for z in default_nodes(typed))
    assert f"contaminant_redshift: {nodes}" in text
    text = second.summary()
    assert "contaminant_" not in text
    assert "contaminants: PolynomialContaminants" in text
    assert "contaminants in this model: inactive, every type probability is 1" in text
    values = one_values("fast", **OUTLIERS)
    plain_theory = theory.replace(contaminants=False)
    reference = Sazerac(plain, plain_theory, FlatLambdaCDM())
    np.testing.assert_array_equal(
        obs_logp(second.model, values), obs_logp(reference.model, values)
    )
    assert "contaminants in this model: none declared" in reference.summary()
    assert "contaminants: none" in reference.theory.summary().splitlines()


def test_replace_keeps_and_removes_the_contaminants():
    custom = PolynomialContaminants(probability_limit=0.01)
    theory = one_theory(Linear()).replace(contaminants=custom)
    assert theory.replace(magnitude="mag").contaminants is custom
    assert theory.replace(contaminants=False).contaminants is False
    analysis = Sazerac(photometric(NO_TYPES), theory, FlatLambdaCDM())
    assert analysis.replace(name="other").theory.contaminants is custom
    with pytest.warns(UserWarning, match="does not use"):
        removed = analysis.replace(contaminants=False)
    assert not set(OWN) & set(removed.model.named_vars)


def test_probability_limit_enters_the_likelihood():
    data = photometric(correlated(make_two_populations(10, seed=1)))
    theory = with_contaminants(one_theory(Linear()), probability_limit=0.02)
    values = one_values("fast") | OWN | {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    np.testing.assert_allclose(
        logp_columns(data, theory, values)[:, 1],
        contaminant_density(data) + log(expected_weight(data, limit=0.02)),
        rtol=1e-10,
    )


NODES = (0.0, 0.3, 0.6, 0.9, 1.3)


class PiecewiseContaminants(Contaminants):
    """Offsets linear between five redshifts and S that varies with redshift.

    Every number of the second term, which is not standardized, depends on redshift.
    """

    params = {
        "offset": priors.Normal(1.0, 1.0),
        "sigma": priors.TruncatedNormal(0.7, 0.3, 0.2, 3.0),
        "share": priors.Beta(4.0, 4.0),
        "x1": priors.Normal(0.0, 1.0),
        "c": priors.Normal(0.0, 0.2),
        "scale": priors.HalfNormal(2.0),
        "scale_slope": priors.Normal(0.0, 0.3),
    }

    def dims(self, z):
        return {"offset": ("node", NODES)}

    def terms(self, z, observables, **params):
        basis = np.stack([np.interp(z, NODES, row) for row in np.eye(5)], axis=1)
        offset = pt.dot(basis, params["offset"])
        sigma, share = params["sigma"], params["share"] / (1 + z)
        center, width = {"x1": params["x1"], "c": params["c"]}, {"x1": 1.2, "c": 0.2}
        first = {obs: GaussianForm(center[obs], width[obs]) for obs in observables}
        second = {
            obs: GaussianForm(center[obs] * z, width[obs] * pt.exp(z / 3))
            for obs in observables
        }
        return [
            ContaminantTerm(share, GaussianForm(offset, sigma), first, True),
            ContaminantTerm(
                1 - share,
                GaussianForm(offset + z, sigma * pt.sqrt(1 + z)),
                second,
                False,
            ),
        ]

    def scale(self, z, **params):
        return params["scale"] * pt.exp(params["scale_slope"] * z)


PIECEWISE = {
    "contaminant_offset": [0.5, 1.4, 0.7, 1.1, 0.2],
    "contaminant_sigma": 0.6,
    "contaminant_share": 0.55,
    "contaminant_x1": -0.8,
    "contaminant_c": 0.15,
    "contaminant_scale": 1.8,
    "contaminant_scale_slope": 0.7,
}


def piecewise_terms(data: SNData) -> list[tuple[np.ndarray, tuple]]:
    """(weight, arguments of the density) of each term at PIECEWISE, from NumPy."""
    z = data.z
    p = {k.removeprefix("contaminant_"): v for k, v in PIECEWISE.items()}
    offset = np.interp(z, NODES, p["offset"])
    share = p["share"] / (1 + z)
    one = np.ones(data.n_sn)
    return [
        (
            share,
            (SLOPES, offset, 0.6 * one, -0.8 * one, 1.2 * one, 0.15 * one, 0.2 * one),
        ),
        (
            1 - share,
            (
                (0.0, 0.0),
                offset + z,
                0.6 * np.sqrt(1 + z),
                -0.8 * z,
                1.2 * np.exp(z / 3),
                0.15 * z,
                0.2 * np.exp(z / 3),
            ),
        ),
    ]


def test_new_contaminant_model_needs_no_builder_change():
    data = photometric(correlated(make_two_populations(20, seed=9)))
    theory = with_outliers(one_theory(Linear())).replace(
        contaminants=PiecewiseContaminants()
    )
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    assert model.coords["contaminant_node"] == NODES
    assert model.named_vars_to_dims["contaminant_offset"] == ("contaminant_node",)

    terms = []
    for weight, (slopes, offset, scatter, x, sx, c, sc) in piecewise_terms(data):
        per_sn = [
            contaminant_density(
                data, slopes, (x[i], sx[i]), (c[i], sc[i]), (offset, scatter)
            )[i]
            for i in range(data.n_sn)
        ]
        terms.append(np.log(weight) + per_sn)
    w = expected_weight(data, 1.8 * np.exp(0.7 * data.z))
    x1 = (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"])
    c = (TRUTH["c_mu"], TRUTH["c_sigma"])
    columns = [
        scipy_term(data, 1 - F, 0.0, SLOPES, x1, c) + np.log(1 - w),
        outlier_term(data),
        special.logsumexp(terms, axis=0) + log((1 - F) * w),
    ]
    values = one_values("fast", **OUTLIERS, **PIECEWISE)
    np.testing.assert_allclose(
        obs_logp(model, values), special.logsumexp(columns, axis=0), rtol=1e-10
    )
    assert np.all(np.isfinite(model.compile_dlogp()(to_point(model, values))))
    with model:
        prior = pm.sample_prior_predictive(draws=20, random_seed=1)
    assert np.isfinite(prior.prior_predictive["obs"]).all()
    assert prior.prior["contaminant_offset"].shape == (1, 20, 5)


@pytest.mark.parametrize("slope", [BrokenLinear(break_point=0.1), Quadratic()])
def test_per_sn_distributions_work_with_nonlinear_slopes(slope):
    """One SN at a time, a per-SN mean and width equal a model with that constant."""

    class PerSN(PiecewiseContaminants, abstract=True):
        def terms(self, z, observables, **params):
            _, second = super().terms(z, observables, **params)
            return [second._replace(weight=1.0, standardized=True)]

    data = photometric(correlated(make_two_populations(6, seed=9)), 0.4)
    theory = one_theory(slope).replace(contaminants=PerSN())
    params = {"slope_low": -0.1, "slope_high": -0.4, "slope": -0.2, "curvature": 0.05}
    params = {p: params[p] for p in slope.resolved_priors()}
    values = one_values("fast") | PIECEWISE | {"c_slope": SLOPES[1]}
    values |= {f"x1_{p}": v for p, v in params.items()}
    got = logp_columns(data, theory, values)[:, 1]
    _, (_, (_, offset, scatter, x, sx, c, sc)) = piecewise_terms(data)
    w = expected_weight(data, 1.8 * np.exp(0.7 * data.z))
    for i in range(data.n_sn):
        u = np.sort(np.append(np.linspace(-12, 12, 40_001) * sx[i] + x[i], 0.1))
        a_c = np.array([SLOPES[1], 0.0, 1.0])
        cov = data.covariance[i] + sc[i] ** 2 * np.outer(a_c, a_c)
        cov[0, 0] += scatter[i] ** 2
        m = distmod(data)[i] + TRUTH["M_B"] + offset[i] + SLOPES[1] * c[i]
        m = m + slope.magnitude_shift(u, **params)
        residual = data.values[i] - np.stack([m, u, np.full_like(u, c[i])], axis=1)
        density = stats.multivariate_normal(np.zeros(3), cov).pdf(residual)
        integral = np.trapezoid(density * stats.norm.pdf(u, x[i], sx[i]), u)
        assert got[i] == pytest.approx(np.log(integral * w[i]), abs=1e-6)


class Unphysical(PiecewiseContaminants):
    """Gives NaN for every quantity above a redshift of 1."""

    def terms(self, z, observables, **params):
        first, second = super().terms(z, observables, **params)
        bad = pt.switch(z > 1.0, np.nan, 1.0)
        magnitude = GaussianForm(
            first.magnitude.mean * bad, first.magnitude.sigma * bad
        )
        return [first._replace(magnitude=magnitude), second]

    def scale(self, z, **params):
        return super().scale(z, **params) * pt.switch(z > 1.0, np.nan, 1.0)


@pytest.mark.parametrize("contaminants", [PolynomialContaminants(), Unphysical()])
def test_sn_without_a_type_probability_adds_no_nan(contaminants):
    base = correlated(make_two_populations(8, seed=3))
    table = base.table.copy()
    table["z"][:4] = [1.1, 1.2, 1.3, 2.5]
    table["z"][4:] = [0.1, 0.4, 0.6, 0.9]
    masked = np.ma.masked_array([0.0] * 3 + [np.nan, 0.0, 1.0, 0.5, 0.9])
    masked[:3] = np.ma.masked
    data = photometric(SNData(table, OBSERVABLES, base.covariance), masked)
    theory = with_outliers(one_theory(Linear())).replace(contaminants=contaminants)
    model = Sazerac(data, theory, LambdaCDM()).model
    gradient = model.compile_dlogp()
    values = one_values("fast", Ok0=0.0, **OUTLIERS) | PIECEWISE
    if isinstance(contaminants, PolynomialContaminants):
        values |= OWN
    got = obs_logp(model, values)
    assert np.all(np.isfinite(got))
    assert np.all(np.isfinite(gradient(to_point(model, values))))
    # Those SNe have the likelihood of a model without contaminants.
    alone = Sazerac(
        base.__class__(table, OBSERVABLES, base.covariance),
        theory.replace(contaminants=False),
        LambdaCDM(),
    ).model
    np.testing.assert_allclose(got[:4], obs_logp(alone, values)[:4], rtol=1e-12)
    impossible = values | {"Om0": 0.1, "Ok0": -1.1}
    assert np.all(np.isneginf(obs_logp(model, impossible)))
    assert np.all(np.isfinite(gradient(to_point(model, impossible))))


def test_nan_distances_stay_visible_with_contaminants():
    snapshot = components._snapshot_registry()
    try:

        class NaNDistancesWithContaminants(FlatLambdaCDM):
            def distmod(self, z, **params):
                return super().distmod(z, **params) * np.nan

        data = photometric(make_single_population(10, seed=0))
        theory = with_contaminants(with_outliers(one_theory(Linear())))
        model = Sazerac(data, theory, NaNDistancesWithContaminants()).model
        values = one_values("fast", **OUTLIERS, **OWN)
        assert np.all(np.isnan(obs_logp(model, values)))
    finally:
        components._restore_registry(snapshot)


def test_sn_far_from_the_contaminants_is_finite():
    base = make_two_populations(6, seed=4)
    table = base.table.copy()
    table["m_B"][:2] += [60.0, -60.0]
    data = photometric(SNData(table, OBSERVABLES, base.covariance), 0.5)
    model = Sazerac(
        data, with_contaminants(one_theory(Linear())), FlatLambdaCDM()
    ).model
    values = one_values("fast") | OWN
    got = obs_logp(model, values)
    assert np.all(np.isfinite(got)) and np.all(got[:2] < -100)
    assert np.all(np.isfinite(model.compile_dlogp()(to_point(model, values))))


def draw_probabilities(
    data: SNData, i: int, edges: np.ndarray, piecewise: bool
) -> np.ndarray:
    """Probability that a draw of SN i's magnitude is below each edge."""
    noise = data.covariance[i, 0, 0]
    center = distmod(data)[i] + TRUTH["M_B"]
    scale = 1.8 * np.exp(0.7 * data.z) if piecewise else OWN["contaminant_scale"]
    w = expected_weight(data, scale)[i]
    x1 = (TRUTH["x1_mu_fast"], TRUTH["x1_sigma_fast"])
    parts = [
        (F, 0.0, OUTLIERS["outlier_sigma"], (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        ((1 - F) * (1 - w), 0.0, TRUTH["sigma_int"], SLOPES, x1, C),
    ]
    if piecewise:
        for weight, (slopes, offset, scatter, x, sx, c, sc) in piecewise_terms(data):
            shape = (offset[i], scatter[i], slopes, (x[i], sx[i]), (c[i], sc[i]))
            parts.append(((1 - F) * w * weight[i], *shape))
    else:
        offset, scatter = offset_and_scatter(data.z, default_nodes(data))
        shape = (offset[i], scatter[i], (-0.7, SLOPES[1]), X1_OWN, C_OWN)
        parts.append(((1 - F) * w, *shape))
    out = np.zeros(len(edges))
    for weight, offset, scatter, slopes, x1, c in parts:
        mean = center + offset + slopes[0] * x1[0] + slopes[1] * c[0]
        variance = (
            noise + scatter**2 + (slopes[0] * x1[1]) ** 2 + (slopes[1] * c[1]) ** 2
        )
        out += weight * stats.norm.cdf(edges, mean, np.sqrt(variance))
    return out


@pytest.mark.parametrize("piecewise", [False, True], ids=["polynomial", "piecewise"])
def test_draws_match_likelihood_for_different_type_probabilities(piecewise):
    # Each of six SNe is repeated, so that one call draws many values.
    base = correlated(make_two_populations(6, seed=3))
    repeats, n_draws = 2_000, 50
    index = np.repeat(np.arange(6), repeats)
    table = base.table[index]
    table["z"] = np.array([0.1, 0.3, 0.5, 0.8, 1.0, 1.2])[index]
    data = photometric(
        SNData(table, OBSERVABLES, base.covariance[index]),
        np.array([0.0, 0.4, 0.9, np.nan, 1.0, 0.05])[index],
    )
    theory = with_outliers(one_theory(Linear()))
    if piecewise:
        theory = theory.replace(contaminants=PiecewiseContaminants())
        values = one_values("fast", c_mu=C[0], **OUTLIERS, **PIECEWISE)
    else:
        theory = with_contaminants(theory, slopes={"x1": Linear()})
        values = one_values("fast", c_mu=C[0], **OUTLIERS, **OWN)
        values["contaminant_x1_slope_angle"] = np.arctan(-0.7)
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    fixed = {rv.name: np.asarray(values[rv.name]) for rv in model.free_RVs}
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=n_draws, random_seed=7)
    n = repeats * n_draws
    for sn in range(6):
        i = sn * repeats
        edges = distmod(data)[i] + TRUTH["M_B"] + np.arange(-1.5, 4.0, 0.5)
        expected = draw_probabilities(data, i, edges, piecewise)
        below = (draws[:, index == sn].reshape(-1, 1) < edges).mean(axis=0)
        error = np.sqrt(expected * (1 - expected) / n)
        assert np.all(np.abs(below - expected) < 5 * error + 1e-12), sn


def test_draws_accept_one_parameter_value_per_draw():
    data = photometric(make_two_populations(10, seed=3), 0.0)
    theory = with_contaminants(one_theory(Linear()))
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    values = one_values("fast") | OWN | {"contaminant_scale": 9.9}
    values |= {"x1_slope": SLOPES[0], "c_slope": SLOPES[1]}
    # The second value moves every contaminant, which is nearly every SN, by 50 mag.
    values["contaminant_offset"] = [[[0.0] * 3], [[50.0] * 3]]
    names = [n for n in parameter_priors(theory, FlatLambdaCDM(), data)]
    names = [n for n in names if n not in ("M_B", "Om0")]
    draws = model["obs"].owner.op.rng_fn(
        np.random.default_rng(1),
        distmod(data) + values["M_B"],
        *(np.atleast_1d(values[n]) for n in names),
        data.values[:, 1:],
        (2, 10),
    )
    assert draws.shape == (2, 10)
    assert np.median(draws[1] - draws[0]) == pytest.approx(50.0, abs=5.0)


def test_numba_draws_with_contaminants_defined_in_function():
    snapshot = components._snapshot_registry()
    try:

        class LocalContaminants(PiecewiseContaminants):
            pass

        theory = one_theory(Linear()).replace(contaminants=LocalContaminants())
        data = photometric(make_single_population(20, 1))
        model = Sazerac(data, theory, FlatLambdaCDM()).model
        with pytensor.config.change_flags(mode="NUMBA"):
            draws = pm.draw(model["obs"], draws=3, random_seed=1)
        assert draws.shape == (3, 20) and np.isfinite(draws).all()
    finally:
        components._restore_registry(snapshot)


class Broken(PiecewiseContaminants, abstract=True):
    """Returns its first term with the given changes."""

    def __init__(self, **changes):
        super().__init__()
        self.changes = changes

    def terms(self, z, observables, **params):
        first = super().terms(z, observables, **params)[0]
        return [first._replace(**{"weight": 1.0} | self.changes)]


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"weight": 0.9}, "weights.*sum to 1"),
        ({"observables": {"x1": GaussianForm(0.0, 1.0)}}, r"\['x1'\].*\['x1', 'c'\]"),
        ({"magnitude": GaussianForm(np.zeros(3), 1.0)}, "one value per SN"),
        ({"magnitude": GaussianForm(np.zeros((9, 1)), 1.0)}, "one value per SN"),
    ],
)
def test_terms_of_a_user_component_are_checked(changes, match):
    data = photometric(make_single_population(11, 1))
    theory = one_theory(Linear()).replace(contaminants=Broken(**changes))
    with pytest.raises(ValueError, match=match):
        Sazerac(data, theory, FlatLambdaCDM())


class NoScale(PiecewiseContaminants, abstract=True):
    """Declares no ``scale``, neither as a parameter nor as a method."""

    params = {k: v for k, v in PiecewiseContaminants.params.items() if k != "scale"}
    scale = Contaminants.scale


class WrongScale(PiecewiseContaminants, abstract=True):
    def scale(self, z, **params):
        return params["scale"] * np.ones(3)


@pytest.mark.parametrize(
    ("contaminants", "match"),
    [
        (NoScale(), r"NoScale.*'scale'.*params.*scale\(\)"),
        (WrongScale(), "one value per SN"),
    ],
)
def test_missing_or_misshapen_scale_raises_at_build(contaminants, match):
    theory = one_theory(Linear()).replace(contaminants=contaminants)
    data = photometric(make_single_population(11, 1))
    with pytest.raises(ValueError, match=match):
        Sazerac(data, theory, FlatLambdaCDM())


def test_length_one_works_like_a_scalar():
    """One value of a vector parameter, taken as a slice, applies to every SN."""

    class Sliced(PiecewiseContaminants, abstract=True):
        def __init__(self, pick):
            super().__init__()
            self.pick = pick

        def terms(self, z, observables, **params):
            first = super().terms(z, observables, **params)[0]
            form = GaussianForm(
                self.pick(params["offset"]), self.pick(params["offset"]) + 0.2
            )
            return [first._replace(weight=np.ones(1), magnitude=form)]

        def scale(self, z, **params):
            return self.pick(params["offset"])

    data = photometric(correlated(make_two_populations(20, seed=9)))
    values = one_values("fast", **PIECEWISE)
    results = []
    for pick in (lambda v: v[0], lambda v: v[:1]):
        theory = one_theory(Linear()).replace(contaminants=Sliced(pick))
        model = Sazerac(data, theory, FlatLambdaCDM()).model
        point = to_point(model, values)
        gradient = model.compile_dlogp()(point)
        results.append(np.concatenate([obs_logp(model, values), gradient]))
        assert np.isfinite(pm.draw(model["obs"], random_seed=1)).all()
    assert np.isfinite(results[0]).all()
    np.testing.assert_allclose(results[1], results[0], rtol=1e-10)


@pytest.mark.parametrize("pick", [lambda v: v[:3], lambda v: v[v > 0]])
def test_length_that_is_wrong_or_unknown_raises_at_build(pick):
    class Whole(PiecewiseContaminants, abstract=True):
        def scale(self, z, **params):
            return pick(params["offset"])

    theory = one_theory(Linear()).replace(contaminants=Whole())
    data = photometric(make_single_population(11, 1))
    with pytest.raises(ValueError, match="one value per SN"):
        Sazerac(data, theory, FlatLambdaCDM())


def test_values_picked_from_a_vector_by_redshift_bin():
    """Indexing a vector parameter gives one value per SN."""

    class Binned(PiecewiseContaminants, abstract=True):
        def terms(self, z, observables, **params):
            first = super().terms(z, observables, **params)[0]
            offset = params["offset"][np.digitize(z, NODES[1:-1])]
            form = GaussianForm(offset, params["sigma"])
            return [first._replace(weight=1.0, magnitude=form)]

    data = photometric(make_single_population(11, 1))
    theory = one_theory(Linear()).replace(contaminants=Binned())
    model = Sazerac(data, theory, FlatLambdaCDM()).model
    assert np.isfinite(pm.draw(model["obs"], random_seed=1)).all()
    assert np.isfinite(model.compile_logp()(model.initial_point()))


def test_user_component_gives_its_own_slopes():
    class OwnSlopes(PiecewiseContaminants, abstract=True):
        slopes = {"x1": Linear()}

    data = photometric(make_two_populations(10, seed=3))
    theory = own_slopes_theory(shared=False)
    missing = theory.replace(contaminants=PiecewiseContaminants())
    with pytest.raises(ValueError, match=r"PiecewiseContaminants.*class attribute"):
        Sazerac(data, missing, FlatLambdaCDM())
    model = Sazerac(data, theory.replace(contaminants=OwnSlopes()), FlatLambdaCDM())
    assert "contaminant_x1_slope" in model.model.named_vars


def test_dimension_of_an_unknown_parameter_raises():
    class Misspelled(PiecewiseContaminants, abstract=True):
        def dims(self, z):
            return {"offsets": ("node", NODES)}

    theory = one_theory(Linear()).replace(contaminants=Misspelled())
    with pytest.raises(ValueError, match="'offsets'.*not parameters"):
        Sazerac(photometric(NO_TYPES), theory, FlatLambdaCDM())


def test_parameter_name_clash_with_contaminants_raises():
    theory = SNTheory(
        distributions={"contaminant": Normal()},
        outliers=False,
        contaminants=PolynomialContaminants(distributions={"contaminant": Normal()}),
    )
    table = NO_TYPES.table
    table["contaminant"] = table["x1"]
    base = SNData(table, ["m_B", "contaminant"], NO_TYPES.covariance[:, :2, :2])
    with pytest.raises(ValueError, match=r"'contaminant_sigma'.*Normal.*contaminants"):
        parameter_priors(theory, FlatLambdaCDM(), photometric(base))


def test_two_broken_slopes_warn_for_the_contaminants_too():
    data = photometric(make_single_population(6, 1))
    broken = {"x1": BrokenLinear(break_point=0.0), "c": BrokenLinear(break_point=0.0)}
    theory = with_contaminants(one_theory(Linear()), slopes=broken)
    with pytest.warns(PerformanceWarning, match=r"\(c\).*\(x1\) in the contaminants"):
        Sazerac(data, theory, FlatLambdaCDM())
    assert "x1 standardization [contaminant]" in theory.summary()


CUSTOM = {
    "redshifts": (0.1, 0.4, 0.9),
    "probability_limit": 0.005,
    "slopes": {"x1": BrokenLinear(break_point=0.3)},
    "distributions": {"x1": Normal(priors={"mu": priors.Normal(0.5, 0.3)})},
    "priors": {"scale": priors.HalfNormal(2.0), "offset": priors.Normal(2.0, 0.5)},
}


@pytest.mark.parametrize(
    "contaminants",
    [
        False,
        PolynomialContaminants(),
        PolynomialContaminants(**CUSTOM),
        PiecewiseContaminants(
            priors={"scale": priors.Uniform(0.0, 3.0)}, probability_limit=0.02
        ),
    ],
    ids=["none", "default", "custom", "user"],
)
def test_contaminants_spec_round_trip(contaminants):
    theory = one_theory(Linear()).replace(contaminants=contaminants)
    spec = json.loads(json.dumps(model_to_spec(theory, FlatLambdaCDM())))
    rebuilt, cosmology = model_from_spec(spec)
    assert model_to_spec(rebuilt, cosmology) == spec
    data = photometric(make_single_population(12, 1))
    if contaminants is False:
        assert spec["theory"]["contaminants"] is False
        assert rebuilt.contaminants is False
        return
    written = spec["theory"]["contaminants"]
    assert written["probability_limit"] == contaminants.probability_limit
    assert rebuilt.contaminants.probability_limit == contaminants.probability_limit
    assert parameter_priors(rebuilt, cosmology, data) == parameter_priors(
        theory, cosmology, data
    )
    if isinstance(contaminants, PiecewiseContaminants):
        assert written["type"] == "test_contaminants:PiecewiseContaminants"
        return
    # Every prior in use is written, so a changed default cannot change the model.
    assert list(written["distributions"]) == ["x1", "c"]
    if contaminants.redshifts is None:
        assert written["redshifts"] is None and rebuilt.contaminants.redshifts is None
    else:
        assert rebuilt.contaminants.redshifts == CUSTOM["redshifts"]
        slope = rebuilt.contaminants.slopes["x1"]
        assert slope.settings() == {"break_point": 0.3}


def test_theory_with_contaminants_rebuilt_from_its_spec_can_drop_populations():
    theory = SNTheory(
        distributions={"c": Normal()},
        slopes={"c": Linear()},
        populations=two_theory().populations,
        order_by="x1",
        contaminants=PolynomialContaminants(),
    )
    rebuilt = SNTheory.from_spec(json.loads(json.dumps(theory.to_spec())))
    one = rebuilt.replace(populations=())
    assert "x1_mu" not in one.contaminant_priors()
    assert one.to_spec() == theory.replace(populations=()).to_spec()


@pytest.mark.parametrize("key", ["slopes", "distributions"])
def test_malformed_contaminants_spec_raises(key):
    spec = with_contaminants(one_theory(Linear())).to_spec()
    with pytest.raises(ValueError, match="'contaminants' in theory spec"):
        SNTheory.from_spec(spec | {"contaminants": True})
    spec["contaminants"][key] = [1.0]
    with pytest.raises(ValueError, match=key):
        SNTheory.from_spec(spec)


def test_synthetic_photometric_sample():
    data, is_contaminant = make_photometric(1_000, seed=6)
    p = data.type_probability
    assert is_contaminant.sum() == 80
    assert np.isnan(p).sum() == 150 and not np.any(is_contaminant & np.isnan(p))
    sure = (p == 0) | (p == 1)
    assert sure.sum() == 765
    assert np.sum(is_contaminant & (p == 1)) == 1
    assert np.sum(~is_contaminant & (p == 0)) == 1


def expected_contaminants(analysis: Sazerac, idata: object, n: int = 100) -> float:
    """Posterior mean of the number of contaminants, from membership probabilities."""
    data, theory = analysis.data, analysis.theory
    stacked = idata.posterior.dataset.stack(sample=("chain", "draw"))
    names = [k for k in parameter_priors(theory, analysis.cosmology, data)]
    params = {
        k: pt.tensor(k, dtype="float64", shape=(None,) * (stacked[k].ndim - 1))
        for k in names
    }
    offset = analysis.cosmology.distmod(data.z, Om0=params["Om0"]) + params["M_B"]
    terms = component_logps(
        pt.as_tensor(data.values),
        data.covariance,
        data.z,
        data.type_probability,
        offset,
        params,
        theory,
    )
    share = pt.exp(terms[:, -1] - pt.logsumexp(terms, axis=1)).sum()
    count = pytensor.function(list(params.values()), share)
    chosen = np.linspace(0, stacked.sizes["sample"] - 1, n).astype(int)
    return float(
        np.mean(
            [
                count(*(stacked[k].isel(sample=s).values.astype(float) for k in names))
                for s in chosen
            ]
        )
    )


@pytest.mark.slow
@pytest.mark.filterwarnings(UNUSED_TYPES)
def test_recovers_contaminants():
    data, is_contaminant = make_photometric(1_000, seed=6)
    theory = with_contaminants(with_outliers(one_theory(Linear())))
    analysis = Sazerac(data, theory, FlatLambdaCDM())
    fits = {}
    for with_them, fitted in (
        (True, analysis),
        (False, analysis.replace(contaminants=False)),
    ):
        fits[with_them] = fitted.sample(
            draws=1_000, tune=1_000, chains=4, random_seed=1
        )
        report = check_convergence(fits[with_them])
        assert report.ok, report
    idata = fits[True]
    truth = {k: ONE_TRUTH[k] for k in ("Om0", "M_B")}
    truth |= {"outlier_fraction": 0.01, "contaminant_scale": 2.0}
    for name, true in truth.items():
        draws = idata.posterior[name]
        assert abs(float(draws.mean()) - true) < 4 * float(draws.std()), name
    # The simulated offset and scatter are constant, so every redshift has one truth.
    for key in ("offset", "sigma", "x1_mu", "x1_sigma", "c_mu", "c_sigma"):
        draws = idata.posterior[f"contaminant_{key}"]
        mean, sd = draws.mean(("chain", "draw")), draws.std(("chain", "draw"))
        assert mean.size == (3 if key in ("offset", "sigma") else 1)
        assert np.all(np.abs(mean - CONTAMINANT_TRUTH[key]) < 4 * sd), key
    count = expected_contaminants(analysis, idata)
    assert count == pytest.approx(is_contaminant.sum(), rel=0.2)

    def bias(with_them: bool, name: str) -> float:
        mean = float(fits[with_them].posterior[name].mean())
        return abs(mean - ONE_TRUTH[name])

    assert any(bias(False, name) > bias(True, name) for name in ("M_B", "Om0"))
