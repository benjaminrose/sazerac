"""Tests for the model builder, marginal likelihood, diagnostics and Sazerac."""

import inspect
import json
from collections.abc import Mapping

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import pytest
from arviz_base import from_dict
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from astropy.cosmology import Planck18
from astropy.table import Table
from scipy import integrate, stats
from synthetic import NO_TYPES, TRUTH, make_single_population, measurement_covariance

from sazerac import (
    Fixed,
    FlatLambdaCDM,
    Flatw0waCDM,
    FlatwCDM,
    LambdaCDM,
    Sazerac,
    SNData,
    SNTheory,
    components,
    priors,
)
from sazerac.builder import parameter_priors
from sazerac.diagnostics import (
    ConvergenceReport,
    ConvergenceWarning,
    check_convergence,
)
from sazerac.populations import GaussianForm, Normal, Population
from sazerac.spec import model_from_spec, model_to_spec
from sazerac.standardizations import (
    BrokenLinear,
    Linear,
    Quadratic,
    Standardization,
)

S_LO, S_HI = -0.1, -0.25


class UserQuadratic(Standardization):
    """A user nonlinear shift relying on the default ``kinks`` (none)."""

    params = dict(Quadratic.params)

    def magnitude_shift(self, true_value, **params):
        return params["slope"] * true_value + params["curvature"] * true_value**2

    def marginal_form(self, **params):
        return None


def tripp(**options):
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        **options,
    )


def broken_theory(break_point: float | None) -> SNTheory:
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": BrokenLinear(break_point=break_point), "c": Linear()},
        outliers=False,
    )


def free_values(**overrides: float) -> dict[str, float]:
    """Untransformed free-variable values at TRUTH, with slopes given as angles."""
    values = {k: v for k, v in TRUTH.items() if not k.endswith("_slope")}
    values["x1_slope_angle"] = np.arctan(TRUTH["x1_slope"])
    values["c_slope_angle"] = np.arctan(TRUTH["c_slope"])
    values.update(overrides)
    return values


def broken_values(**extra: float) -> dict[str, float]:
    values = free_values(
        x1_slope_low_angle=np.arctan(S_LO), x1_slope_high_angle=np.arctan(S_HI)
    )
    del values["x1_slope_angle"]
    values.update(extra)
    return values


def to_point(model: pm.Model, values: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Map untransformed free-variable values to the model's value-variable point."""
    point = {}
    for rv in model.free_RVs:
        value_var = model.rvs_to_values[rv]
        transform = model.rvs_to_transforms.get(rv)
        x = np.asarray(values[rv.name], dtype=float)
        if transform is not None:
            x = transform.forward(pt.as_tensor(x), *rv.owner.inputs).eval()
        point[value_var.name] = x
    return point


def obs_logp(model: pm.Model, values: Mapping[str, float]) -> np.ndarray:
    """Per-SN log-likelihood of ``obs`` at the given free-variable values."""
    fn = model.compile_fn(
        model.logp(vars=[model["obs"]], sum=False)[0],
        inputs=model.value_vars,
        on_unused_input="ignore",
    )
    return np.asarray(fn(to_point(model, values)))


def linear_reference(data: SNData) -> np.ndarray:
    """Per-SN scipy log-density of the all-linear marginal at TRUTH."""
    t = TRUTH
    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=t["Om0"]).distmod(data.z).value
    s = np.array([t["x1_slope"], t["c_slope"]])
    pop_mu = np.array([t["x1_mu"], t["c_mu"]])
    pop_var = np.array([t["x1_sigma"], t["c_sigma"]]) ** 2
    a = np.vstack([s, np.eye(2)])
    s_pop = a @ np.diag(pop_var) @ a.T
    s_pop[0, 0] += t["sigma_int"] ** 2
    out = []
    for i in range(data.n_sn):
        mean = np.concatenate([[mu[i] + t["M_B"] + s @ pop_mu], pop_mu])
        cov = data.covariance[i] + s_pop
        out.append(stats.multivariate_normal(mean, cov).logpdf(data.values[i]))
    return np.array(out)


def broken_reference(data: SNData, b: float) -> np.ndarray:
    """Per-SN log of a quad integral over u_x1 with c marginalized analytically."""
    t = TRUTH
    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=t["Om0"]).distmod(data.z).value
    shift = BrokenLinear(break_point=b)
    a_c = np.array([t["c_slope"], 0.0, 1.0])
    sigma_r_pop = t["c_sigma"] ** 2 * np.outer(a_c, a_c)
    sigma_r_pop[0, 0] += t["sigma_int"] ** 2
    out = []
    for i in range(data.n_sn):
        cov = data.covariance[i] + sigma_r_pop
        o = data.values[i]

        def integrand(
            u: float, i: int = i, cov: np.ndarray = cov, o: np.ndarray = o
        ) -> float:
            m = mu[i] + t["M_B"] + t["c_slope"] * t["c_mu"]
            m += shift.magnitude_shift(u, slope_low=S_LO, slope_high=S_HI)
            mean = np.array([m, u, t["c_mu"]])
            return float(
                stats.multivariate_normal(mean, cov).pdf(o)
                * stats.norm(t["x1_mu"], t["x1_sigma"]).pdf(u)
            )

        lo, hi = o[1] - 3.0, o[1] + 3.0
        points = [p for p in (b,) if lo < p < hi]
        val, _ = integrate.quad(
            integrand, lo, hi, points=points, epsabs=0.0, epsrel=1e-12, limit=500
        )
        out.append(np.log(val))
    return np.array(out)


def test_missing_observable_raises():
    data = make_single_population(20, seed=0)
    theory = SNTheory(
        distributions={"X1": Normal()}, slopes={"X1": Linear()}, outliers=False
    )
    with pytest.raises(ValueError, match="X1") as err:
        Sazerac(data, theory, FlatLambdaCDM())
    assert "x1" in str(err.value)


def test_model_variables_and_pointwise_obs():
    s = Sazerac(make_single_population(20, seed=0), tripp(), FlatLambdaCDM())
    assert {"M_B", "sigma_int", "x1_mu", "x1_slope", "c_slope", "Om0", "obs"} <= set(
        s.model.named_vars
    )
    assert s.model.named_vars_to_dims["obs"] == ("sn",)
    assert tuple(s.model.coords["observable"]) == ("m_B", "x1", "c")
    assert len(s.model.coords["sn"]) == 20


def test_broken_linear_variable_names():
    data = make_single_population(10, seed=0)
    fixed = Sazerac(data, broken_theory(0.5), FlatLambdaCDM()).model.named_vars
    assert {"x1_slope_low", "x1_slope_high"} <= set(fixed)
    assert "x1_break_point" not in fixed
    fitted = Sazerac(data, broken_theory(None), FlatLambdaCDM()).model.named_vars
    assert "x1_break_point" in fitted


def test_marginal_logp_matches_scipy():
    data = make_single_population(20, seed=0)
    s = Sazerac(data, tripp(outliers=False), FlatLambdaCDM())
    got = obs_logp(s.model, free_values())
    assert got.shape == (20,)
    np.testing.assert_allclose(got, linear_reference(data), rtol=0, atol=1e-8)


def test_one_population_logp_is_unchanged():
    # Reference values computed with the code at commit 0799c7f, the last one before
    # mixtures were added, at the parameter values used here.
    table = Table(
        {
            "z": [0.05, 0.3, 0.7, 1.1],
            "m_B": [17.31, 21.68, 23.65, 25.32],
            "x1": [-1.4, 0.3, 1.1, -0.2],
            "c": [0.02, -0.08, -0.11, 0.13],
        }
    )
    covariance = np.broadcast_to(measurement_covariance(), (4, 3, 3))
    data = SNData(table, ["m_B", "x1", "c"], covariance)
    quadratic = tripp(outliers=False).replace(slopes={"x1": Quadratic()})
    # fmt: off
    cases = (
        (tripp(outliers=False), free_values(), [
            -3.2414087790183896, -1.0009929984591523,
            -1.5167817679449098, 0.25075396351104273,
        ]),
        (broken_theory(None), broken_values(x1_break_point=0.2), [
            -2.0773607076327716, -1.0428675069351039,
            -2.577819574656654, 0.3148333946636377,
        ]),
        (quadratic, free_values(x1_curvature=0.05), [
            -4.898958900919158, -0.9215927528044581,
            -0.8181062723548309, 0.22523303726694555,
        ]),
    )
    # fmt: on
    for theory, values, expected in cases:
        got = obs_logp(Sazerac(data, theory, FlatLambdaCDM()).model, values)
        np.testing.assert_allclose(got, expected, rtol=1e-10)


def test_linear_logp_matches_direct_double_integral():
    # Independent of the A diag(sigma^2) A^T formula: integrate the latents directly.
    data = make_single_population(3, seed=9)
    s = Sazerac(data, tripp(outliers=False), FlatLambdaCDM())
    got = obs_logp(s.model, free_values())
    t = TRUTH
    mu = AstropyFlatLambdaCDM(H0=70.0, Om0=t["Om0"]).distmod(data.z).value
    i = 0
    o = data.values[i]
    cov = data.covariance[i].copy()
    cov[0, 0] += t["sigma_int"] ** 2
    mvn = stats.multivariate_normal(np.zeros(3), cov)
    pop_x1 = stats.norm(t["x1_mu"], t["x1_sigma"])
    pop_c = stats.norm(t["c_mu"], t["c_sigma"])

    def integrand(u_c: float, u_x1: float) -> float:
        m = mu[i] + t["M_B"] + t["x1_slope"] * u_x1 + t["c_slope"] * u_c
        resid = o - np.array([m, u_x1, u_c])
        return float(mvn.pdf(resid) * pop_x1.pdf(u_x1) * pop_c.pdf(u_c))

    val, _ = integrate.dblquad(
        integrand,
        o[1] - 2.0,
        o[1] + 2.0,
        o[2] - 0.4,
        o[2] + 0.4,
        epsabs=0.0,
        epsrel=1e-11,
    )
    assert got[i] == pytest.approx(np.log(val), abs=1e-8)


def test_data_observable_order_and_extras_do_not_matter():
    data = make_single_population(15, seed=4)
    order = [2, 0, 1]
    table = data.table
    table["extra"] = np.ones(len(table))
    k = len(order)
    cov = np.zeros((data.n_sn, k + 1, k + 1))
    cov[:, :k, :k] = data.covariance[:, order][:, :, order]
    cov[:, k, k] = 1.0
    shuffled = SNData(table, ["c", "m_B", "x1", "extra"], cov)
    base = obs_logp(
        Sazerac(data, tripp(outliers=False), FlatLambdaCDM()).model, free_values()
    )
    other = obs_logp(
        Sazerac(shuffled, tripp(outliers=False), FlatLambdaCDM()).model, free_values()
    )
    np.testing.assert_allclose(other, base, rtol=0, atol=1e-12)


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("b", [-1.0, 0.0, 1.5])
def test_broken_linear_logp_matches_numerical_integral(b, fixed):
    data = make_single_population(20, seed=5)
    if fixed:
        model = Sazerac(data, broken_theory(b), FlatLambdaCDM()).model
        values = broken_values()
    else:
        model = Sazerac(data, broken_theory(None), FlatLambdaCDM()).model
        values = broken_values(x1_break_point=b)
    got = obs_logp(model, values)
    np.testing.assert_allclose(got, broken_reference(data, b), rtol=0, atol=1e-8)


@pytest.mark.parametrize(("b", "slope"), [(10.0, S_LO), (-10.0, S_HI)])
def test_far_break_equals_linear(b, slope):
    data = make_single_population(30, seed=6)
    model = Sazerac(data, broken_theory(None), FlatLambdaCDM()).model
    values = broken_values(x1_break_point=b)
    got = obs_logp(model, values)
    assert np.all(np.isfinite(got))
    grad = model.compile_dlogp()(to_point(model, values))
    assert np.all(np.isfinite(grad))
    # Above the break the shift is s_hi * u + (s_lo - s_hi) * b, a constant offset.
    m_b = TRUTH["M_B"] + (0.0 if slope == S_LO else (S_LO - S_HI) * b)
    linear = Sazerac(data, tripp(outliers=False), FlatLambdaCDM()).model
    ref = obs_logp(linear, free_values(x1_slope_angle=np.arctan(slope), M_B=m_b))
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-8)


@pytest.mark.parametrize("n", [1, 5])
def test_tiny_dataset_finite_logp(n):
    s = Sazerac(make_single_population(n, seed=1), tripp(), FlatLambdaCDM())
    assert np.isfinite(s.model.compile_logp()(s.model.initial_point()))


def test_user_nonlinear_standardization_without_kinks():
    data = make_single_population(8, seed=3)
    values = free_values(x1_curvature=0.05)

    def logp(std: Standardization) -> np.ndarray:
        theory = SNTheory(
            distributions={"x1": Normal(), "c": Normal()},
            slopes={"x1": std, "c": Linear()},
            outliers=False,
        )
        return obs_logp(Sazerac(data, theory, FlatLambdaCDM()).model, values)

    assert UserQuadratic().kinks(slope=0.1, curvature=0.0) == ()
    got = logp(UserQuadratic())
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, logp(Quadratic()), rtol=0, atol=1e-12)


def test_magnitude_only_theory():
    data = make_single_population(10, seed=7)
    s = Sazerac(data, SNTheory(), FlatLambdaCDM())
    assert tuple(s.model.coords["observable"]) == ("m_B",)
    assert np.isfinite(s.model.compile_logp()(s.model.initial_point()))


def test_colliding_parameter_names_raise():
    snapshot = components._snapshot_registry()
    try:

        class SlopeWidth(Population):
            """A normal population whose width parameter is named ``slope``."""

            params = {"mu": priors.Normal(0.0, 1.0), "slope": priors.HalfNormal(1.0)}

            def form(self, **params: pt.TensorVariable) -> GaussianForm:
                return GaussianForm(mean=params["mu"], sigma=params["slope"])

            def draw(
                self, rng: np.random.Generator, size: int, **params: float
            ) -> np.ndarray:
                return rng.normal(params["mu"], params["slope"], size)

        theory = SNTheory(distributions={"x1": SlopeWidth()}, slopes={"x1": Linear()})
        with pytest.raises(ValueError, match=r"'x1_slope'.*SlopeWidth.*Linear"):
            parameter_priors(theory, FlatLambdaCDM(), NO_TYPES)
    finally:
        components._restore_registry(snapshot)


def test_cosmology_parameter_colliding_with_global_raises():
    cosmo = FlatLambdaCDM()
    clash = type(
        "ClashCosmology",
        (),
        {"resolved_priors": lambda self: {"M_B": priors.Normal(0.0, 1.0)}},
    )()
    with pytest.raises(ValueError, match=r"'M_B'.*absolute magnitude.*ClashCosmology"):
        parameter_priors(tripp(), clash, NO_TYPES)
    assert "Om0" in parameter_priors(tripp(), cosmo, NO_TYPES)


@pytest.mark.parametrize(
    "x1_slope, slope_values",
    [
        (Linear(), {"x1_slope_angle": np.arctan(TRUTH["x1_slope"])}),
        (
            BrokenLinear(break_point=0.0),
            {
                "x1_slope_low_angle": np.arctan(S_LO),
                "x1_slope_high_angle": np.arctan(S_HI),
            },
        ),
        (
            Quadratic(),
            {"x1_slope_angle": np.arctan(TRUTH["x1_slope"]), "x1_curvature": 0.05},
        ),
    ],
    ids=["linear", "broken", "quadratic"],
)
def test_impossible_universe_has_zero_likelihood(x1_slope, slope_values):
    base = make_single_population(5, seed=0)
    table = base.table.copy()
    table["z"][0] = 2.5
    data = SNData(table, ["m_B", "x1", "c"], base.covariance)
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": x1_slope, "c": Linear()},
        outliers=False,
    )
    model = Sazerac(data, theory, LambdaCDM()).model
    values = free_values()
    del values["x1_slope_angle"]
    values |= slope_values

    # E^2 is about -7 at z = 2.5, which rules the universe out for every SN.
    impossible = values | {"Om0": 0.1, "Ok0": -1.1}
    assert np.all(np.isneginf(obs_logp(model, impossible)))
    gradient = model.compile_dlogp()
    assert np.all(np.isfinite(gradient(to_point(model, impossible))))

    # Finite when flat and just inside the possible region at the same Om0.
    for possible in ({"Om0": 0.3, "Ok0": 0.0}, {"Om0": 0.1, "Ok0": -0.43}):
        assert np.all(np.isfinite(obs_logp(model, values | possible)))
        assert np.all(np.isfinite(gradient(to_point(model, values | possible))))


def test_nan_distances_are_not_treated_as_impossible():
    snapshot = components._snapshot_registry()
    try:

        class NaNDistances(FlatLambdaCDM):
            """A broken cosmology whose distance moduli are all NaN."""

            def distmod(
                self, z: np.ndarray, **params: pt.TensorVariable
            ) -> pt.TensorVariable:
                return super().distmod(z, **params) * np.nan

        data = make_single_population(5, seed=0)
        model = Sazerac(data, tripp(outliers=False), NaNDistances()).model
        assert np.all(np.isnan(obs_logp(model, free_values())))
    finally:
        components._restore_registry(snapshot)


def test_summary_lists_parameters_and_cosmology():
    text = Sazerac(
        make_single_population(5, seed=0), tripp(), FlatLambdaCDM()
    ).summary()
    for name in ("M_B", "sigma_int", "x1_mu", "x1_slope", "c_sigma", "Om0"):
        assert name in text
    assert "FlatLambdaCDM" in text


@pytest.mark.parametrize("name", ["data", "theory", "cosmology", "name", "model"])
def test_inputs_and_model_are_read_only(name):
    analysis = Sazerac(make_single_population(5, seed=0), tripp(), FlatLambdaCDM())
    before = getattr(analysis, name)
    with pytest.raises(
        AttributeError, match=rf"{name}.*use replace\(\) to build a new one"
    ):
        setattr(analysis, name, before)
    with pytest.raises(AttributeError):
        delattr(analysis, name)
    assert getattr(analysis, name) is before


def test_variant_from_edited_spec_keeps_the_rest():
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        dispersion=priors.HalfNormal(0.2),
    )
    first = Sazerac(make_single_population(5, seed=0), theory, FlatLambdaCDM())
    before = first.theory.to_spec()
    spec = first.theory.to_spec()
    spec["slopes"]["x1"] = BrokenLinear(break_point=0.0).to_spec()
    second = Sazerac(first.data, SNTheory.from_spec(spec), first.cosmology)
    assert "x1_slope_low" in second.model.named_vars
    assert first.theory.to_spec() == before
    assert second.theory.to_spec() == {**before, "slopes": spec["slopes"]}


def test_replace_cosmology_reuses_data_and_theory():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM(), name="flat")
    b = a.replace(cosmology=Fixed(Planck18), name="planck")
    assert b.data is a.data and b.theory is a.theory
    assert (a.name, b.name) == ("flat", "planck")
    assert "Om0" in a.model.named_vars and "Om0" not in b.model.named_vars


def test_replace_data_rebuilds_the_model_from_the_new_data():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM(), name="flat")
    other = make_single_population(7, 2)
    b = a.replace(data=other)
    assert b.data is other and b.theory is a.theory
    assert len(b.model.coords["sn"]) == 7 and len(a.model.coords["sn"]) == 10


def test_replace_theory_argument_rebuilds_the_model():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM(), name="flat")
    b = a.replace(slopes={"x1": BrokenLinear(break_point=0.0)})
    assert b.name == "flat" and b.cosmology is a.cosmology
    assert "x1_slope_low" in b.model.named_vars and "c_slope" in b.model.named_vars


def test_replace_rejects_theory_with_theory_arguments():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM())
    message = r"^give either theory or \['slopes'\] to replace\(\), not both$"
    with pytest.raises(TypeError, match=message):
        a.replace(theory=tripp(), slopes={"x1": Linear()}, magnitude=None)


def test_replace_treats_none_theory_arguments_as_unchanged():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM())
    theory = tripp()
    assert a.replace(theory=theory, slopes=None).theory is theory


def test_replace_rejects_theory_with_empty_populations():
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM())
    message = r"^give either theory or \['populations'\] to replace\(\), not both$"
    with pytest.raises(TypeError, match=message):
        a.replace(theory=tripp(), populations=())


@pytest.mark.parametrize("with_theory", [False, True])
def test_replace_names_a_misspelled_keyword(with_theory):
    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM())
    kwargs = {"theory": tripp()} if with_theory else {}
    # Python 3.13 and newer append a suggestion.
    message = (
        r"^Sazerac\.replace\(\) got an unexpected keyword argument 'cosmolgy'"
        r"(\. Did you mean 'cosmology'\?)?$"
    )
    with pytest.raises(TypeError, match=message):
        a.replace(cosmolgy=FlatLambdaCDM(), **kwargs)


def test_replace_methods_cover_every_theory_option(monkeypatch):
    options = set(inspect.signature(SNTheory).parameters)
    theory_params = dict(inspect.signature(SNTheory.replace).parameters)
    own_params = dict(inspect.signature(Sazerac.replace).parameters)
    theory_params.pop("self")
    assert set(theory_params) == options
    # Parameters compare equal when name, kind, default and type hint match.
    assert {k: own_params.get(k) for k in options} == theory_params

    a = Sazerac(make_single_population(10, 1), tripp(), FlatLambdaCDM())
    passed = {}

    def record(self, **changes):
        passed.update(changes)
        return self

    monkeypatch.setattr(SNTheory, "replace", record)
    values = {name: object() for name in options}
    a.replace(**values)
    assert passed == values


def _idata(posterior: dict[str, np.ndarray], diverging: np.ndarray):
    return from_dict({"posterior": posterior, "sample_stats": {"diverging": diverging}})


def test_check_convergence_ok_and_failures():
    rng = np.random.default_rng(0)
    good = _idata({"a": rng.normal(size=(4, 1000))}, np.zeros((4, 1000), bool))
    report = check_convergence(good)
    assert isinstance(report, ConvergenceReport)
    assert report.ok and report.n_divergent == 0
    assert report.max_rhat < 1.01 and report.min_ess_bulk > 400

    stuck = rng.normal(size=(4, 1000)) + np.arange(4)[:, None]
    bad = _idata({"a": stuck}, np.zeros((4, 1000), bool))
    assert not check_convergence(bad).ok

    div = np.zeros((4, 1000), bool)
    div[0, :3] = True
    report = check_convergence(_idata({"a": rng.normal(size=(4, 1000))}, div))
    assert report.n_divergent == 3 and not report.ok


# arviz_stats divides by zero variance for the constant variable; that is expected.
@pytest.mark.filterwarnings(
    "ignore:invalid value encountered in scalar divide:RuntimeWarning:arviz_stats"
)
def test_check_convergence_nan_fails_but_constant_is_exempt():
    rng = np.random.default_rng(1)
    no_div = np.zeros((4, 1000), bool)
    ok_draws = rng.normal(size=(4, 1000))
    nan_draws = rng.normal(size=(4, 1000))
    nan_draws[1, 5] = np.nan
    report = check_convergence(_idata({"a": ok_draws, "b": nan_draws}, no_div))
    assert not report.ok
    assert report.max_rhat == np.inf and report.min_ess_bulk == 0.0

    constant = np.full((4, 1000), 2.5)
    report = check_convergence(_idata({"a": ok_draws, "k": constant}, no_div))
    assert report.ok and np.isfinite(report.max_rhat)


def test_check_convergence_requires_diverging():
    rng = np.random.default_rng(2)
    idata = from_dict(
        {
            "posterior": {"a": rng.normal(size=(4, 1000))},
            "sample_stats": {"lp": rng.normal(size=(4, 1000))},
        }
    )
    with pytest.raises(ValueError, match="diverging"):
        check_convergence(idata)
    with pytest.raises(ValueError, match="diverging"):
        check_convergence(from_dict({"posterior": {"a": rng.normal(size=(4, 100))}}))


def test_sample_stores_loglik_and_spec_and_warns():
    s = Sazerac(make_single_population(10, seed=8), tripp(), FlatLambdaCDM())
    with pytest.warns(ConvergenceWarning, match="convergence"):
        idata = s.sample(draws=20, tune=20, chains=2, random_seed=1)
    assert idata.log_likelihood["obs"].dims == ("chain", "draw", "sn")
    assert idata.log_likelihood["obs"].shape == (2, 20, 10)
    stored = idata.constant_data["observations"]
    assert stored.dims == ("sn", "observable")
    np.testing.assert_array_equal(stored.values, s.data.values)
    theory, cosmo = model_from_spec(json.loads(idata.attrs["sazerac_spec"]))
    assert model_to_spec(theory, cosmo) == model_to_spec(tripp(), FlatLambdaCDM())


# Short chains can exceed R-hat 1.01; recovery is what this test checks.
@pytest.mark.filterwarnings("ignore::sazerac.diagnostics.ConvergenceWarning")
@pytest.mark.slow
def test_recovers_truth():
    s = Sazerac(make_single_population(500, seed=2), tripp(), FlatLambdaCDM())
    idata = s.sample(draws=500, tune=500, chains=2, random_seed=3)
    post = idata.posterior
    for k, v in TRUTH.items():
        assert abs(float(post[k].median()) - v) < 4 * float(post[k].std()), k
    assert "obs" in idata.log_likelihood
    theory, cosmo = model_from_spec(json.loads(idata.attrs["sazerac_spec"]))
    assert model_to_spec(theory, cosmo) == model_to_spec(tripp(), FlatLambdaCDM())


# Flatw0waCDM: data seed 2 puts the truth near the 1% tail of an independent grid
# posterior (inside its 99.7% interval), where default sampling diverged and missed it.
# Seed 0 is the first seed; the nine seeds other than 2 show no bias.
# target_accept=0.95 is for the long w0-wa tail.
@pytest.mark.filterwarnings("ignore::sazerac.diagnostics.ConvergenceWarning")
@pytest.mark.slow
@pytest.mark.parametrize(
    ("cosmology", "extra", "data_seed", "sampler"),
    [
        (FlatwCDM(), {"w0": -1.0}, 2, {}),
        (Flatw0waCDM(), {"w0": -1.0, "wa": 0.0}, 0, {"target_accept": 0.95}),
        (LambdaCDM(), {"Ok0": 0.0}, 2, {}),
    ],
    ids=["FlatwCDM", "Flatw0waCDM", "LambdaCDM"],
)
def test_recovers_flat_lcdm_truth_with_extended_cosmologies(
    cosmology, extra, data_seed, sampler
):
    s = Sazerac(
        make_single_population(500, seed=data_seed), tripp(outliers=False), cosmology
    )
    idata = s.sample(draws=1000, tune=1000, chains=4, random_seed=3, **sampler)
    truth = {**TRUTH, **extra}
    assert set(truth) == set(parameter_priors(s.theory, cosmology, s.data))
    # The cosmology posteriors are skewed, so use a central interval, not the sd.
    for k, v in truth.items():
        low, high = np.quantile(idata.posterior[k].values, [0.0015, 0.9985])
        assert low < v < high, f"{k}: {v} is outside ({low}, {high})"
    assert check_convergence(idata).max_rhat < 1.05


def test_synthetic_generator_shapes():
    data = make_single_population(12, seed=0)
    assert data.observables == ("m_B", "x1", "c")
    assert data.values.shape == (12, 3)
    assert np.all((data.z > 0.01) & (data.z < 1.2))
    assert isinstance(data.table, Table)
