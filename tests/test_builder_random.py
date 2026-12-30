"""Tests for drawing from ``obs`` and for ``observations`` as an input of ``obs``."""

import numpy as np
import pymc as pm
import pytensor
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from pymc.model_graph import ModelGraph
from synthetic import TRUTH, make_single_population
from test_sazerac import tripp

from sazerac import FlatLambdaCDM, SNData, SNTheory, components
from sazerac.builder import build_model
from sazerac.populations import Normal
from sazerac.standardizations import (
    BrokenLinear,
    Linear,
    Quadratic,
    Standardization,
)

# A CustomDist's Python ``random`` cannot be compiled by numba; PyTensor says so.
pytestmark = pytest.mark.filterwarnings("ignore:Numba will use object mode")


def distmod(data: SNData) -> np.ndarray:
    return AstropyFlatLambdaCDM(H0=70.0, Om0=TRUTH["Om0"]).distmod(data.z).value


# Nonzero population means, so that ignoring a mean changes the draws.
FIXED = TRUTH | {"x1_mu": 0.8, "c_mu": 0.1}
N_DRAWS = 50_000


def noisy_data() -> SNData:
    """Five SNe whose m_B measurement variances differ and are not negligible."""
    base = make_single_population(5, 1)
    cov = base.covariance.copy()
    cov[:, 0, 0] = np.array([0.05, 0.1, 0.2, 0.35, 0.5]) ** 2
    return SNData(base.table, list(base.observables), cov)


def assert_independent(draws: np.ndarray) -> None:
    """Check that the draws of different SNe are uncorrelated."""
    corr = np.corrcoef(draws, rowvar=False)
    off_diagonal = corr[~np.eye(len(corr), dtype=bool)]
    assert np.all(np.abs(off_diagonal) < 5 / np.sqrt(len(draws)))


def assert_gaussian_draws(draws: np.ndarray, mean: np.ndarray, var: np.ndarray) -> None:
    """Check independent Gaussian draws per SN within 5 standard errors."""
    n = len(draws)
    assert np.all(np.abs(draws.mean(axis=0) - mean) < 5 * np.sqrt(var / n))
    assert np.all(np.abs(draws.var(axis=0) - var) < 5 * var * np.sqrt(2 / (n - 1)))
    assert_independent(draws)


def variance_error(draws: np.ndarray) -> np.ndarray:
    """Return the standard error of each column's sample variance."""
    squared = (draws - draws.mean(axis=0)) ** 2
    return np.sqrt(squared.var(axis=0) / len(draws))


def test_model_graph_plates():
    model = build_model(make_single_population(20, 1), tripp(), FlatLambdaCDM())
    plates = ModelGraph(model).get_plates()  # raised NotImplementedError before
    sizes = {
        node.var.name: plate.dim_info.lengths
        for plate in plates
        for node in plate.variables
    }
    assert sizes["obs"] == (20,)


def test_observations_feed_obs():
    model = build_model(make_single_population(20, 1), tripp(), FlatLambdaCDM())
    assert ("obs", "observations") in ModelGraph(model).edges()


def test_predictive_shapes():
    model = build_model(make_single_population(20, 1), tripp(), FlatLambdaCDM())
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


def test_obs_draws_match_tripp_moments():
    data = noisy_data()
    model = build_model(data, tripp(outliers=False), FlatLambdaCDM())
    draws = pm.draw(pm.do(model, FIXED)["obs"], draws=N_DRAWS, random_seed=3)

    mean = (
        distmod(data)
        + FIXED["M_B"]
        + FIXED["x1_slope"] * FIXED["x1_mu"]
        + FIXED["c_slope"] * FIXED["c_mu"]
    )
    var = (
        FIXED["sigma_int"] ** 2
        + (FIXED["x1_slope"] * FIXED["x1_sigma"]) ** 2
        + (FIXED["c_slope"] * FIXED["c_sigma"]) ** 2
        + data.covariance[:, 0, 0]
    )
    assert_gaussian_draws(draws, mean, var)


def test_observable_without_standardization_does_not_shift_magnitude():
    data = noisy_data()
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"c": Linear()},
        outliers=False,
    )
    model = build_model(data, theory, FlatLambdaCDM())
    fixed = {k: v for k, v in FIXED.items() if k != "x1_slope"}
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=N_DRAWS, random_seed=6)

    mean = distmod(data) + FIXED["M_B"] + FIXED["c_slope"] * FIXED["c_mu"]
    var = (
        FIXED["sigma_int"] ** 2
        + (FIXED["c_slope"] * FIXED["c_sigma"]) ** 2
        + data.covariance[:, 0, 0]
    )
    assert_gaussian_draws(draws, mean, var)


@pytest.mark.parametrize(
    "std, params",
    [
        (Quadratic(), {"slope": -0.15, "curvature": 0.05}),
        (BrokenLinear(), {"slope_low": -0.2, "slope_high": -0.05, "break_point": 0.0}),
    ],
    ids=["quadratic", "broken"],
)
def test_obs_draws_follow_nonlinear_shift(
    std: Standardization, params: dict[str, float]
):
    data = noisy_data()
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": std, "c": Linear()},
        outliers=False,
    )
    model = build_model(data, theory, FlatLambdaCDM())
    fixed = {k: v for k, v in FIXED.items() if k != "x1_slope"}
    fixed |= {f"x1_{p}": v for p, v in params.items()}
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=N_DRAWS, random_seed=4)

    # Independent simulation of the generative model.
    rng = np.random.default_rng(5)
    shape = (200_000, data.n_sn)
    x1 = rng.normal(FIXED["x1_mu"], FIXED["x1_sigma"], shape)
    c = rng.normal(FIXED["c_mu"], FIXED["c_sigma"], shape)
    reference = (
        distmod(data)
        + FIXED["M_B"]
        + std.magnitude_shift(x1, **params)
        + FIXED["c_slope"] * c
        + rng.normal(0.0, FIXED["sigma_int"], shape)
        + rng.normal(0.0, np.sqrt(data.covariance[:, 0, 0]), shape)
    )
    error = np.sqrt(
        draws.var(axis=0) / len(draws) + reference.var(axis=0) / len(reference)
    )
    assert np.all(np.abs(draws.mean(axis=0) - reference.mean(axis=0)) < 5 * error)
    error = np.hypot(variance_error(draws), variance_error(reference))
    assert np.all(np.abs(draws.var(axis=0) - reference.var(axis=0)) < 5 * error)
    assert_independent(draws)


def test_numba_draws_with_component_defined_in_function():
    snapshot = components._snapshot_registry()
    try:

        class Local(Normal):
            pass

        theory = tripp().replace(distributions={"x1": Local()})
        model = build_model(make_single_population(20, 1), theory, FlatLambdaCDM())
        with pytensor.config.change_flags(mode="NUMBA"):
            draws = pm.draw(model["obs"], random_seed=1)
        assert draws.shape == (20,)
        assert components._REGISTRY[("population", "Local")] is Local
    finally:
        components._restore_registry(snapshot)
