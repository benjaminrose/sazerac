"""Tests for drawing from ``obs`` and for ``observations`` as an input of ``obs``."""

import numpy as np
import pymc as pm
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from pymc.model_graph import ModelGraph
from synthetic import TRUTH, make_single_population
from test_sazerac import tripp

from sazerac import FlatLambdaCDM, SNData, SNTheory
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
    data = make_single_population(5, 1)
    model = build_model(data, tripp(), FlatLambdaCDM())
    draws = pm.draw(pm.do(model, TRUTH)["obs"], draws=20_000, random_seed=3)

    mean = (
        distmod(data)
        + TRUTH["M_B"]
        + TRUTH["x1_slope"] * TRUTH["x1_mu"]
        + TRUTH["c_slope"] * TRUTH["c_mu"]
    )
    var = (
        TRUTH["sigma_int"] ** 2
        + (TRUTH["x1_slope"] * TRUTH["x1_sigma"]) ** 2
        + (TRUTH["c_slope"] * TRUTH["c_sigma"]) ** 2
        + data.covariance[:, 0, 0]
    )
    assert np.all(np.abs(draws.mean(axis=0) - mean) < 4 * np.sqrt(var / len(draws)))
    np.testing.assert_allclose(draws.var(axis=0), var, rtol=0.05)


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
    data = make_single_population(5, 1)
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": std, "c": Linear()},
    )
    model = build_model(data, theory, FlatLambdaCDM())
    fixed = {k: v for k, v in TRUTH.items() if k != "x1_slope"}
    fixed |= {f"x1_{p}": v for p, v in params.items()}
    draws = pm.draw(pm.do(model, fixed)["obs"], draws=50_000, random_seed=4)

    # Independent simulation of the generative model.
    rng = np.random.default_rng(5)
    shape = (200_000, data.n_sn)
    x1 = rng.normal(TRUTH["x1_mu"], TRUTH["x1_sigma"], shape)
    c = rng.normal(TRUTH["c_mu"], TRUTH["c_sigma"], shape)
    reference = (
        distmod(data)
        + TRUTH["M_B"]
        + std.magnitude_shift(x1, **params)
        + TRUTH["c_slope"] * c
        + rng.normal(0.0, TRUTH["sigma_int"], shape)
        + rng.normal(0.0, np.sqrt(data.covariance[:, 0, 0]), shape)
    )
    error = np.sqrt(
        draws.var(axis=0) / len(draws) + reference.var(axis=0) / len(reference)
    )
    assert np.all(np.abs(draws.mean(axis=0) - reference.mean(axis=0)) < 4 * error)
