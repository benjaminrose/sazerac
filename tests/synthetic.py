"""Synthetic SN Ia datasets drawn from known truth for builder tests."""

from collections.abc import Mapping

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table

from sazerac import SNData

TRUTH: dict[str, float] = {
    "M_B": -19.3,
    "x1_mu": 0.0,
    "x1_sigma": 1.0,
    "c_mu": 0.0,
    "c_sigma": 0.1,
    "x1_slope": -0.15,
    "c_slope": 3.0,
    "sigma_int": 0.1,
    "Om0": 0.3,
}

ERRORS = {"m_B": 0.05, "x1": 0.2, "c": 0.03}
COV_X1_C = 0.001


def measurement_covariance() -> np.ndarray:
    """Return the (m_B, x1, c) measurement covariance shared by every SN."""
    cov = np.diag([ERRORS["m_B"] ** 2, ERRORS["x1"] ** 2, ERRORS["c"] ** 2])
    cov[1, 2] = cov[2, 1] = COV_X1_C
    return cov


def make_single_population(
    n_sn: int, seed: int, truth: Mapping[str, float] = TRUTH
) -> SNData:
    """Draw a single-population Tripp dataset with linear x1 and c standardization."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.01, 1.2, n_sn)
    x1 = rng.normal(truth["x1_mu"], truth["x1_sigma"], n_sn)
    c = rng.normal(truth["c_mu"], truth["c_sigma"], n_sn)
    mu = FlatLambdaCDM(H0=70.0, Om0=truth["Om0"]).distmod(z).value
    m_b = (
        mu
        + truth["M_B"]
        + truth["x1_slope"] * x1
        + truth["c_slope"] * c
        + rng.normal(0.0, truth["sigma_int"], n_sn)
    )
    cov = measurement_covariance()
    noise = rng.multivariate_normal(np.zeros(3), cov, n_sn)
    observed = np.column_stack([m_b, x1, c]) + noise
    table = Table(
        {"z": z, "m_B": observed[:, 0], "x1": observed[:, 1], "c": observed[:, 2]}
    )
    return SNData(table, ["m_B", "x1", "c"], np.broadcast_to(cov, (n_sn, 3, 3)))
