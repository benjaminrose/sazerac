"""Synthetic SN Ia datasets drawn from known truth for builder tests."""

from collections.abc import Mapping

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from astropy.table import Table

from sazerac import SNData
from sazerac.standardizations import Standardization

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

# Two populations that differ in x1; their fractions are 0.4 and 0.6.
TWO_TRUTH: dict[str, float] = {
    **{k: v for k, v in TRUTH.items() if k not in ("x1_mu", "x1_sigma")},
    "x1_mu_fast": -1.2,
    "x1_sigma_fast": 0.6,
    "x1_mu_slow": 0.5,
    "x1_sigma_slow": 0.6,
    "fraction_fast": 0.4,
}

ERRORS = {"m_B": 0.05, "x1": 0.2, "c": 0.03}
COV_X1_C = 0.001


def measurement_covariance() -> np.ndarray:
    """Return the (m_B, x1, c) measurement covariance shared by every SN."""
    cov = np.diag([ERRORS["m_B"] ** 2, ERRORS["x1"] ** 2, ERRORS["c"] ** 2])
    cov[1, 2] = cov[2, 1] = COV_X1_C
    return cov


def make_single_population(
    n_sn: int,
    seed: int,
    truth: Mapping[str, float] = TRUTH,
    x1_shift: Standardization | None = None,
) -> SNData:
    """Draw a single-population dataset with linear c and linear or given x1 shift.

    ``x1_shift`` takes its parameters from ``truth`` as ``f"x1_{param}"``.
    """
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.01, 1.2, n_sn)
    x1 = rng.normal(truth["x1_mu"], truth["x1_sigma"], n_sn)
    c = rng.normal(truth["c_mu"], truth["c_sigma"], n_sn)
    mu = FlatLambdaCDM(H0=70.0, Om0=truth["Om0"]).distmod(z).value
    if x1_shift is None:
        shift_x1 = truth["x1_slope"] * x1
    else:
        params = {p: truth[f"x1_{p}"] for p in x1_shift.resolved_priors()}
        shift_x1 = np.asarray(x1_shift.magnitude_shift(x1, **params))
    return _observe(rng, z, mu + truth["M_B"] + shift_x1, x1, c, truth)


def make_two_populations(
    n_sn: int, seed: int, truth: Mapping[str, float] = TWO_TRUTH
) -> SNData:
    """Draw a dataset of "fast" and "slow" SNe with linear x1 and c shifts."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.01, 1.2, n_sn)
    fast = rng.random(n_sn) < truth["fraction_fast"]
    x1 = np.where(
        fast,
        rng.normal(truth["x1_mu_fast"], truth["x1_sigma_fast"], n_sn),
        rng.normal(truth["x1_mu_slow"], truth["x1_sigma_slow"], n_sn),
    )
    c = rng.normal(truth["c_mu"], truth["c_sigma"], n_sn)
    mu = FlatLambdaCDM(H0=70.0, Om0=truth["Om0"]).distmod(z).value
    return _observe(rng, z, mu + truth["M_B"] + truth["x1_slope"] * x1, x1, c, truth)


def add_outliers(data: SNData, n_outliers: int, seed: int) -> SNData:
    """Replace random SNe with outliers, alternately 1 to 2 mag too faint and bright.

    Their x1 and c are broad Gaussians around zero, unrelated to the magnitude.
    """
    rng = np.random.default_rng(seed)
    chosen = rng.choice(data.n_sn, n_outliers, replace=False)
    mu = FlatLambdaCDM(H0=70.0, Om0=TRUTH["Om0"]).distmod(data.z[chosen]).value
    sign = np.where(np.arange(n_outliers) % 2, -1.0, 1.0)
    table = data.table.copy()
    table["m_B"][chosen] = mu + TRUTH["M_B"] + sign * rng.uniform(1.0, 2.0, n_outliers)
    table["x1"][chosen] = rng.normal(0.0, 3.0, n_outliers)
    table["c"][chosen] = rng.normal(0.0, 0.5, n_outliers)
    return SNData(table, list(data.observables), data.covariance)


CONTAMINANT_TRUTH: dict[str, float] = {
    "offset": 1.0,
    "sigma": 0.6,
    "x1_mu": -0.3,
    "x1_sigma": 1.5,
    "c_mu": 0.1,
    "c_sigma": 0.2,
    "scale": 2.0,
}


def make_photometric(n_sn: int, seed: int) -> tuple[SNData, np.ndarray]:
    """Draw a photometric sample, and which of its objects are contaminants.

    1% are outliers and 8% contaminants; 15% have no type probability and are never
    contaminants. 90% of the type probabilities are exactly 0 or 1, of which 0.2% are
    wrong, and the others q = 1 - P are uniform with contaminant odds of S q / (1 - q).
    """
    t = CONTAMINANT_TRUTH
    clean = make_single_population(n_sn, seed)
    data = add_outliers(clean, round(0.01 * n_sn), seed + 1)
    rng = np.random.default_rng(seed + 2)
    is_outlier = np.any(data.values != clean.values, axis=1)

    typed = rng.permutation(n_sn)[round(0.15 * n_sn) :]
    n_unsure = round(0.1 * len(typed))
    unsure = typed[:n_unsure]
    sure = typed[n_unsure:]
    sure = sure[~is_outlier[sure]]  # outliers get the type probability 1 below
    q = np.full(n_sn, np.nan)
    q[typed] = 0.0
    q[unsure] = rng.uniform(0.0, 1.0, n_unsure)
    is_contaminant = np.zeros(n_sn, dtype=bool)
    odds = t["scale"] * q[unsure] / (1 - q[unsure])
    is_contaminant[unsure] = rng.random(n_unsure) < odds / (1 + odds)
    is_contaminant &= ~is_outlier
    n_left = round(0.08 * n_sn) - is_contaminant.sum()
    is_contaminant[sure[:n_left]] = True
    q[sure[:n_left]] = 1.0
    # Confident mistakes, half missed contaminants and half rejected SNe Ia.
    n_wrong = round(0.002 * (len(typed) - n_unsure))
    q[sure[: n_wrong - n_wrong // 2]] = 0.0
    q[sure[n_left : n_left + n_wrong // 2]] = 1.0

    table = data.table.copy()
    n = is_contaminant.sum()
    x1 = rng.normal(t["x1_mu"], t["x1_sigma"], n)
    c = rng.normal(t["c_mu"], t["c_sigma"], n)
    mu = FlatLambdaCDM(H0=70.0, Om0=TRUTH["Om0"]).distmod(data.z[is_contaminant]).value
    m_b = mu + TRUTH["M_B"] + TRUTH["x1_slope"] * x1 + TRUTH["c_slope"] * c
    m_b += rng.normal(t["offset"], t["sigma"], n)
    noise = rng.multivariate_normal(np.zeros(3), measurement_covariance(), n)
    for name, true, error in zip(
        ("m_B", "x1", "c"), (m_b, x1, c), noise.T, strict=True
    ):
        table[name][is_contaminant] = true + error
    table["p_ia"] = 1.0 - q
    names = list(data.observables)
    photometric = SNData(table, names, data.covariance, type_probability="p_ia")
    return photometric, is_contaminant


def _observe(
    rng: np.random.Generator,
    z: np.ndarray,
    magnitude: np.ndarray,
    x1: np.ndarray,
    c: np.ndarray,
    truth: Mapping[str, float],
) -> SNData:
    """Add the c shift, intrinsic dispersion and measurement noise to true values."""
    n_sn = len(z)
    m_b = magnitude + truth["c_slope"] * c + rng.normal(0.0, truth["sigma_int"], n_sn)
    cov = measurement_covariance()
    noise = rng.multivariate_normal(np.zeros(3), cov, n_sn)
    observed = np.column_stack([m_b, x1, c]) + noise
    table = Table(
        {"z": z, "m_B": observed[:, 0], "x1": observed[:, 1], "c": observed[:, 2]}
    )
    return SNData(table, ["m_B", "x1", "c"], np.broadcast_to(cov, (n_sn, 3, 3)))


# For checks of parameter names, which depend on the data only when it is photometric.
NO_TYPES = make_single_population(5, seed=1)
