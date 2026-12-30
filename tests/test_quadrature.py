"""Tests for Gauss-Hermite quadrature marginalization of nonlinear standardizations.

``builder.DEFAULT_NODES = 32``: the smallest n in {8, 12, 16, 24, 32} for which every
reference test below passes at atol 1e-6. Nodes sit on the joint Gaussian conditional
of the quadrature latents given all of the SN's data (shifts linearized about each
latent's prior-times-own-measurement mean). A latent with kinks (the second
broken-linear one: c, slopes 2.5 and 4.0, break 0.05, unless stated) uses n
Gauss-Legendre nodes on each piece between its kinks, on a window of +-10 sds of that
piece's own linearized conditional, instead of n Gauss-Hermite nodes. "contrast a/b"
rows use c slopes a/b, c_err 0.3 and four SNe pushed across the break. "x1 a/b" rows
give the closed-form x1 break slopes a/b (c_err 0.3, tail SN at x1 = 3.5; the last
has c slopes 5.75/0.3 and raw m_B pushes). Because the x1 break makes the c target a
mixture over the x1 sides, each c piece is covered by three segments spanning both
sides' windows (3n nodes per piece).
Max abs logp error per test (2026-12-21):

===================  =======  =======  =======  =======  =======
test                 n=8      n=12     n=16     n=24     n=32
===================  =======  =======  =======  =======  =======
x1_err=0.02          2.5e-13  2.5e-13  2.5e-13  2.5e-13  2.5e-13
x1_err=0.2           8.1e-10  2.5e-13  2.5e-13  2.5e-13  2.5e-13
x1_err=2.0           1.3e-02  5.5e-04  1.9e-06  2.3e-07  1.0e-09
two quadratic        2.5e-09  9.7e-13  2.5e-13  2.4e-13  2.5e-13
two quadratic wide   1.3e-03  1.7e-04  3.8e-05  2.3e-06  2.2e-07
broken + quadratic   2.4e-07  5.1e-10  6.2e-10  2.0e-10  3.3e-10
two broken           5.7e-01  8.3e-02  7.9e-03  1.6e-05  4.7e-09
two broken c_err=.3  3.5e-02  1.2e-02  7.8e-05  2.6e-09  4.8e-10
contrast 4.0/1.0     1.1e-01  3.0e-03  2.7e-05  2.3e-08  2.2e-10
contrast 1.0/4.0     1.1e-01  1.3e-02  3.0e-04  8.3e-08  2.0e-10
contrast 5.75/0.3    4.7e-02  5.8e-03  2.0e-04  2.0e-08  2.1e-10
contrast 0.3/5.75    8.0e-02  1.3e-02  1.1e-04  3.7e-08  2.2e-10
x1 2/-2, c 2.5/4     4.7e-03  2.6e-05  5.2e-08  2.3e-11  4.5e-13
x1 5.75/.3, c 2.5/4  4.8e-01  6.0e-02  4.5e-03  3.9e-06  1.5e-10
x1 5.75/.3 c same    6.2e-01  9.5e-02  9.9e-03  2.4e-05  9.6e-09
===================  =======  =======  =======  =======  =======

"two quadratic wide" (x1 and c errors 10x the defaults), "two broken" and two of the
"x1" rows need n=32.

Not tested (no failing tests): with x1 curvature 0.1 and x1_err=2.0 the integrand is
bimodal and one Gaussian centring converges slowly; max error 3.9e-5 at n=32,
2.9e-7 at n=48, 3.3e-9 at n=64.
"""

import json
import warnings
from collections.abc import Callable, Mapping

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from scipy import integrate
from synthetic import COV_X1_C, ERRORS, TRUTH, make_single_population
from test_sazerac import obs_logp, to_point

from sazerac import FlatLambdaCDM, Sazerac, SNData, SNTheory
from sazerac.builder import DEFAULT_NODES, Latent, build_model, marginal_logp
from sazerac.diagnostics import PerformanceWarning
from sazerac.populations import Normal
from sazerac.quadrature import gauss_hermite
from sazerac.spec import model_from_spec, model_to_spec
from sazerac.standardizations import (
    BrokenLinear,
    BrokenLinearShift,
    Linear,
    LinearShift,
    Quadratic,
)

# Two-broken models are slow by design; test_performance_warning checks the warning.
pytestmark = pytest.mark.filterwarnings(
    "ignore::sazerac.diagnostics.PerformanceWarning"
)

X1_CURV, C_CURV = 0.05, 3.0
S_LO, S_HI, BREAK = -0.1, -0.25, 0.5
C_LO, C_HI, C_BREAK = 2.5, 4.0, 0.05
# Reachable under the TanAngle(-1.4, 1.4) slope prior (tan 1.4 = 5.798).
CONTRAST_SLOPES = [(4.0, 1.0), (1.0, 4.0), (5.75, 0.3), (0.3, 5.75)]
# (x1 slopes, c slopes, raw m_B pushes): V-shaped x1, and x1 contrast with each c.
X1_CONTRAST_CASES = [
    ((2.0, -2.0), (C_LO, C_HI), ()),
    ((5.75, 0.3), (C_LO, C_HI), ()),
    ((5.75, 0.3), (5.75, 0.3), (0.5, -0.5, 1.0, -1.0)),
]
QUAD_TRUTH = {**TRUTH, "x1_curvature": 0.05}

# Log integrand over latent values u of shape (..., n_latent), returning shape (...).
LogDensity = Callable[[np.ndarray], np.ndarray]


def theory(x1: object, c: object) -> SNTheory:
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": x1, "c": c},  # type: ignore[dict-item]
        outliers=False,
    )


def values(**extra: float) -> dict[str, float]:
    """Untransformed free-variable values at TRUTH plus the given extras."""
    out = {k: v for k, v in TRUTH.items() if not k.endswith("_slope")}
    out["x1_slope_angle"] = np.arctan(TRUTH["x1_slope"])
    out["c_slope_angle"] = np.arctan(TRUTH["c_slope"])
    out.update(extra)
    return out


def dataset(
    n_sn: int, seed: int, x1_err: float = ERRORS["x1"], c_err: float = ERRORS["c"]
) -> SNData:
    """Quadratic-x1 synthetic data with the given errors and one SN in the tails."""
    truth = {**TRUTH, "x1_curvature": X1_CURV}
    data = make_single_population(n_sn, seed, truth, x1_shift=Quadratic())
    table = data.table
    table["x1"][-1] = 3.5
    table["c"][-1] = 0.3
    rho = COV_X1_C / (ERRORS["x1"] * ERRORS["c"])
    cov = np.diag([ERRORS["m_B"] ** 2, x1_err**2, c_err**2])
    cov[1, 2] = cov[2, 1] = rho * x1_err * c_err
    return SNData(table, ["m_B", "x1", "c"], np.broadcast_to(cov, (n_sn, 3, 3)))


def gauss_logpdf(r: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Log density of N(0, cov) at the rows of ``r``."""
    prec = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(2 * np.pi * cov)
    return -0.5 * np.einsum("...i,ij,...j->...", r, prec, r) - 0.5 * logdet


def norm_logpdf(x: np.ndarray, mu: float, sig: float) -> np.ndarray:
    return -0.5 * ((x - mu) / sig) ** 2 - np.log(sig) - 0.5 * np.log(2 * np.pi)


def bounds(o: np.ndarray, cov: np.ndarray, k: int, mu: float, sig: float) -> tuple:
    """Integration range for latent k: 15 widths about its prior-times-own-data peak."""
    prec = 1 / sig**2 + 1 / cov[k, k]
    centre = (mu / sig**2 + o[k] / cov[k, k]) / prec
    width = 15 / np.sqrt(prec)
    return centre - width, centre + width


def log_integral_1d(logf: LogDensity, lo: float, hi: float) -> float:
    grid = np.linspace(lo, hi, 20001)
    logs = logf(grid[:, None])
    peak, scale = grid[np.argmax(logs)], float(logs.max())
    val, _ = integrate.quad(
        lambda u: np.exp(logf(np.array([u])) - scale),
        lo,
        hi,
        points=[peak],
        epsabs=1e-12,
        epsrel=1e-12,
        limit=500,
    )
    return float(np.log(val) + scale)


def log_integral_2d(
    logf: LogDensity,
    box: tuple,
    x_points: tuple[float, ...] = (),
    y_points: tuple[float, ...] = (),
) -> float:
    (xlo, xhi), (ylo, yhi) = box
    gx, gy = np.meshgrid(np.linspace(xlo, xhi, 301), np.linspace(ylo, yhi, 301))
    scale = float(logf(np.stack([gx, gy], axis=-1)).max())
    points = [p for p in x_points if xlo < p < xhi]
    inner_points = [p for p in y_points if ylo < p < yhi] or None

    def inner(x: float) -> float:
        val, _ = integrate.quad(
            lambda y: np.exp(logf(np.array([x, y])) - scale),
            ylo,
            yhi,
            points=inner_points,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=200,
        )
        return val

    # dblquad cannot take break points, so nest quad explicitly when there are any.
    if points or inner_points:
        val, _ = integrate.quad(
            inner, xlo, xhi, points=points, epsabs=1e-12, epsrel=1e-11, limit=200
        )
    else:
        val, _ = integrate.dblquad(
            lambda y, x: np.exp(logf(np.array([x, y])) - scale),
            xlo,
            xhi,
            ylo,
            yhi,
            epsabs=1e-12,
            epsrel=1e-11,
        )
    return float(np.log(val) + scale)


def distmod(data: SNData) -> np.ndarray:
    return AstropyFlatLambdaCDM(H0=70.0, Om0=TRUTH["Om0"]).distmod(data.z).value


def quadratic_x1_reference(data: SNData) -> np.ndarray:
    """Quad over u_x1 against the forward shift; linear c marginalized analytically."""
    t = TRUTH
    mu = distmod(data)
    shift = Quadratic()
    a_c = np.array([t["c_slope"], 0.0, 1.0])
    pop = t["c_sigma"] ** 2 * np.outer(a_c, a_c)
    pop[0, 0] += t["sigma_int"] ** 2
    out = []
    for i in range(data.n_sn):
        o, cov = data.values[i], data.covariance[i] + pop

        def logf(u: np.ndarray, i: int = i, o: np.ndarray = o, cov=cov) -> np.ndarray:
            u1 = u[..., 0]
            m = mu[i] + t["M_B"] + t["c_slope"] * t["c_mu"]
            m = m + shift.magnitude_shift(u1, slope=t["x1_slope"], curvature=X1_CURV)
            mean = np.stack([m, u1, np.full_like(u1, t["c_mu"])], axis=-1)
            prior = norm_logpdf(u1, t["x1_mu"], t["x1_sigma"])
            return gauss_logpdf(o - mean, cov) + prior

        lo, hi = bounds(o, data.covariance[i], 1, t["x1_mu"], t["x1_sigma"])
        out.append(log_integral_1d(logf, lo, hi))
    return np.array(out)


def two_latent_reference(
    data: SNData,
    x1_shift: Callable[[np.ndarray], np.ndarray],
    x1_points: tuple[float, ...],
    c_shift: Callable[[np.ndarray], np.ndarray] | None = None,
    c_points: tuple[float, ...] = (),
) -> np.ndarray:
    """Integrate u_x1 and u_c directly against the forward shifts and densities.

    ``c_shift`` defaults to the quadratic c shift at ``C_CURV``.
    """
    t = TRUTH
    mu = distmod(data)
    if c_shift is None:

        def c_shift(u: np.ndarray) -> np.ndarray:
            return Quadratic().magnitude_shift(u, slope=t["c_slope"], curvature=C_CURV)

    out = []
    for i in range(data.n_sn):
        o = data.values[i]
        cov = data.covariance[i].copy()
        cov[0, 0] += t["sigma_int"] ** 2

        def logf(u: np.ndarray, i: int = i, o: np.ndarray = o, cov=cov) -> np.ndarray:
            u1, u2 = u[..., 0], u[..., 1]
            m = mu[i] + t["M_B"] + x1_shift(u1)
            m = m + c_shift(u2)
            mean = np.stack([m, u1, u2], axis=-1)
            prior = norm_logpdf(u1, t["x1_mu"], t["x1_sigma"])
            prior = prior + norm_logpdf(u2, t["c_mu"], t["c_sigma"])
            return gauss_logpdf(o - mean, cov) + prior

        box = (
            bounds(o, data.covariance[i], 1, t["x1_mu"], t["x1_sigma"]),
            bounds(o, data.covariance[i], 2, t["c_mu"], t["c_sigma"]),
        )
        out.append(log_integral_2d(logf, box, x1_points, c_points))
    return np.array(out)


def model_logp(
    data: SNData, th: SNTheory, vals: Mapping[str, float], n: int
) -> np.ndarray:
    return obs_logp(build_model(data, th, FlatLambdaCDM(), n_quadrature=n), vals)


def quadratic_x1_case(x1_err: float, n: int) -> np.ndarray:
    data = dataset(12, seed=11, x1_err=x1_err)
    th = theory(Quadratic(), Linear())
    got = model_logp(data, th, values(x1_curvature=X1_CURV), n)
    return np.abs(got - quadratic_x1_reference(data))


def two_quadratic_case(n: int, wide: bool = False) -> np.ndarray:
    # wide: x1 and c errors 10x the defaults, so neither latent is well measured.
    scale = 10.0 if wide else 1.0
    data = dataset(4, seed=12, x1_err=scale * ERRORS["x1"], c_err=scale * ERRORS["c"])
    vals = values(x1_curvature=X1_CURV, c_curvature=C_CURV)
    got = model_logp(data, theory(Quadratic(), Quadratic()), vals, n)

    def x1_shift(u: np.ndarray) -> np.ndarray:
        return Quadratic().magnitude_shift(
            u, slope=TRUTH["x1_slope"], curvature=X1_CURV
        )

    return np.abs(got - two_latent_reference(data, x1_shift, ()))


def broken_quadratic_case(n: int) -> np.ndarray:
    data = dataset(4, seed=13)
    vals = values(
        x1_slope_low_angle=np.arctan(S_LO),
        x1_slope_high_angle=np.arctan(S_HI),
        c_curvature=C_CURV,
    )
    del vals["x1_slope_angle"]
    th = theory(BrokenLinear(break_point=BREAK), Quadratic())
    got = model_logp(data, th, vals, n)
    broken = BrokenLinear(break_point=BREAK)

    def x1_shift(u: np.ndarray) -> np.ndarray:
        return broken.magnitude_shift(u, slope_low=S_LO, slope_high=S_HI)

    return np.abs(got - two_latent_reference(data, x1_shift, (BREAK,)))


def two_broken_case(
    n: int,
    c_err: float = ERRORS["c"],
    c_slopes: tuple[float, float] = (C_LO, C_HI),
    far_side: bool = False,
    x1_slopes: tuple[float, float] = (S_LO, S_HI),
    m_b_push: tuple[float, ...] = (),
) -> np.ndarray:
    # x1 is the closed-form broken latent; the second (c) goes through quadrature.
    c_lo, c_hi = c_slopes
    x_lo, x_hi = x1_slopes
    wide = far_side or m_b_push or x1_slopes != (S_LO, S_HI)
    data = dataset(6 if wide else 4, seed=17, c_err=c_err)
    if m_b_push:  # raw m_B offsets on the first SNe
        mag = data.table["m_B"]
        for i, dm in enumerate(m_b_push):
            mag[i] += dm
        data = SNData(data.table, ["m_B", "x1", "c"], data.covariance)
    if far_side:
        # Push m_B so the c that explains it lies across the break from c's prior and
        # own measurement (both near 0): above it for two SNe, below it for two.
        mag = data.table["m_B"]
        for i, du in ((0, 0.3), (1, 0.6), (2, -0.3), (3, -0.6)):
            mag[i] += c_hi * du if du > 0 else c_lo * du
        data = SNData(data.table, ["m_B", "x1", "c"], data.covariance)
    vals = values(
        x1_slope_low_angle=np.arctan(x_lo),
        x1_slope_high_angle=np.arctan(x_hi),
        c_slope_low_angle=np.arctan(c_lo),
        c_slope_high_angle=np.arctan(c_hi),
    )
    del vals["x1_slope_angle"], vals["c_slope_angle"]
    th = theory(BrokenLinear(break_point=BREAK), BrokenLinear(break_point=C_BREAK))
    got = model_logp(data, th, vals, n)
    x1_broken = BrokenLinear(break_point=BREAK)
    c_broken = BrokenLinear(break_point=C_BREAK)

    def x1_shift(u: np.ndarray) -> np.ndarray:
        return x1_broken.magnitude_shift(u, slope_low=x_lo, slope_high=x_hi)

    def c_shift(u: np.ndarray) -> np.ndarray:
        return c_broken.magnitude_shift(u, slope_low=c_lo, slope_high=c_hi)

    ref = two_latent_reference(data, x1_shift, (BREAK,), c_shift, (C_BREAK,))
    return np.abs(got - ref)


def test_gauss_hermite_integrates_normal_moments():
    x, logw = gauss_hermite(12)
    assert x.dtype == logw.dtype == np.float64
    w = np.exp(logw)
    assert w.sum() == pytest.approx(1.0, abs=1e-14)
    assert (w * x**2).sum() == pytest.approx(1.0, abs=1e-13)
    assert (w * x**4).sum() == pytest.approx(3.0, abs=1e-12)


@pytest.mark.parametrize("x1_err", [0.02, 0.2, 2.0])  # narrow to wide conditional
def test_quadratic_logp_matches_reference(x1_err):
    assert quadratic_x1_case(x1_err, DEFAULT_NODES).max() < 1e-6


@pytest.mark.parametrize("wide", [False, True])
def test_two_quadrature_latents(wide):
    assert two_quadratic_case(DEFAULT_NODES, wide).max() < 1e-6


def test_broken_inside_quadrature():
    assert broken_quadratic_case(DEFAULT_NODES).max() < 1e-6


def test_quadrature_gradient_finite():
    data = dataset(10, seed=14, x1_err=2.0)
    model = Sazerac(data, theory(Quadratic(), Quadratic()), FlatLambdaCDM()).model
    for curv in (0.0, 0.1, 2.0):
        vals = values(x1_curvature=curv, c_curvature=-curv)
        point = to_point(model, vals)
        assert np.all(np.isfinite(obs_logp(model, vals)))
        assert np.all(np.isfinite(model.compile_dlogp()(point)))


def test_marginal_logp_gradient_matches_finite_difference():
    data = dataset(5, seed=18, x1_err=2.0)
    theta = pt.dvector("theta")
    quad = Quadratic()

    def latent(i: int) -> Latent:
        def shift(u: pt.TensorVariable) -> pt.TensorVariable:
            return quad.magnitude_shift(u, slope=theta[i + 2], curvature=theta[i + 3])

        return Latent(theta[i], theta[i + 1], None, shift)

    offset = pt.as_tensor(distmod(data)) + theta[8]
    logp = pt.sum(
        marginal_logp(
            pt.as_tensor(data.values),
            data.covariance,
            offset,
            theta[9],
            [latent(0), latent(4)],
        )
    )
    fn = pytensor.function([theta], [logp, pytensor.grad(logp, theta)])
    # x1 (mu, sigma, slope, curvature), c (mu, sigma, slope, curvature), M_B, sigma_int
    theta0 = np.array([0.1, 1.1, -0.15, 0.08, 0.01, 0.12, 3.0, 2.0, -19.3, 0.12])
    _, grad = fn(theta0)
    h = 1e-5
    fd = np.array(
        [
            (fn(theta0 + h * e)[0] - fn(theta0 - h * e)[0]) / (2 * h)
            for e in np.eye(len(theta0))
        ]
    )
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-5)


def test_quadrature_zero_curvature_equals_linear():
    data = dataset(10, seed=15)
    quad = Sazerac(data, theory(Quadratic(), Linear()), FlatLambdaCDM()).model
    lin = Sazerac(data, theory(Linear(), Linear()), FlatLambdaCDM()).model
    np.testing.assert_allclose(
        obs_logp(quad, values(x1_curvature=0.0)),
        obs_logp(lin, values()),
        rtol=0,
        atol=1e-9,
    )


@pytest.mark.parametrize("c_err", [ERRORS["c"], 0.3])
def test_second_broken_linear_matches_reference(c_err):
    # Quadrature splits at the c break; see the module docstring.
    assert two_broken_case(DEFAULT_NODES, c_err=c_err).max() < 1e-6


@pytest.mark.parametrize("c_slopes", CONTRAST_SLOPES)
def test_second_broken_linear_slope_contrast(c_slopes):
    # Strongly different slopes make the target wider than or shifted from the proposal.
    err = two_broken_case(DEFAULT_NODES, c_err=0.3, c_slopes=c_slopes, far_side=True)
    assert err.max() < 1e-6


@pytest.mark.parametrize(("x1_slopes", "c_slopes", "push"), X1_CONTRAST_CASES)
def test_second_broken_linear_x1_contrast(x1_slopes, c_slopes, push):
    # A closed-form x1 break with very different sides makes the c target a mixture
    # over the two x1 sides; the c windows must cover both. The last SN is the tail
    # SN (x1 = 3.5).
    err = two_broken_case(
        DEFAULT_NODES, c_err=0.3, c_slopes=c_slopes, x1_slopes=x1_slopes, m_b_push=push
    )
    assert err.max() < 1e-6


@pytest.mark.parametrize("b", [10.0, -10.0])
def test_second_break_far_in_tail_equals_linear(b):
    data = dataset(6, seed=19)
    th = theory(BrokenLinear(break_point=BREAK), BrokenLinear())
    model = Sazerac(data, th, FlatLambdaCDM()).model
    # Below a far break the c shift is C_LO u; above it C_HI u + (C_LO - C_HI) b, so
    # M_B absorbs the constant and the reference is linear c at TRUTH's M_B.
    slope, offset = (C_LO, 0.0) if b > 0 else (C_HI, (C_LO - C_HI) * b)
    vals = values(
        x1_slope_low_angle=np.arctan(S_LO),
        x1_slope_high_angle=np.arctan(S_HI),
        c_slope_low_angle=np.arctan(C_LO),
        c_slope_high_angle=np.arctan(C_HI),
        c_break_point=b,
        M_B=TRUTH["M_B"] - offset,
    )
    del vals["x1_slope_angle"], vals["c_slope_angle"]
    got = obs_logp(model, vals)
    assert np.all(np.isfinite(model.compile_dlogp()(to_point(model, vals))))
    lin = theory(BrokenLinear(break_point=BREAK), Linear())
    ref_vals = values(
        x1_slope_low_angle=np.arctan(S_LO),
        x1_slope_high_angle=np.arctan(S_HI),
        c_slope_angle=np.arctan(slope),
    )
    del ref_vals["x1_slope_angle"]
    ref = obs_logp(Sazerac(data, lin, FlatLambdaCDM()).model, ref_vals)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)


def test_logp_continuous_as_break_crosses_window_edge():
    # One broken-linear c integrated by quadrature (no marginal_form) against its own
    # closed form, with the break just inside and just outside each piece's window.
    data = dataset(3, seed=21, c_err=0.3)
    t = TRUTH
    lo_slope, hi_slope = 5.8, 0.3
    b = pt.dscalar("b")
    broken = BrokenLinear()

    def c_latent(quadrature: bool) -> Latent:
        shift = BrokenLinearShift(lo_slope, hi_slope, b)
        if not quadrature:
            return Latent(t["c_mu"], t["c_sigma"], shift)

        def magnitude(u: pt.TensorVariable) -> pt.TensorVariable:
            return broken.magnitude_shift(
                u, slope_low=lo_slope, slope_high=hi_slope, break_point=b
            )

        return Latent(t["c_mu"], t["c_sigma"], None, magnitude, (b,))

    x1 = Latent(t["x1_mu"], t["x1_sigma"], LinearShift(t["x1_slope"]))
    offset = pt.as_tensor(distmod(data) + t["M_B"])
    o = pt.as_tensor(data.values)
    fns = [
        pytensor.function(
            [b],
            marginal_logp(
                o, data.covariance, offset, t["sigma_int"], [x1, c_latent(quad)]
            ),
        )
        for quad in (True, False)
    ]

    # Exact conditional of u_c on each piece (its own slope). The window is
    # clip(mean, piece) +- 10 sd, so it switches at b = mean + 10 sd on the low piece
    # and at b = mean - 10 sd on the high piece, whose shift hi u + (lo - hi) b makes
    # its mean linear in b: mean = m0 - (lo - hi) b g, solved for b below.
    a_x = np.array([t["x1_slope"], 1.0, 0.0])
    e0 = np.array([1.0, 0.0, 0.0])
    edges = []
    for i in range(data.n_sn):
        cov = data.covariance[i] + t["x1_sigma"] ** 2 * np.outer(a_x, a_x)
        cov[0, 0] += t["sigma_int"] ** 2
        prec_r = np.linalg.inv(cov)
        base = np.array(
            [distmod(data)[i] + t["M_B"] + t["x1_slope"] * t["x1_mu"], t["x1_mu"], 0.0]
        )
        for slope in (lo_slope, hi_slope):
            beta = np.array([slope, 0.0, 1.0])
            lam = 1 / t["c_sigma"] ** 2 + beta @ prec_r @ beta
            resid = data.values[i] - base
            m0 = (t["c_mu"] / t["c_sigma"] ** 2 + beta @ prec_r @ resid) / lam
            sd = 1 / np.sqrt(lam)
            if slope == lo_slope:
                edges.append(m0 + 10 * sd)
            else:
                g = beta @ prec_r @ e0 / lam
                edges.append((m0 - 10 * sd) / (1 + (lo_slope - hi_slope) * g))
    for edge in edges:
        for bb in (edge - 1e-7, edge + 1e-7):
            got, ref = fns[0](bb), fns[1](bb)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-6)
        # No jump: across the edge, quadrature changes exactly as the closed form does.
        jump = [f(edge + 1e-7) - f(edge - 1e-7) for f in fns]
        np.testing.assert_allclose(jump[0], jump[1], rtol=0, atol=1e-8)


def test_second_broken_gradient_through_break_matches_finite_difference():
    data = dataset(5, seed=20, c_err=0.3)
    theta = pt.dvector("theta")
    broken = BrokenLinear()

    def c_shift(u: pt.TensorVariable) -> pt.TensorVariable:
        return broken.magnitude_shift(
            u, slope_low=theta[7], slope_high=theta[8], break_point=theta[9]
        )

    x1 = Latent(theta[0], theta[1], BrokenLinearShift(theta[2], theta[3], theta[4]))
    c = Latent(
        theta[5],
        theta[6],
        BrokenLinearShift(theta[7], theta[8], theta[9]),
        c_shift,
        (theta[9],),
    )
    offset = pt.as_tensor(distmod(data)) + theta[10]
    logp = pt.sum(
        marginal_logp(
            pt.as_tensor(data.values), data.covariance, offset, theta[11], [x1, c]
        )
    )
    fn = pytensor.function([theta], [logp, pytensor.grad(logp, theta)])
    # x1 (mu, sigma, low, high, break), c (mu, sigma, low, high, break), M_B, sigma_int
    theta0 = np.array(
        [0.1, 1.1, -0.1, -0.25, 0.4, 0.01, 0.12, 2.5, 4.0, 0.05, -19.3, 0.12]
    )
    _, grad = fn(theta0)
    assert grad[9] != 0.0
    h = 1e-5
    fd = np.array(
        [
            (fn(theta0 + h * e)[0] - fn(theta0 - h * e)[0]) / (2 * h)
            for e in np.eye(len(theta0))
        ]
    )
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-5)


def test_performance_warning_only_for_kink_beside_closed_break():
    data = dataset(4, seed=22)
    with pytest.warns(PerformanceWarning, match=r"\(c\).*\(x1\).*slow"):
        Sazerac(data, theory(BrokenLinear(), BrokenLinear()), FlatLambdaCDM())
    for th in (
        theory(BrokenLinear(), Linear()),
        theory(Quadratic(), Linear()),
        theory(Quadratic(), Quadratic()),
        theory(BrokenLinear(), Quadratic()),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerformanceWarning)
            Sazerac(data, th, FlatLambdaCDM())


def test_two_broken_linear_builds_finite():
    data = dataset(8, seed=16)
    th = theory(BrokenLinear(), BrokenLinear())
    model = Sazerac(data, th, FlatLambdaCDM()).model
    point = model.initial_point()
    assert all(np.all(np.isfinite(x)) for x in model.compile_logp(sum=False)(point))
    assert np.all(np.isfinite(model.compile_dlogp()(point)))


# Short chains can exceed R-hat 1.01; recovery is what this test checks.
@pytest.mark.filterwarnings("ignore::sazerac.diagnostics.ConvergenceWarning")
@pytest.mark.slow
def test_recovers_quadratic_truth():
    data = make_single_population(500, seed=21, truth=QUAD_TRUTH, x1_shift=Quadratic())
    th = theory(Quadratic(), Linear())
    s = Sazerac(data, th, FlatLambdaCDM())
    idata = s.sample(draws=500, tune=500, chains=2, random_seed=4)
    post = idata.posterior
    for k in ("x1_curvature", "M_B", "x1_slope"):
        diff = abs(float(post[k].median()) - QUAD_TRUTH[k])
        assert diff < 4 * float(post[k].std()), k
    theory_back, cosmo = model_from_spec(json.loads(idata.attrs["sazerac_spec"]))
    assert model_to_spec(theory_back, cosmo) == model_to_spec(th, FlatLambdaCDM())
