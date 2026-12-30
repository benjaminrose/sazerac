"""Build the PyMC model whose per-SN likelihood is marginal over latent true values
and population membership."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import product
from typing import Any

import numpy as np
import pymc as pm
import pytensor
import pytensor.tensor as pt
from pymc.distributions.dist_math import normal_lcdf
from pytensor.tensor import TensorVariable
from pytensor.tensor.linalg import cholesky, solve_triangular

from sazerac.components import Component
from sazerac.cosmology import Cosmology
from sazerac.diagnostics import PerformanceWarning
from sazerac.populations import GaussianForm, GaussianMixtureForm, Population
from sazerac.priors import Normal, Prior, TanAngle, ordered_normal
from sazerac.quadrature import gauss_hermite
from sazerac.sndata import SNData
from sazerac.sntheory import SNTheory
from sazerac.standardizations import BrokenLinearShift, LinearShift, Standardization

__all__ = [
    "DEFAULT_NODES",
    "Latent",
    "build_model",
    "check_observables",
    "component_logps",
    "component_names",
    "marginal_logp",
    "ordered_means",
    "parameter_groups",
    "parameter_priors",
]

_LOG_2PI = math.log(2.0 * math.pi)
# Half-width, in standard deviations of a piece's own conditional, of its window.
_KINK_RANGE = 10.0
# Linearization points stay this far inside a piece, so the slope is the piece's own.
_KINK_EPS = 1e-6
OUTLIER = "outlier"
DEFAULT_NODES = 32
"""Quadrature nodes per numerically integrated latent, or per piece between its kinks
(set by the accuracy tests in ``tests/test_quadrature.py``)."""


@dataclass(frozen=True)
class Latent:
    """A Gaussian latent true value and the shift it adds to the magnitude.

    ``shift`` is the closed form, or None when ``magnitude_shift`` must be integrated;
    ``kinks`` are true values where ``magnitude_shift`` is not smooth.
    """

    mean: Any
    sigma: Any
    shift: LinearShift | BrokenLinearShift | None
    magnitude_shift: Callable[[Any], Any] | None = None
    kinks: tuple[Any, ...] = ()


def check_observables(data: SNData, theory: SNTheory) -> tuple[str, ...]:
    """Return the model's observable order, raising if the data lacks one."""
    needed = (theory.magnitude, *theory.standardized_observables())
    missing = [o for o in needed if o not in data.observables]
    if missing:
        raise ValueError(
            f"Observable(s) {missing} used by the theory are not in the data; "
            f"available observables: {list(data.observables)}"
        )
    return needed


def component_names(theory: SNTheory) -> tuple[str, ...]:
    """Return the names of the mixture components: the populations, then "outlier"."""
    names = tuple(theory.resolved())
    return names if theory.outliers is False else (*names, OUTLIER)


@dataclass(frozen=True)
class _Part:
    """A component that a population uses for one observable, and its parameters.

    ``names`` maps the component's parameters to model names; ``population`` is None
    for a component shared through the theory.
    """

    component: Component
    names: Mapping[str, str]
    population: str | None


def _parts(theory: SNTheory, population: str) -> dict[str, tuple[_Part, _Part | None]]:
    """Return a population's distribution and standardization per observable."""
    resolved = theory.resolved()[population]

    def part(obs: str, key: str) -> _Part | None:
        if key not in resolved:
            return None
        component, own = resolved[key]
        suffix = f"_{population}" if own else ""
        names = {p: f"{obs}_{p}{suffix}" for p in component.resolved_priors()}
        return _Part(component, names, population if own else None)

    out: dict[str, tuple[_Part, _Part | None]] = {}
    for obs in theory.standardized_observables():
        distribution = part(obs, obs)
        assert distribution is not None
        out[obs] = (distribution, part(obs, f"{obs}_slope"))
    return out


def ordered_means(theory: SNTheory) -> tuple[str, tuple[str, ...]] | None:
    """Return the ordered vector's name and the population means it holds, if any."""
    if theory.order_by is None or len(theory.populations) < 2:
        return None
    means, locations = [], []
    for population in theory.resolved():
        part = _parts(theory, population)[theory.order_by][0]
        assert isinstance(part.component, Population)
        assert part.component.location is not None
        locations.append(part.component.location)
        means.append(part.names[part.component.location])
    return f"{theory.order_by}_{locations[0]}_ordered", tuple(means)


def _parameters(
    theory: SNTheory, cosmology: Cosmology
) -> tuple[dict[str, Prior], dict[str, str]]:
    """Return every parameter's prior and group label, rejecting repeated names."""
    out: dict[str, Prior] = {}
    owners: dict[str, str] = {}
    groups: dict[str, str] = {}

    def claim(key: str, owner: str) -> None:
        if key in owners:
            raise ValueError(
                f"Parameter name {key!r} is declared by both {owners[key]} and "
                f"{owner}; rename one of the parameters or populations"
            )
        owners[key] = owner

    def add(priors: Mapping[str, Prior], owner: str, group: str) -> None:
        for key, prior in priors.items():
            claim(key, owner)
            if isinstance(prior, TanAngle):
                claim(f"{key}_angle", owner)
            out[key] = prior
            groups[key] = group

    intrinsic = "Intrinsic SN"
    add({"M_B": theory.absolute_magnitude}, "the absolute magnitude", intrinsic)
    add({"sigma_int": theory.dispersion}, "the intrinsic dispersion", intrinsic)
    name = type(cosmology).__name__
    add(cosmology.resolved_priors(), f"cosmology {name}", f"Cosmology: {name}")

    if len(theory.populations) > 1:
        add({"fraction": theory.fractions}, "the population fractions", "Populations")
    order = ordered_means(theory)
    if order is not None:
        claim(order[0], f"the order of the {theory.order_by} means")
        groups[order[0]] = "Populations"
    for population in theory.populations:
        if population.magnitude_offset is not None:
            add(
                {f"M_B_offset_{population.name}": population.magnitude_offset},
                f"the magnitude offset of population {population.name!r}",
                f"Population: {population.name}",
            )

    parts = {name: _parts(theory, name) for name in theory.resolved()}
    shared_done = set()
    for obs in theory.standardized_observables():
        for population_parts in parts.values():
            for role, part in zip(
                ("population", "standardization"), population_parts[obs], strict=True
            ):
                if part is None:
                    continue
                if part.population is None and (obs, role) in shared_done:
                    continue  # another population already added this shared one
                name = type(part.component).__name__
                owner = f"{role} {name} on {obs!r}"
                group = f"{obs} {role}: {name}"
                if part.population is None:
                    shared_done.add((obs, role))
                else:
                    owner += f" of population {part.population!r}"
                    group = f"Population: {part.population}"
                priors = part.component.resolved_priors()
                add({part.names[p]: v for p, v in priors.items()}, owner, group)
    if theory.outliers is not False:
        priors = {
            f"{OUTLIER}_{p}": v for p, v in theory.outliers.resolved_priors().items()
        }
        for obs, prior in theory.outlier_widths().items():
            priors[_outlier_width(obs)] = prior
        add(priors, "the outliers", "Outliers")
    return out, groups


def _outlier_width(obs: str) -> str:
    """Return the name of the outliers' width parameter in an observable."""
    return f"{OUTLIER}_{obs}_sigma"


def parameter_priors(theory: SNTheory, cosmology: Cosmology) -> dict[str, Prior]:
    """Return every model parameter name with its prior, in creation order.

    Raises ``ValueError`` when two components would create the same parameter name.
    """
    return _parameters(theory, cosmology)[0]


def parameter_groups(theory: SNTheory, cosmology: Cosmology) -> dict[str, str]:
    """Return every model parameter name with its role label, in creation order."""
    return _parameters(theory, cosmology)[1]


def _unit(d: int, k: int) -> np.ndarray:
    e = np.zeros(d)
    e[k] = 1.0
    return e


def _whiten(linv: TensorVariable, r: TensorVariable) -> TensorVariable:
    """Return ``L^-1 r`` for ``r`` of shape (n_sn, n_nodes, D), given (n_sn, D, D)."""
    return r @ pt.swapaxes(linv, -1, -2)


def _linear_marginal(
    cov: np.ndarray,
    offset: TensorVariable,
    sigma_int: TensorVariable,
    terms: Sequence[tuple[int, Any, Any, Any]],
) -> tuple[Any, TensorVariable, TensorVariable]:
    """Return the mean (n_sn, D), Cholesky factor and its inverse after marginalizing.

    ``terms`` holds (latent index, mean, sigma, slope) of each linearly entering latent.
    """
    d = cov.shape[-1]
    e0 = _unit(d, 0)
    alpha: Any = offset[:, None] * e0
    s_pop = sigma_int**2 * pt.as_tensor(np.outer(e0, e0))
    for k, mean, sigma, slope in terms:
        a_k = pt.as_tensor(e0) * slope + _unit(d, k + 1)
        s_pop = s_pop + sigma**2 * pt.outer(a_k, a_k)
        alpha = alpha + mean * a_k
    chol = cholesky(pt.as_tensor(cov) + s_pop[None, :, :])
    eye = pt.as_tensor(np.broadcast_to(np.eye(d), cov.shape))
    return alpha, chol, solve_triangular(chol, eye, lower=True)


def _closed_form_logp(
    o: TensorVariable,
    cov: np.ndarray,
    offset: TensorVariable,
    sigma_int: TensorVariable,
    latents: Sequence[Latent],
    fixed: Mapping[int, tuple[TensorVariable, TensorVariable]],
) -> TensorVariable:
    """Return the (n_sn, n_nodes) log-likelihood with ``fixed`` latents held at nodes.

    ``fixed`` maps a latent index to its (n_sn, n_nodes) values and magnitude shifts;
    every other latent is linear or the single broken-linear one, marginalized exactly.
    """
    d = len(latents) + 1
    e0 = _unit(d, 0)
    free = [k for k in range(len(latents)) if k not in fixed]
    broken = [k for k in free if isinstance(latents[k].shift, BrokenLinearShift)]
    assert len(broken) <= 1

    # Marginalize every linear latent: o | (broken, fixed latents) ~ N(alpha, sigma_r).
    terms = []
    for k in free:
        lat = latents[k]
        if k not in broken:
            assert isinstance(lat.shift, LinearShift)
            terms.append((k, lat.mean, lat.sigma, lat.shift.slope))
    alpha, chol, linv = _linear_marginal(cov, offset, sigma_int, terms)
    alpha = alpha[:, None, :]
    for k, (value, shift) in fixed.items():
        alpha = alpha + shift[..., None] * e0 + value[..., None] * _unit(d, k + 1)
    half_logdet = pt.sum(pt.log(pt.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    half_logdet = half_logdet[:, None]
    resid = o[:, None, :] - alpha

    if not broken:
        w = _whiten(linv, resid)
        return -0.5 * (d * _LOG_2PI + pt.sum(w**2, axis=-1)) - half_logdet

    j = broken[0] + 1
    lat = latents[broken[0]]
    assert isinstance(lat.shift, BrokenLinearShift)
    mu_j, var_j = lat.mean, lat.sigma**2
    b = lat.shift.break_point
    pieces = (
        (lat.shift.slope_low, pt.zeros(()), -1.0),
        (lat.shift.slope_high, (lat.shift.slope_low - lat.shift.slope_high) * b, 1.0),
    )
    terms = []
    for slope, m_offset, side in pieces:
        beta = pt.as_tensor(e0) * slope + _unit(d, j)
        v = pt.sum(linv * beta, axis=-1)[:, None, :]
        w = _whiten(linv, resid - pt.as_tensor(e0) * m_offset - beta * mu_j)
        q = pt.sum(v**2, axis=-1)  # beta' Sigma_r^-1 beta
        t = pt.sum(v * w, axis=-1)  # beta' Sigma_r^-1 (o - mean_p)
        denom = 1.0 + var_j * q
        # log N(o; mean_p, Sigma_r + var_j beta beta') via Sherman-Morrison.
        log_norm = (
            -0.5 * (d * _LOG_2PI + pt.sum(w**2, axis=-1) - var_j * t**2 / denom)
            - half_logdet
            - 0.5 * pt.log(denom)
        )
        lam = 1.0 / var_j + q
        m_post = mu_j + t / lam  # mean of u_j | o on this piece
        # low piece: P(u < b) = Phi((b - m) sqrt(lam)); high piece: Phi((m - b) ...)
        z = side * (m_post - b) * pt.sqrt(lam)
        terms.append(log_norm + normal_lcdf(0.0, 1.0, z))
    return pt.logaddexp(terms[0], terms[1])


def _proposal(
    o: TensorVariable,
    cov: np.ndarray,
    offset: TensorVariable,
    sigma_int: TensorVariable,
    latents: Sequence[Latent],
    quad: Sequence[int],
    piece: Mapping[int, tuple[Any, Any]] | None = None,
    side: str | None = None,
) -> tuple[TensorVariable, TensorVariable, TensorVariable]:
    """Return the joint Gaussian conditional of the ``quad`` latents given an SN's data.

    Returns the mean (n_sn, Q), the lower Cholesky factor L of the covariance
    (n_sn, Q, Q) and log det L (n_sn,). ``piece`` maps a latent to (low, high) bounds
    that its linearization point is kept inside. ``side`` ("low" or "high") gives a
    closed-form broken-linear latent that side's exact linear shift instead of its mean
    slope.
    """
    d = len(latents) + 1
    e0 = _unit(d, 0)
    # Other latents enter linearly; a broken-linear one uses its mean slope, or with
    # ``side`` that side's slope and constant, here only.
    terms = []
    for k, lat in enumerate(latents):
        if k in quad:
            continue
        if isinstance(lat.shift, BrokenLinearShift):
            low, high = lat.shift.slope_low, lat.shift.slope_high
            if side is None:
                slope = (low + high) / 2
            elif side == "low":
                slope = low
            else:
                slope = high
                offset = offset + (low - high) * lat.shift.break_point
        else:
            assert isinstance(lat.shift, LinearShift)
            slope = lat.shift.slope
        terms.append((k, lat.mean, lat.sigma, slope))
    alpha, _, linv = _linear_marginal(cov, offset, sigma_int, terms)

    # Linearize each shift about the latent's prior-times-own-measurement mean.
    columns, prior_mean, prior_prec = [], [], []
    for k in quad:
        lat = latents[k]
        assert lat.magnitude_shift is not None
        var_meas = cov[:, k + 1, k + 1]
        prec = 1.0 / lat.sigma**2 + 1.0 / var_meas
        u0 = (lat.mean / lat.sigma**2 + o[:, k + 1] / var_meas) / prec
        if piece is not None and k in piece:
            low, high = piece[k]
            u0 = pt.clip(u0, low + _KINK_EPS, high - _KINK_EPS)
        shift0 = lat.magnitude_shift(u0)
        d_shift: Any = pytensor.grad(pt.sum(shift0), u0)
        alpha = alpha + (shift0 - d_shift * u0)[:, None] * e0
        columns.append(d_shift[:, None] * e0 + _unit(d, k + 1))
        prior_mean.append(lat.mean * pt.ones_like(u0))
        prior_prec.append(pt.ones_like(u0) / lat.sigma**2)
    b = pt.stack(columns, axis=-1)  # (n_sn, D, Q)
    w = linv @ b
    r = pt.sum(linv * (o - alpha)[:, None, :], axis=-1)
    p0 = pt.stack(prior_prec, axis=-1)
    precision = pt.sum(w[:, :, :, None] * w[:, :, None, :], axis=1)
    precision = precision + p0[:, :, None] * np.eye(len(quad))
    h = p0 * pt.stack(prior_mean, axis=-1) + pt.sum(w * r[:, :, None], axis=1)
    chol = cholesky(precision)
    eye = pt.as_tensor(
        np.broadcast_to(np.eye(len(quad)), (cov.shape[0], len(quad), len(quad)))
    )
    chol_inv = solve_triangular(chol, eye, lower=True)
    covariance = pt.swapaxes(chol_inv, -1, -2) @ chol_inv
    mean = pt.sum(covariance * h[:, None, :], axis=-1)
    log_det = -pt.sum(pt.log(pt.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    return mean, cholesky(covariance), log_det


def marginal_logp(
    o: TensorVariable,
    cov: np.ndarray,
    offset: TensorVariable,
    sigma_int: TensorVariable,
    latents: Sequence[Latent],
    n_quadrature: int = DEFAULT_NODES,
) -> TensorVariable:
    """Return the per-SN log-likelihood of ``o`` marginalized over Gaussian latents.

    ``o`` is (n_sn, K+1) with the magnitude first; ``offset`` is mu(z) + M_B. Linear
    and the first broken-linear latent are exact; the rest use Gauss-Hermite quadrature.
    A latent with kinks (such as a second broken-linear one) is split at them; each
    piece gets Gauss-Legendre nodes on +-10 sds of its own linearized conditional. With
    a closed-form broken-linear latent as well, each piece is covered once per side of
    that break (three segments per piece), which bounds both sides' mass but makes
    this case comparatively slow (``build_model`` warns with ``PerformanceWarning``).
    """
    broken = [
        k for k, lat in enumerate(latents) if isinstance(lat.shift, BrokenLinearShift)
    ]
    quad = [k for k, lat in enumerate(latents) if lat.shift is None or k in broken[1:]]
    if not quad:
        return _closed_form_logp(o, cov, offset, sigma_int, latents, {})[:, 0]
    for k in quad:
        if latents[k].magnitude_shift is None:
            raise ValueError(f"Latent {k} needs magnitude_shift for quadrature")

    # Tensor-product grid on the joint conditional of the quadrature latents given all
    # of the SN's data, u = mean + L x with L lower triangular, built one latent at a
    # time so a kink in u_q is a cut in x_q given the earlier x. Log-weights carry the
    # exact prior-to-proposal density ratio, so this is quadrature of the true integral.
    mean, chol, log_det = _proposal(o, cov, offset, sigma_int, latents, quad)
    # For a latent with kinks: its pieces (low, high) in u and, per piece, the joint
    # conditional linearized with that piece's own slope, once per side of a
    # closed-form broken-linear latent (whose two sides make the target a mixture).
    has_broken = any(
        isinstance(lat.shift, BrokenLinearShift)
        for k, lat in enumerate(latents)
        if k not in quad
    )
    sides = ["low", "high"] if has_broken else [None]
    pieces: dict[int, list[tuple[Any, Any]]] = {}
    piece_proposals: dict[int, list[list[tuple[Any, Any]]]] = {}
    for k in quad:
        if not latents[k].kinks:
            continue
        cuts = [pt.as_tensor(c, dtype="float64") for c in latents[k].kinks]
        if len(cuts) > 1:
            ordered = pt.sort(pt.stack(cuts))
            cuts = [ordered[i] for i in range(len(cuts))]
        ends = [pt.as_tensor(-np.inf), *cuts, pt.as_tensor(np.inf)]
        pieces[k] = list(zip(ends[:-1], ends[1:], strict=True))
        piece_proposals[k] = [
            [
                _proposal(o, cov, offset, sigma_int, latents, quad, {k: p}, s)[:2]
                for s in sides
            ]
            for p in pieces[k]
        ]
    x_gh, logw_gh = gauss_hermite(n_quadrature)
    gh_term = logw_gh + 0.5 * x_gh**2 + 0.5 * _LOG_2PI  # log of w e^{x^2/2} sqrt(2 pi)
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_quadrature)
    n_sn = o.shape[0]
    xs: list[Any] = []  # standardized coordinates of earlier latents, (n_sn, G)
    log_weight: Any = log_det[:, None]
    g = 1  # grid size so far
    for q, k in enumerate(quad):
        lat = latents[k]
        centre = mean[:, q, None] + sum(
            (chol[:, q, r, None] * xs[r] for r in range(q)), pt.zeros((1, 1))
        )
        scale = chol[:, q, q, None, None]
        if not lat.kinks:
            x_q = pt.as_tensor(x_gh)[None, None, :]
            term = pt.as_tensor(gh_term)[None, None, :]
        else:
            # Each piece between kinks gets Gauss-Legendre nodes on a window of
            # +-_KINK_RANGE sds of its own conditional (slope of that piece), centred
            # on its mean clipped into the piece, so a target that is wider than or
            # shifted from the proposal is still covered and resolved. With a
            # closed-form broken-linear latent the window is the union over its two
            # sides, so it bounds the mass of both mixture components.
            u_prev = [
                mean[:, r, None]
                + sum((chol[:, r, s, None] * xs[s] for s in range(r + 1)), 0.0)
                for r in range(q)
            ]
            lows, highs = [], []
            for (p_low, p_high), per_side in zip(
                pieces[k], piece_proposals[k], strict=True
            ):
                side_lows, side_highs = [], []
                for p_mean, p_chol in per_side:
                    z: list[Any] = []
                    for r in range(q):  # condition the piece's Gaussian on earlier u
                        acc = u_prev[r] - p_mean[:, r, None]
                        acc = acc - sum(
                            (p_chol[:, r, s, None] * z[s] for s in range(r)), 0.0
                        )
                        z.append(acc / p_chol[:, r, r, None])
                    p_centre = p_mean[:, q, None] + sum(
                        (p_chol[:, q, r, None] * z[r] for r in range(q)),
                        pt.zeros((1, 1)),
                    )
                    p_sd = p_chol[:, q, q, None]
                    c = pt.clip(p_centre, p_low, p_high)
                    side_lows.append(pt.maximum(p_low, c - _KINK_RANGE * p_sd))
                    side_highs.append(pt.minimum(p_high, c + _KINK_RANGE * p_sd))
                if len(side_lows) == 1:
                    lows.append(side_lows[0])
                    highs.append(side_highs[0])
                else:
                    # Cover the union with the segments between the sorted window
                    # ends, so each side's window keeps its own resolution.
                    ends = pt.sort(pt.stack(side_lows + side_highs, axis=-1), axis=-1)
                    for i in range(2 * len(side_lows) - 1):
                        lows.append(ends[..., i])
                        highs.append(ends[..., i + 1])
            lo = (pt.stack(lows, axis=-1) - centre[..., None]) / scale
            hi = (pt.stack(highs, axis=-1) - centre[..., None]) / scale
            half = pt.broadcast_to((hi - lo) / 2, (n_sn, g, len(lows)))
            mid = pt.broadcast_to((hi + lo) / 2, (n_sn, g, len(lows)))
            # (n_sn, G, pieces * nodes); an empty window gets a negligible weight.
            x_q = (mid[..., None] + half[..., None] * x_gl).reshape((n_sn, g, -1))
            log_half = pt.log(pt.maximum(half, 1e-300))
            term = (log_half[..., None] + np.log(w_gl)).reshape((n_sn, g, -1))
        segments = 1 if not lat.kinks else (2 * len(sides) - 1)
        m = n_quadrature * (len(lat.kinks) + 1) * segments
        full = (n_sn, g, m)

        def expand(a: Any, full: tuple[Any, ...] = full) -> Any:
            return pt.broadcast_to(a, full).reshape((n_sn, -1))

        xs = [expand(x[:, :, None]) for x in xs] + [expand(x_q)]
        log_weight = expand(log_weight[:, :, None] + term)
        g *= m
    fixed = {}
    for q, k in enumerate(quad):
        lat = latents[k]
        u = mean[:, q, None] + sum(
            (chol[:, q, r, None] * xs[r] for r in range(q + 1)), pt.zeros((1, 1))
        )
        log_weight = log_weight + (
            -0.5 * ((u - lat.mean) / lat.sigma) ** 2
            - pt.log(lat.sigma)
            - 0.5 * _LOG_2PI
        )
        assert lat.magnitude_shift is not None
        fixed[k] = (u, lat.magnitude_shift(u))
    node_logp = _closed_form_logp(o, cov, offset, sigma_int, latents, fixed)
    return pt.logsumexp(node_logp + log_weight, axis=-1)


_SLOW_CASE = "({}) numerically alongside a closed-form broken-linear one ({}){}"
_SLOW_KINKS = (
    "Model integrates a kinked standardization {cases}, as with two BrokenLinear "
    "standardizations. Every piece of the kinked latent is integrated separately for "
    "each side of the closed-form break, so logp+grad is comparatively slow: "
    "{note}"
)
_SLOW_NOTE = (
    "about 1.35 s per call at 15,000 SNe on an Apple M2 Pro, about 40x a model with "
    "one broken-linear standardization (33 ms) and about 55x an all-linear one (25 ms),"
    " for each such population and each of its Gaussian terms."
)


def _warn_if_slow(theory: SNTheory, latents: Mapping[str, Sequence[Latent]]) -> None:
    """Warn (``PerformanceWarning``) for a kinked quadrature latent beside a break."""
    observables = theory.standardized_observables()
    slow: list[str] = []
    for population, lats in latents.items():
        closed: list[str] = []
        kinked: list[str] = []
        for obs, lat in zip(observables, lats, strict=True):
            broken = isinstance(lat.shift, BrokenLinearShift)
            if broken and not closed:
                closed.append(obs)
            elif (lat.shift is None or broken) and lat.kinks:
                kinked.append(obs)
        if closed and kinked:
            where = f" in population {population!r}" if theory.populations else ""
            slow.append(_SLOW_CASE.format(", ".join(kinked), closed[0], where))
    if slow:
        warnings.warn(
            _SLOW_KINKS.format(cases="; ".join(slow), note=_SLOW_NOTE),
            PerformanceWarning,
            stacklevel=3,
        )


def _terms(
    theory: SNTheory, population: str, params: Mapping[str, Any]
) -> list[tuple[Any, list[Latent]]]:
    """Return a population's Gaussian terms as (log weight, latents), one latent per
    standardized observable; the log weight is None without a mixture form."""
    per_observable = []
    for obs, (distribution, standardization) in _parts(theory, population).items():
        assert isinstance(distribution.component, Population)
        form = distribution.component.form(
            **{p: params[n] for p, n in distribution.names.items()}
        )
        if isinstance(form, GaussianForm):
            gaussians = [(None, form.mean, form.sigma)]
        elif isinstance(form, GaussianMixtureForm):
            gaussians = [
                (pt.log(pt.as_tensor(w, dtype="float64")), mean, sigma)
                for w, mean, sigma in zip(
                    form.weights, form.means, form.sigmas, strict=True
                )
            ]
        else:
            raise NotImplementedError(
                f"Population for {obs!r} returned {type(form).__name__}; "
                "only GaussianForm and GaussianMixtureForm are supported"
            )
        shift: LinearShift | BrokenLinearShift | None = LinearShift(0.0)
        magnitude: Callable[[Any], Any] | None = None
        kinks: tuple[Any, ...] = ()
        if standardization is not None:
            std = standardization.component
            assert isinstance(std, Standardization)
            own = {p: params[n] for p, n in standardization.names.items()}
            shift = std.marginal_form(**own)
            magnitude = partial(std.magnitude_shift, **own)
            kinks = tuple(std.kinks(**own))
        per_observable.append(
            [
                (
                    log_weight,
                    Latent(
                        pt.as_tensor(mean, dtype="float64"),
                        pt.as_tensor(sigma, dtype="float64"),
                        shift,
                        magnitude,
                        kinks,
                    ),
                )
                for log_weight, mean, sigma in gaussians
            ]
        )
    terms: list[tuple[Any, list[Latent]]] = []
    for choice in product(*per_observable):
        logs: list[Any] = [
            log_weight for log_weight, _ in choice if log_weight is not None
        ]
        terms.append((sum(logs) if logs else None, [lat for _, lat in choice]))
    return terms


def component_logps(
    o: TensorVariable,
    cov: np.ndarray,
    offset: TensorVariable,
    params: Mapping[str, TensorVariable],
    theory: SNTheory,
    n_quadrature: int = DEFAULT_NODES,
) -> TensorVariable:
    """Return the (n_sn, n_components) log-likelihood terms, fractions included.

    Their log-sum-exp over components is each SN's log-likelihood. ``params`` maps model
    parameter names to values, and ``offset`` is mu(z) + M_B.
    """
    columns = []
    for name in theory.resolved():
        shift = params.get(f"M_B_offset_{name}")
        total = offset if shift is None else offset + shift
        values = []
        for log_weight, latents in _terms(theory, name, params):
            value = marginal_logp(
                o, cov, total, params["sigma_int"], latents, n_quadrature
            )
            values.append(value if log_weight is None else value + log_weight)
        columns.append(
            values[0]
            if len(values) == 1
            else pt.logsumexp(pt.stack(values, axis=1), axis=1)
        )
    out = pt.stack(columns, axis=1)
    if len(columns) > 1:
        out = out + pt.log(params["fraction"])
    if theory.outliers is False:
        return out
    # Unstandardized and centered on zero, with a width of its own for sigma_int.
    latents = [
        Latent(pt.zeros(()), params[_outlier_width(obs)], LinearShift(0.0))
        for obs in theory.standardized_observables()
    ]
    outlier = marginal_logp(o, cov, offset, params[f"{OUTLIER}_sigma"], latents)
    fraction = params[f"{OUTLIER}_fraction"]
    outlier = outlier + pt.log(fraction)
    return pt.concatenate([out + pt.log1p(-fraction), outlier[:, None]], axis=1)


def _draw_shift(
    theory: SNTheory,
    population: str,
    params: Mapping[str, np.ndarray],
    rng: np.random.Generator,
    shape: tuple[int, ...],
) -> np.ndarray:
    """Draw magnitude shifts of SNe in a population from its latent true values."""
    out = np.zeros(shape) + params.get(f"M_B_offset_{population}", 0.0)

    def flat(value: np.ndarray) -> Any:
        """Return a float, or one value per draw if the parameter is batched."""
        value = np.asarray(value)
        if value.size == 1:
            return value.item()
        return np.broadcast_to(value, shape).ravel()

    for distribution, standardization in _parts(theory, population).values():
        if standardization is None:
            continue
        assert isinstance(distribution.component, Population)
        assert isinstance(standardization.component, Standardization)
        true_value = distribution.component.draw(
            rng,
            math.prod(shape),
            **{p: flat(params[n]) for p, n in distribution.names.items()},
        ).reshape(shape)
        out = out + standardization.component.magnitude_shift(
            true_value, **{p: params[n] for p, n in standardization.names.items()}
        )
    return out


def build_model(
    data: SNData,
    theory: SNTheory,
    cosmology: Cosmology,
    name: str = "sazerac",
    n_quadrature: int = DEFAULT_NODES,
) -> pm.Model:
    """Build a model with one marginal likelihood term per SN.

    The observed value of ``"obs"`` is the magnitude column, but each pointwise term is
    the full per-SN marginal over all observables (stored as data ``"observations"``)
    and mixture components (populations and outliers). ``name`` labels the analysis; it
    is not used as a PyMC name prefix.
    ``n_quadrature`` is the node count per numerically integrated latent (per piece
    between kinks for a latent with kinks).

    A draw of ``"obs"`` is from the marginal of m_B under the declared model, not
    conditioned on the observed x1 and c (or other standardized observables). Do not
    pair a drawn m_B with them: the standardization trend would look washed out.
    """
    observables = check_observables(data, theory)
    theory.check_identified()
    idx = [data.observables.index(o) for o in observables]
    values = np.asarray(data.values[:, idx], dtype=float)
    cov = np.asarray(data.covariance[:, idx][:, :, idx], dtype=float)
    populations = tuple(theory.resolved())
    several = len(populations) > 1
    mixture = len(component_names(theory)) > 1

    coords = {"sn": np.arange(data.n_sn), "observable": list(observables)}
    if several:
        coords["population"] = list(populations)
    with pm.Model(coords=coords) as model:
        observations = pm.Data("observations", values, dims=("sn", "observable"))
        params = _create_parameters(theory, cosmology)
        # Kinks and closed forms are the same in every Gaussian term, so one will do.
        _warn_if_slow(theory, {p: _terms(theory, p, params)[0][1] for p in populations})

        cosmo = {p: params[p] for p in cosmology.resolved_priors()}
        offset = cosmology.distmod(data.z, **cosmo) + params["M_B"]

        # Every tensor the marginal needs is a CustomDist parameter: the offset, the
        # named parameters that are not already part of it, and the other observables.
        names = [n for n in params if n != "M_B" and n not in cosmo]

        def logp(value: TensorVariable, *args: TensorVariable) -> TensorVariable:
            off, *named, others = args
            o = pt.concatenate([value[:, None], others], axis=1)
            # An offset of +inf marks an impossible universe: zero likelihood. The
            # marginal gets a finite stand-in, so no NaN reaches the gradient. Any
            # other non-finite offset is an error in the cosmology and stays visible.
            impossible = pt.eq(off, np.inf)
            off = pt.switch(impossible, 0.0, off)
            by_name = dict(zip(names, named, strict=True))
            terms = component_logps(o, cov, off, by_name, theory, n_quadrature)
            per_sn = pt.logsumexp(terms, axis=1) if mixture else terms[:, 0]
            return pt.switch(impossible, -np.inf, per_sn)

        def random(
            *args: np.ndarray,
            rng: np.random.Generator,
            size: tuple[int, ...] | None,
        ) -> np.ndarray:
            """Draw magnitudes from their marginal; observed others are not used."""
            off, *named, _ = args
            by_name = dict(zip(names, named, strict=True))
            shape = (data.n_sn,) if size is None else tuple(size)
            magnitude = off + rng.normal(0.0, by_name["sigma_int"], shape)
            shifts = [_draw_shift(theory, p, by_name, rng, shape) for p in populations]
            if several:
                edges = np.cumsum(by_name["fraction"], axis=-1)[..., :-1]
                chosen = np.sum(rng.random(shape)[..., None] > edges, axis=-1)
                magnitude = magnitude + np.take_along_axis(
                    np.stack(shifts, axis=-1), chosen[..., None], axis=-1
                ).squeeze(-1)
            else:
                magnitude = magnitude + shifts[0]
            if theory.outliers is not False:
                scatter = rng.normal(0.0, by_name[f"{OUTLIER}_sigma"], shape)
                is_outlier = rng.random(shape) < by_name[f"{OUTLIER}_fraction"]
                magnitude = np.where(is_outlier, off + scatter, magnitude)
            return magnitude + rng.normal(0.0, np.sqrt(cov[:, 0, 0]), shape)

        # The observed value is the magnitude column, so "obs" has dims ("sn",) and one
        # pointwise term per SN; the other observables are its last parameter.
        shapes = ["(p)" if several and n == "fraction" else "()" for n in names]
        pm.CustomDist(
            "obs",
            pt.as_tensor(offset, dtype="float64"),
            *(params[n] for n in names),
            observations[:, 1:],
            logp=logp,
            random=random,
            signature=",".join(["()", *shapes, "(k)"]) + "->()",
            observed=values[:, 0],
            dims="sn",
        )
    return model


def _create_parameters(
    theory: SNTheory, cosmology: Cosmology
) -> dict[str, TensorVariable]:
    """Create every parameter in the active model and return them by name.

    Ordered population means are entries of one increasing vector.
    """
    priors = parameter_priors(theory, cosmology)
    order = ordered_means(theory)
    entries: dict[str, TensorVariable] = {}
    params: dict[str, TensorVariable] = {}
    for name, prior in priors.items():
        if name in entries:
            params[name] = pm.Deterministic(name, entries[name])
        elif name == "fraction" and len(theory.populations) > 1:
            params[name] = prior.to_pymc(name, dims="population")
            if order is not None:
                vector_name, means = order
                normals = [p for m in means if isinstance(p := priors[m], Normal)]
                vector = ordered_normal(vector_name, normals, dims="population")
                entries = {mean: vector[k] for k, mean in enumerate(means)}
        else:
            params[name] = prior.to_pymc(name)
    return params
