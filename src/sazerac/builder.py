"""Build the PyMC model whose per-SN likelihood is marginal over latent true values."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.distributions.dist_math import normal_lcdf
from pytensor.tensor import TensorVariable
from pytensor.tensor.linalg import cholesky, solve_triangular

from sazerac.cosmology import Cosmology
from sazerac.populations import GaussianForm, Population
from sazerac.priors import Prior
from sazerac.quadrature import gauss_hermite
from sazerac.sndata import SNData
from sazerac.sntheory import SNTheory
from sazerac.standardizations import BrokenLinearShift, LinearShift, Standardization

__all__ = [
    "DEFAULT_NODES",
    "Latent",
    "build_model",
    "check_observables",
    "marginal_logp",
    "parameter_priors",
]

_LOG_2PI = math.log(2.0 * math.pi)
DEFAULT_NODES = 32
"""Gauss-Hermite nodes per numerically integrated latent (set by the accuracy tests)."""


@dataclass(frozen=True)
class Latent:
    """A Gaussian latent true value and the shift it adds to the magnitude.

    ``shift`` is the closed form, or None when ``magnitude_shift`` must be integrated.
    """

    mean: Any
    sigma: Any
    shift: LinearShift | BrokenLinearShift | None
    magnitude_shift: Callable[[Any], Any] | None = None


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


def _components(
    theory: SNTheory,
) -> dict[str, tuple[Population, Standardization | None]]:
    if theory.populations:
        raise NotImplementedError("Multiple populations are not supported yet")
    resolved = theory.resolved()["all"]
    out: dict[str, tuple[Population, Standardization | None]] = {}
    for obs in theory.standardized_observables():
        pop = resolved[obs][0]
        std = resolved[f"{obs}_slope"][0] if f"{obs}_slope" in resolved else None
        assert isinstance(pop, Population)
        assert std is None or isinstance(std, Standardization)
        out[obs] = (pop, std)
    return out


def parameter_priors(theory: SNTheory, cosmology: Cosmology) -> dict[str, Prior]:
    """Return every model parameter name with its prior, in creation order."""
    out: dict[str, Prior] = {
        "M_B": theory.absolute_magnitude,
        "sigma_int": theory.dispersion,
    }
    out.update(cosmology.resolved_priors())
    for obs, (pop, std) in _components(theory).items():
        out.update({f"{obs}_{p}": prior for p, prior in pop.resolved_priors().items()})
        if std is not None:
            out.update(
                {f"{obs}_{p}": prior for p, prior in std.resolved_priors().items()}
            )
    return out


def _unit(d: int, k: int) -> np.ndarray:
    e = np.zeros(d)
    e[k] = 1.0
    return e


def _whiten(linv: TensorVariable, r: TensorVariable) -> TensorVariable:
    """Return ``L^-1 r`` for ``r`` of shape (n_sn, n_nodes, D), given (n_sn, D, D)."""
    return pt.sum(linv[:, None, :, :] * r[:, :, None, :], axis=-1)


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
    alpha: Any = offset[:, None, None] * e0
    s_pop = pt.zeros((d, d))
    for k, lat in enumerate(latents):
        e_k = _unit(d, k + 1)
        if k in fixed:
            value, shift = fixed[k]
            alpha = alpha + shift[..., None] * e0 + value[..., None] * e_k
        elif k not in broken:
            assert isinstance(lat.shift, LinearShift)
            a_k = pt.as_tensor(e0) * lat.shift.slope + e_k
            s_pop = s_pop + lat.sigma**2 * pt.outer(a_k, a_k)
            alpha = alpha + lat.mean * a_k
    s_pop = s_pop + sigma_int**2 * np.outer(e0, e0)
    sigma_r = pt.as_tensor(cov) + s_pop[None, :, :]
    chol = cholesky(sigma_r)
    eye = pt.as_tensor(np.broadcast_to(np.eye(d), cov.shape))
    linv = solve_triangular(chol, eye, lower=True)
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
    """
    broken = [
        k for k, lat in enumerate(latents) if isinstance(lat.shift, BrokenLinearShift)
    ]
    quad = [k for k, lat in enumerate(latents) if lat.shift is None or k in broken[1:]]
    if not quad:
        return _closed_form_logp(o, cov, offset, sigma_int, latents, {})[:, 0]

    # Tensor-product grid; each latent's nodes sit on its conditional given its own
    # measurement, and the log-weights carry the prior-to-proposal density ratio.
    x, logw = gauss_hermite(n_quadrature)
    grid = np.indices((n_quadrature,) * len(quad)).reshape(len(quad), -1)
    log_weight: Any = 0.0
    fixed = {}
    for k, idx in zip(quad, grid, strict=True):
        lat = latents[k]
        if lat.magnitude_shift is None:
            raise ValueError(f"Latent {k} needs magnitude_shift for quadrature")
        var_meas = cov[:, k + 1, k + 1]
        prec = 1.0 / lat.sigma**2 + 1.0 / var_meas
        centre = (lat.mean / lat.sigma**2 + o[:, k + 1] / var_meas) / prec
        scale = 1.0 / pt.sqrt(prec)
        u = centre[:, None] + scale[:, None] * x[idx]
        log_prior = (
            -0.5 * ((u - lat.mean) / lat.sigma) ** 2
            - pt.log(lat.sigma)
            - 0.5 * _LOG_2PI
        )
        log_proposal = -0.5 * x[idx] ** 2 - pt.log(scale)[:, None] - 0.5 * _LOG_2PI
        log_weight = log_weight + logw[idx] + log_prior - log_proposal
        fixed[k] = (u, lat.magnitude_shift(u))
    node_logp = _closed_form_logp(o, cov, offset, sigma_int, latents, fixed)
    return pt.logsumexp(node_logp + log_weight, axis=-1)


def build_model(
    data: SNData,
    theory: SNTheory,
    cosmology: Cosmology,
    name: str = "sazerac",
    n_quadrature: int = DEFAULT_NODES,
) -> pm.Model:
    """Build a single-population model with per-SN marginal likelihoods.

    The observed value of ``"obs"`` is the magnitude column, but each pointwise term is
    the full per-SN marginal over all observables (stored as data ``"observations"``).
    ``name`` labels the analysis; it is not used as a PyMC name prefix.
    ``n_quadrature`` is the Gauss-Hermite node count per numerically integrated latent.
    """
    observables = check_observables(data, theory)
    components = _components(theory)
    idx = [data.observables.index(o) for o in observables]
    values = np.asarray(data.values[:, idx], dtype=float)
    cov = np.asarray(data.covariance[:, idx][:, :, idx], dtype=float)

    coords = {"sn": np.arange(data.n_sn), "observable": list(observables)}
    with pm.Model(coords=coords) as model:
        pm.Data("observations", values, dims=("sn", "observable"))
        params = {
            n: p.to_pymc(n) for n, p in parameter_priors(theory, cosmology).items()
        }

        def own(obs: str, component: Any) -> dict[str, Any]:
            return {p: params[f"{obs}_{p}"] for p in component.resolved_priors()}

        # Per latent: population mean and sigma, then standardization params.
        flat: list[Any] = []
        std_info: list[tuple[Standardization | None, list[str]]] = []
        for obs, (pop, std) in components.items():
            form = pop.form(**own(obs, pop))
            if not isinstance(form, GaussianForm):
                raise NotImplementedError(
                    f"Population for {obs!r} returned {type(form).__name__}; "
                    "only GaussianForm is supported"
                )
            std_params = {} if std is None else own(obs, std)
            flat += [form.mean, form.sigma, *std_params.values()]
            std_info.append((std, list(std_params)))

        cosmo = {p: params[p] for p in cosmology.resolved_priors()}
        offset = cosmology.distmod(data.z, **cosmo) + params["M_B"]

        # Every tensor the marginal needs is a CustomDist parameter.
        flat = [offset, params["sigma_int"], *flat]
        flat = [pt.as_tensor(x, dtype="float64") for x in flat]

        def logp(value: TensorVariable, *args: TensorVariable) -> TensorVariable:
            it = iter(args)
            off, sig_int = next(it), next(it)
            lats = []
            for std, names in std_info:
                mean, sigma = next(it), next(it)
                p = {n: next(it) for n in names}
                if std is None:
                    lats.append(Latent(mean, sigma, LinearShift(0.0)))
                else:
                    shift = std.marginal_form(**p)
                    lats.append(
                        Latent(mean, sigma, shift, partial(std.magnitude_shift, **p))
                    )
            o = pt.concatenate([value[:, None], pt.as_tensor(values[:, 1:])], axis=1)
            return marginal_logp(o, cov, off, sig_int, lats, n_quadrature)

        # The observed value is the magnitude column, so "obs" has dims ("sn",) and one
        # pointwise term per SN; the other observables enter the logp as constants.
        pm.CustomDist("obs", *flat, logp=logp, observed=values[:, 0], dims="sn")
    return model
