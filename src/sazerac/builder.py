"""Build the PyMC model whose per-SN likelihood is marginal over latent true values."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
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
from sazerac.sndata import SNData
from sazerac.sntheory import SNTheory
from sazerac.standardizations import BrokenLinearShift, LinearShift, Standardization

__all__ = [
    "Latent",
    "build_model",
    "check_observables",
    "marginal_logp",
    "parameter_priors",
]

_LOG_2PI = math.log(2.0 * math.pi)
_TWO_BROKEN = (
    "More than one broken-linear standardization is not supported yet "
    "(numerical quadrature)"
)


@dataclass(frozen=True)
class Latent:
    """A Gaussian latent true value and the shift it adds to the magnitude."""

    mean: Any
    sigma: Any
    shift: LinearShift | BrokenLinearShift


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


def _solve_lower(chol: TensorVariable, b: TensorVariable) -> TensorVariable:
    """Solve ``L x = b`` per SN for vectors ``b`` of shape (n_sn, D)."""
    return solve_triangular(chol, b[..., None], lower=True)[..., 0]


def marginal_logp(
    o: TensorVariable,
    cov: np.ndarray,
    offset: TensorVariable,
    sigma_int: TensorVariable,
    latents: Sequence[Latent],
) -> TensorVariable:
    """Return the per-SN log-likelihood of ``o`` marginalized over Gaussian latents.

    ``o`` is (n_sn, K+1) with the magnitude first; ``offset`` is mu(z) + M_B.
    """
    d = len(latents) + 1
    e0 = _unit(d, 0)
    broken = [
        k for k, lat in enumerate(latents) if isinstance(lat.shift, BrokenLinearShift)
    ]
    if len(broken) > 1:
        raise NotImplementedError(_TWO_BROKEN)

    # Marginalize every linear latent: o | (broken latent) ~ N(alpha + ..., sigma_r).
    alpha0 = offset
    alpha_rest: list[Any] = []
    s_pop = pt.zeros((d, d))
    for k, lat in enumerate(latents, start=1):
        if k - 1 in broken:
            alpha_rest.append(pt.zeros(()))
            continue
        assert isinstance(lat.shift, LinearShift)
        a_k = pt.as_tensor(e0) * lat.shift.slope + _unit(d, k)
        s_pop = s_pop + lat.sigma**2 * pt.outer(a_k, a_k)
        alpha0 = alpha0 + lat.shift.slope * lat.mean
        alpha_rest.append(pt.as_tensor(lat.mean))
    s_pop = s_pop + sigma_int**2 * np.outer(e0, e0)
    sigma_r = pt.as_tensor(cov) + s_pop[None, :, :]
    chol = cholesky(sigma_r)
    half_logdet = pt.sum(pt.log(pt.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    alpha_cols = [alpha0 * pt.ones(o.shape[0])] + [
        a * pt.ones(o.shape[0]) for a in alpha_rest
    ]
    alpha = pt.stack(alpha_cols, axis=-1)

    if not broken:
        w = _solve_lower(chol, o - alpha)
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
        alpha_p = alpha + pt.as_tensor(e0) * m_offset
        v = _solve_lower(chol, pt.broadcast_to(beta, o.shape))
        w = _solve_lower(chol, o - alpha_p - beta * mu_j)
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


def build_model(
    data: SNData, theory: SNTheory, cosmology: Cosmology, name: str = "sazerac"
) -> pm.Model:
    """Build a single-population model with closed-form per-SN marginal likelihoods.

    The observed value of ``"obs"`` is the magnitude column, but each pointwise term is
    the full per-SN marginal over all observables (stored as data ``"observations"``).
    ``name`` labels the analysis; it is not used as a PyMC name prefix.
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

        latents = []
        n_broken = 0
        for obs, (pop, std) in components.items():
            form = pop.form(**own(obs, pop))
            if not isinstance(form, GaussianForm):
                raise NotImplementedError(
                    f"Population for {obs!r} returned {type(form).__name__}; "
                    "only GaussianForm is supported"
                )
            if std is None:
                shift: LinearShift | BrokenLinearShift | None = LinearShift(0.0)
            else:
                shift = std.marginal_form(**own(obs, std))
            if shift is None:
                raise NotImplementedError(
                    f"Standardization {type(std).__name__} of {obs!r}: nonlinear "
                    "standardizations without a closed-form marginal are not "
                    "supported yet (numerical quadrature)"
                )
            n_broken += isinstance(shift, BrokenLinearShift)
            if n_broken > 1:
                raise NotImplementedError(_TWO_BROKEN)
            latents.append(Latent(form.mean, form.sigma, shift))

        cosmo = {p: params[p] for p in cosmology.resolved_priors()}
        offset = cosmology.distmod(data.z, **cosmo) + params["M_B"]

        # Flatten every tensor the marginal needs into CustomDist parameters.
        flat: list[Any] = [offset, params["sigma_int"]]
        for lat in latents:
            flat += [lat.mean, lat.sigma, *_shift_fields(lat.shift)]
        flat = [pt.as_tensor(x, dtype="float64") for x in flat]
        kinds = [type(lat.shift) for lat in latents]

        def logp(value: TensorVariable, *args: TensorVariable) -> TensorVariable:
            it = iter(args)
            off, sig_int = next(it), next(it)
            lats = []
            for kind in kinds:
                mean, sigma = next(it), next(it)
                n_fields = 1 if kind is LinearShift else 3
                lats.append(
                    Latent(mean, sigma, kind(*[next(it) for _ in range(n_fields)]))
                )
            o = pt.concatenate([value[:, None], pt.as_tensor(values[:, 1:])], axis=1)
            return marginal_logp(o, cov, off, sig_int, lats)

        # The observed value is the magnitude column, so "obs" has dims ("sn",) and one
        # pointwise term per SN; the other observables enter the logp as constants.
        pm.CustomDist("obs", *flat, logp=logp, observed=values[:, 0], dims="sn")
    return model


def _shift_fields(shift: LinearShift | BrokenLinearShift) -> list[Any]:
    if isinstance(shift, LinearShift):
        return [shift.slope]
    return [shift.slope_low, shift.slope_high, shift.break_point]
