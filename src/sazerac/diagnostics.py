"""Convergence diagnostics for sampled results."""

from __future__ import annotations

from dataclasses import dataclass

import arviz_stats
import numpy as np
import xarray

__all__ = [
    "ConvergenceReport",
    "ConvergenceWarning",
    "PerformanceWarning",
    "check_convergence",
]


class ConvergenceWarning(UserWarning):
    """Warning raised when a fit fails the convergence checks."""


class PerformanceWarning(UserWarning):
    """Warning raised when a model configuration is known to be comparatively slow."""


@dataclass(frozen=True)
class ConvergenceReport:
    """Worst-case R-hat, bulk ESS and divergence count of a fit."""

    max_rhat: float
    min_ess_bulk: float
    n_divergent: int
    ok: bool

    def __str__(self) -> str:
        status = "passed" if self.ok else "failed"
        return (
            f"convergence checks {status}: max R-hat {self.max_rhat:.4f}, "
            f"min bulk ESS {self.min_ess_bulk:.0f}, "
            f"{self.n_divergent} divergent transitions"
        )


def _checked(stat: xarray.Dataset, posterior: xarray.Dataset, bad: float) -> np.ndarray:
    """Flatten a statistic, skipping constant variables and mapping NaN to ``bad``."""
    out = []
    for name in stat.data_vars:
        draws = posterior[name]
        constant = (draws.max(("chain", "draw")) == draws.min(("chain", "draw"))).values
        values = np.asarray(stat[name].values, dtype=float)
        values = np.where(np.isnan(values), bad, values)
        out.append(np.ravel(values[~np.asarray(constant, dtype=bool)]))
    return np.concatenate(out) if out else np.array([])


def check_convergence(
    idata: xarray.DataTree, rhat_max: float = 1.01, ess_min: float = 400.0
) -> ConvergenceReport:
    """Check rank-normalized R-hat, bulk ESS and divergences of the posterior.

    A NaN diagnostic fails the check (reported as R-hat inf, ESS 0) unless the
    variable's draws are exactly constant.
    """
    posterior = idata["posterior"].to_dataset()
    rhats = _checked(arviz_stats.rhat(posterior), posterior, np.inf)
    esses = _checked(arviz_stats.ess(posterior, method="bulk"), posterior, 0.0)
    rhat = float(rhats.max()) if rhats.size else float("nan")
    ess = float(esses.min()) if esses.size else float("nan")
    stats = (
        idata["sample_stats"].to_dataset()
        if "sample_stats" in idata.children
        else xarray.Dataset()
    )
    if "diverging" not in stats:
        raise ValueError("sample_stats['diverging'] is missing from the results")
    n_div = int(stats["diverging"].values.sum())
    ok = bool(
        np.isfinite(rhat)
        and np.isfinite(ess)
        and rhat <= rhat_max
        and ess >= ess_min
        and n_div == 0
    )
    return ConvergenceReport(rhat, ess, n_div, ok)
