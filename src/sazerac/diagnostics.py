"""Convergence diagnostics for sampled results."""

from __future__ import annotations

from dataclasses import dataclass

import arviz_stats
import numpy as np
import xarray

__all__ = ["ConvergenceReport", "ConvergenceWarning", "check_convergence"]


class ConvergenceWarning(UserWarning):
    """Warning raised when a fit fails the convergence checks."""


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


def _values(ds: xarray.Dataset) -> np.ndarray:
    arrays = [np.ravel(ds[name].values) for name in ds.data_vars]
    return np.concatenate(arrays) if arrays else np.array([np.nan])


def _worst(values: np.ndarray, largest: bool) -> float:
    if not np.any(np.isfinite(values)):
        return float("nan")
    return float(np.nanmax(values) if largest else np.nanmin(values))


def check_convergence(
    idata: xarray.DataTree, rhat_max: float = 1.01, ess_min: float = 400.0
) -> ConvergenceReport:
    """Check rank-normalized R-hat, bulk ESS and divergences of the posterior."""
    posterior = idata["posterior"].to_dataset()
    rhat = _worst(_values(arviz_stats.rhat(posterior)), largest=True)
    ess = _worst(_values(arviz_stats.ess(posterior, method="bulk")), largest=False)
    n_div = 0
    if "sample_stats" in idata.children:
        stats = idata["sample_stats"].to_dataset()
        if "diverging" in stats:
            n_div = int(stats["diverging"].values.sum())
    ok = bool(
        np.isfinite(rhat)
        and np.isfinite(ess)
        and rhat <= rhat_max
        and ess >= ess_min
        and n_div == 0
    )
    return ConvergenceReport(rhat, ess, n_div, ok)
