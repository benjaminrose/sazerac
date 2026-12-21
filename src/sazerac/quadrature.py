"""Gauss-Hermite rules for integrating against a standard normal density."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.hermite_e import hermegauss

__all__ = ["gauss_hermite"]


def gauss_hermite(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and log-weights of the n-point rule for ``∫ f(u) N(u; 0, 1) du``."""
    if n < 1:
        raise ValueError(f"Number of quadrature nodes must be positive, got {n}")
    nodes, weights = hermegauss(n)
    log_weights = np.log(weights) - 0.5 * math.log(2.0 * math.pi)
    return np.asarray(nodes, dtype=np.float64), np.asarray(log_weights, np.float64)
