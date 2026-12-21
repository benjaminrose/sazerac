"""Observed-parent population distributions for standardization variables."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass

import numpy as np
from pytensor.tensor import TensorVariable

from sazerac import priors
from sazerac.components import Component, TensorLike


@dataclass(frozen=True)
class GaussianForm:
    """A Gaussian marginalizable form with the given mean and scale."""

    mean: TensorLike
    sigma: TensorLike


class Population(Component, abstract=True):
    """A parent distribution of a latent true value."""

    kind = "population"

    @abstractmethod
    def form(self, **params: TensorVariable) -> GaussianForm:
        """Return the marginalizable form for the given parameters."""

    @abstractmethod
    def draw(self, rng: np.random.Generator, size: int, **params: float) -> np.ndarray:
        """Draw ``size`` values from the population."""


class Normal(Population):
    """A normal population with mean ``mu`` and standard deviation ``sigma``."""

    params = {"mu": priors.Normal(0.0, 1.0), "sigma": priors.HalfNormal(1.0)}

    def form(self, **params: TensorVariable) -> GaussianForm:
        return GaussianForm(mean=params["mu"], sigma=params["sigma"])

    def draw(self, rng: np.random.Generator, size: int, **params: float) -> np.ndarray:
        return rng.normal(params["mu"], params["sigma"], size)
