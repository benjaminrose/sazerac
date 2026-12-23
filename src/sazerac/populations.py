"""Observed-parent population distributions for standardization variables."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from pytensor.tensor import TensorVariable

from sazerac import priors
from sazerac.components import Component, TensorLike


@dataclass(frozen=True)
class GaussianForm:
    """A Gaussian marginalizable form with the given mean and scale."""

    mean: TensorLike
    sigma: TensorLike


@dataclass(frozen=True)
class GaussianMixtureForm:
    """A sum of Gaussians with the given ``weights``, which must be positive and sum
    to 1 (checked only when all of them are plain numbers)."""

    weights: Sequence[TensorLike]
    means: Sequence[TensorLike]
    sigmas: Sequence[TensorLike]

    def __post_init__(self) -> None:
        lengths = (len(self.weights), len(self.means), len(self.sigmas))
        if len(set(lengths)) > 1:
            raise ValueError(
                "weights, means and sigmas must have the same length, got "
                f"{lengths[0]}, {lengths[1]} and {lengths[2]}"
            )
        if not lengths[0]:
            raise ValueError("A Gaussian mixture needs at least one term")
        if not all(isinstance(w, (int, float, np.number)) for w in self.weights):
            return
        if not all(w > 0 for w in self.weights):
            raise ValueError(f"Mixture weights must be positive, got {self.weights}")
        if not math.isclose(sum(self.weights), 1.0, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"Mixture weights must sum to 1, got {self.weights}")


class Population(Component, abstract=True):
    """A parent distribution of a latent true value.

    ``location`` names the parameter that is its mean, which ``order_by`` needs.
    """

    kind = "population"
    location: ClassVar[str | None] = None

    @abstractmethod
    def form(self, **params: TensorVariable) -> GaussianForm | GaussianMixtureForm:
        """Return the marginalizable form for the given parameters."""

    @abstractmethod
    def draw(self, rng: np.random.Generator, size: int, **params: float) -> np.ndarray:
        """Draw ``size`` values from the distribution that ``form`` gives.

        Draws of ``obs`` use this method, so a mismatch would break predictive checks.
        """


class Normal(Population):
    """A normal population with mean ``mu`` and standard deviation ``sigma``."""

    params = {"mu": priors.Normal(0.0, 1.0), "sigma": priors.HalfNormal(1.0)}
    location = "mu"

    def form(self, **params: TensorVariable) -> GaussianForm:
        return GaussianForm(mean=params["mu"], sigma=params["sigma"])

    def draw(self, rng: np.random.Generator, size: int, **params: float) -> np.ndarray:
        return rng.normal(params["mu"], params["sigma"], size)
