"""Declarative prior distributions that build PyMC variables inside a model."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import pymc as pm
import pytensor.tensor as pt
from pytensor.tensor import TensorVariable

Dims = str | tuple[str, ...] | None


def _as_floats(obj: Prior) -> None:
    """Coerce every field to a finite plain float (frozen-safe)."""
    for f in fields(obj):
        value = float(getattr(obj, f.name))
        if not math.isfinite(value):
            raise ValueError(
                f"{type(obj).__name__}.{f.name} must be finite, got {value}"
            )
        object.__setattr__(obj, f.name, value)


@dataclass(frozen=True)
class Prior(ABC):
    """Abstract prior declaration with spec serialization."""

    def __post_init__(self) -> None:
        _as_floats(self)
        self._validate()

    def _validate(self) -> None:
        """Check parameter ranges; subclasses raise ValueError."""
        return None

    @abstractmethod
    def to_pymc(self, name: str, dims: Dims = None) -> TensorVariable:
        """Create the PyMC variable ``name`` in the active model."""

    def to_spec(self) -> dict[str, Any]:
        """Return a JSON-safe dict with the class name under ``dist``."""
        return {
            "dist": type(self).__name__,
            **{f.name: getattr(self, f.name) for f in fields(self)},
        }


@dataclass(frozen=True)
class Normal(Prior):
    """Normal prior with mean ``mu`` and standard deviation ``sigma``."""

    mu: float
    sigma: float

    def _validate(self) -> None:
        if self.sigma <= 0:
            raise ValueError(f"Normal.sigma must be > 0, got {self.sigma}")

    def to_pymc(self, name: str, dims: Dims = None) -> TensorVariable:
        return pm.Normal(name, mu=self.mu, sigma=self.sigma, dims=dims)


@dataclass(frozen=True)
class HalfNormal(Prior):
    """Half-normal prior with scale ``sigma``."""

    sigma: float

    def _validate(self) -> None:
        if self.sigma <= 0:
            raise ValueError(f"HalfNormal.sigma must be > 0, got {self.sigma}")

    def to_pymc(self, name: str, dims: Dims = None) -> TensorVariable:
        return pm.HalfNormal(name, sigma=self.sigma, dims=dims)


@dataclass(frozen=True)
class HalfCauchy(Prior):
    """Half-Cauchy prior with scale ``beta``."""

    beta: float

    def _validate(self) -> None:
        if self.beta <= 0:
            raise ValueError(f"HalfCauchy.beta must be > 0, got {self.beta}")

    def to_pymc(self, name: str, dims: Dims = None) -> TensorVariable:
        return pm.HalfCauchy(name, beta=self.beta, dims=dims)


@dataclass(frozen=True)
class Uniform(Prior):
    """Uniform prior on ``[lower, upper]``."""

    lower: float
    upper: float

    def _validate(self) -> None:
        if not self.lower < self.upper:
            raise ValueError(
                f"Uniform requires lower < upper, got {self.lower}, {self.upper}"
            )

    def to_pymc(self, name: str, dims: Dims = None) -> TensorVariable:
        return pm.Uniform(name, lower=self.lower, upper=self.upper, dims=dims)


@dataclass(frozen=True)
class TanAngle(Prior):
    """Slope ``tan(angle)`` with a uniform angle on ``[lower, upper]`` radians."""

    lower: float
    upper: float

    _HALF_PI: ClassVar[float] = math.pi / 2

    def _validate(self) -> None:
        if not -self._HALF_PI < self.lower < self.upper < self._HALF_PI:
            raise ValueError(
                "TanAngle requires -pi/2 < lower < upper < pi/2, "
                f"got {self.lower}, {self.upper}"
            )

    def to_pymc(self, name: str, dims: Dims = None) -> TensorVariable:
        angle = pm.Uniform(
            f"{name}_angle", lower=self.lower, upper=self.upper, dims=dims
        )
        return pm.Deterministic(name, pt.tan(angle), dims=dims)


_REGISTRY: dict[str, type[Prior]] = {
    cls.__name__: cls for cls in (Normal, HalfNormal, HalfCauchy, Uniform, TanAngle)
}


def from_spec(spec: Mapping[str, Any]) -> Prior:
    """Rebuild a prior from the dict produced by ``Prior.to_spec``."""
    if "dist" not in spec:
        raise ValueError(
            f"Prior spec is missing 'dist'; known dists: {sorted(_REGISTRY)}"
        )
    name = spec["dist"]
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown prior dist {name!r}; known dists: {sorted(_REGISTRY)}"
        )
    cls = _REGISTRY[name]
    names = {f.name for f in fields(cls)}
    params = {k: v for k, v in spec.items() if k != "dist"}
    unknown = sorted(set(params) - names)
    if unknown:
        raise ValueError(
            f"Unknown field(s) {unknown} for {name}; expected {sorted(names)}"
        )
    missing = sorted(names - set(params))
    if missing:
        raise ValueError(f"Missing field(s) {missing} for {name}")
    return cls(**params)
