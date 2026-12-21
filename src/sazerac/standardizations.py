"""Standardization relations that shift magnitudes by latent true values.

Two ``BrokenLinear`` standardizations in one model are accurate but comparatively slow;
see the Performance section of the usage guide.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from sazerac import priors
from sazerac.components import Component, TensorLike
from sazerac.priors import Prior


@dataclass(frozen=True)
class LinearShift:
    """Closed-form description of the shift ``slope * t``."""

    slope: TensorLike


@dataclass(frozen=True)
class BrokenLinearShift:
    """Closed-form description of a continuous two-slope shift about ``break_point``."""

    slope_low: TensorLike
    slope_high: TensorLike
    break_point: TensorLike


def _relu(x: Any) -> Any:
    return (x + abs(x)) / 2


class Standardization(Component, abstract=True):
    """A magnitude correction as a function of a latent true value."""

    kind = "standardization"

    @abstractmethod
    def magnitude_shift(
        self, true_value: TensorLike, **params: TensorLike
    ) -> TensorLike:
        """Return the shift added to the magnitude."""

    @abstractmethod
    def marginal_form(
        self, **params: TensorLike
    ) -> LinearShift | BrokenLinearShift | None:
        """Return the closed-form description, or None for numerical integration."""

    def kinks(self, **params: TensorLike) -> tuple[TensorLike, ...]:
        """Return true values where ``magnitude_shift`` is not smooth (default none).

        Each kink is a scalar shared by all SNe and may be a graph variable (sampled).
        Used only when the latent is integrated numerically, which splits there.
        """
        return ()


_ANGLE = priors.TanAngle(-1.4, 1.4)


class Linear(Standardization):
    """Shift ``slope * t``."""

    params = {"slope": _ANGLE}

    def magnitude_shift(
        self, true_value: TensorLike, **params: TensorLike
    ) -> TensorLike:
        return params["slope"] * true_value

    def marginal_form(self, **params: TensorLike) -> LinearShift:
        return LinearShift(params["slope"])


class BrokenLinear(Standardization):
    """Continuous two-slope shift about a free or fixed break point."""

    params = {
        "slope_low": _ANGLE,
        "slope_high": _ANGLE,
        "break_point": priors.Normal(0.0, 1.0),
    }
    settings_keys = ("break_point",)

    def __init__(
        self,
        priors: dict[str, Prior] | None = None,
        break_point: float | None = None,
    ) -> None:
        super().__init__(priors)
        if break_point is not None and "break_point" in self._overrides:
            raise ValueError(
                "break_point is fixed, so a prior override for 'break_point' is invalid"
            )
        self._fixed_break = None if break_point is None else float(break_point)

    def resolved_priors(self) -> dict[str, Prior]:
        resolved = super().resolved_priors()
        if self._fixed_break is not None:
            del resolved["break_point"]
        return resolved

    def settings(self) -> dict[str, Any]:
        if self._fixed_break is None:
            return {}
        return {"break_point": self._fixed_break}

    def _break(self, params: dict[str, TensorLike]) -> TensorLike:
        if self._fixed_break is not None:
            return self._fixed_break
        return params["break_point"]

    def magnitude_shift(
        self, true_value: TensorLike, **params: TensorLike
    ) -> TensorLike:
        low, high = params["slope_low"], params["slope_high"]
        return low * true_value + (high - low) * _relu(true_value - self._break(params))

    def marginal_form(self, **params: TensorLike) -> BrokenLinearShift:
        return BrokenLinearShift(
            params["slope_low"], params["slope_high"], self._break(params)
        )

    def kinks(self, **params: TensorLike) -> tuple[TensorLike, ...]:
        return (self._break(params),)


class Quadratic(Standardization):
    """Shift ``slope * t + curvature * t**2`` with no closed-form marginal."""

    params = {"slope": _ANGLE, "curvature": priors.Normal(0.0, 0.5)}

    def magnitude_shift(
        self, true_value: TensorLike, **params: TensorLike
    ) -> TensorLike:
        return params["slope"] * true_value + params["curvature"] * true_value**2

    def marginal_form(self, **params: TensorLike) -> None:
        return None
