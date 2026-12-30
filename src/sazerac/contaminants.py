"""Components for objects that the SN Ia populations do not describe."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from sazerac import priors as _priors
from sazerac.components import Component
from sazerac.priors import Beta, Prior, TruncatedNormal

__all__ = ["Outliers"]


class Outliers(Component):
    """Bright or faint objects that no population describes, as one broad Gaussian.

    It is centered on the mean SN Ia magnitude and on zero for every other observable,
    without standardization. ``widths`` are the priors on its standard deviation in
    those observables, added to the defaults for x1 and c; ``sigma`` is the width in
    magnitude.
    """

    kind = "outliers"
    params = {
        "fraction": Beta(1.0, 99.0),
        "sigma": TruncatedNormal(0.5, 0.5, 0.2, 2.0),
    }
    settings_keys = ("widths",)
    default_widths: ClassVar[Mapping[str, Prior]] = MappingProxyType(
        {
            "x1": TruncatedNormal(3.0, 3.0, 1.0, 10.0),
            "c": TruncatedNormal(0.5, 0.5, 0.1, 1.0),
        }
    )

    def __init__(
        self,
        widths: Mapping[str, Prior] | None = None,
        priors: Mapping[str, Prior] | None = None,
    ) -> None:
        super().__init__(priors)
        self._widths = dict(widths or {})
        for obs, prior in self._widths.items():
            if not isinstance(prior, Prior):
                raise TypeError(
                    f"Outliers widths[{obs!r}] must be a Prior, "
                    f"got {type(prior).__name__}"
                )

    @property
    def widths(self) -> dict[str, Prior]:
        """The width prior of each observable, including unused defaults."""
        return {**self.default_widths, **self._widths}

    def widths_for(
        self, magnitude: str, observables: tuple[str, ...]
    ) -> dict[str, Prior]:
        """Return the width priors of a theory's observables, raising if one is missing
        or if a given width is for an observable that the theory does not use."""
        if magnitude in self._widths:
            raise ValueError(
                f"Outliers has a width for the magnitude {magnitude!r}; set that one "
                "with priors={'sigma': ...}"
            )
        unused = [obs for obs in self._widths if obs not in observables]
        if unused:
            raise ValueError(
                f"Outliers has a width for {unused}, which the theory does not use; "
                f"its observables are {list(observables)}"
            )
        widths = self.widths
        missing = [obs for obs in observables if obs not in widths]
        if missing:
            example = ", ".join(f"{obs!r}: priors.HalfNormal(...)" for obs in missing)
            raise ValueError(
                f"The outlier component has no default width for {missing}; give a "
                f"prior with outliers=Outliers(widths={{{example}}}), or remove the "
                "component with outliers=False"
            )
        return {obs: widths[obs] for obs in observables}

    def settings(self) -> dict[str, Any]:
        """Return the given widths as specs; defaults are left out."""
        return {"widths": {obs: p.to_spec() for obs, p in self._widths.items()}}

    @classmethod
    def parse_settings(cls, settings: Mapping[str, Any]) -> dict[str, Any]:
        """Rebuild the width priors from their specs."""
        out = dict(settings)
        if "widths" in out:
            if not isinstance(out["widths"], Mapping):
                raise ValueError("'widths' in outliers spec must be a mapping")
            out["widths"] = {k: _priors.from_spec(v) for k, v in out["widths"].items()}
        return out
