"""Declarative SN Ia theory: latent distributions, slopes and populations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from sazerac import components, priors
from sazerac.components import Component
from sazerac.populations import Population
from sazerac.priors import Prior
from sazerac.standardizations import Standardization

__all__ = ["SNTheory", "SNPopulation"]

DEFAULT_ABSOLUTE_MAGNITUDE = priors.Normal(-19.0, 0.5)
DEFAULT_DISPERSION = priors.HalfCauchy(0.1)

_THEORY_KEYS = (
    "magnitude",
    "distributions",
    "slopes",
    "absolute_magnitude",
    "dispersion",
    "populations",
)
_POPULATION_KEYS = ("name", "distributions", "slopes")


@dataclass(frozen=True)
class SNPopulation:
    """A named population that overrides theory-level properties."""

    name: str
    distributions: Mapping[str, Population] = field(default_factory=dict)
    slopes: Mapping[str, Standardization] = field(default_factory=dict)


def _check_types(
    where: str,
    distributions: Mapping[str, Population],
    slopes: Mapping[str, Standardization],
    magnitude: str,
) -> None:
    for obs, dist in distributions.items():
        if not isinstance(dist, Population):
            raise TypeError(f"{where}: distributions[{obs!r}] must be a Population")
    for obs, slope in slopes.items():
        if not isinstance(slope, Standardization):
            raise TypeError(f"{where}: slopes[{obs!r}] must be a Standardization")
    for key in (*distributions, *slopes):
        if key == magnitude:
            raise ValueError(
                f"{where}: the magnitude {magnitude!r} cannot have a "
                "distribution or slope"
            )


class SNTheory:
    """Declares how observables are distributed and standardized, per population."""

    def __init__(
        self,
        magnitude: str = "m_B",
        distributions: Mapping[str, Population] | None = None,
        slopes: Mapping[str, Standardization] | None = None,
        absolute_magnitude: Prior = DEFAULT_ABSOLUTE_MAGNITUDE,
        dispersion: Prior = DEFAULT_DISPERSION,
        populations: Sequence[SNPopulation] = (),
    ) -> None:
        self.magnitude = magnitude
        self.distributions: dict[str, Population] = dict(distributions or {})
        self.slopes: dict[str, Standardization] = dict(slopes or {})
        self.absolute_magnitude = absolute_magnitude
        self.dispersion = dispersion
        self.populations: tuple[SNPopulation, ...] = tuple(populations)
        self._observables, self._resolved = self._resolve()

    def _resolve(
        self,
    ) -> tuple[tuple[str, ...], dict[str, dict[str, tuple[Component, bool]]]]:
        _check_types("theory", self.distributions, self.slopes, self.magnitude)
        names = [p.name for p in self.populations]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"Duplicate population name(s): {dupes}")
        pops = self.populations or (SNPopulation("all"),)
        for p in pops:
            _check_types(
                f"population {p.name!r}", p.distributions, p.slopes, self.magnitude
            )

        observables: list[str] = list(self.distributions)
        for p in pops:
            observables += [o for o in p.distributions if o not in observables]
        for o in (*self.slopes, *(s for p in pops for s in p.slopes)):
            if o not in observables:
                raise ValueError(f"Slope for observable {o!r} has no distribution")

        resolved: dict[str, dict[str, tuple[Component, bool]]] = {}
        for p in pops:
            props: dict[str, tuple[Component, bool]] = {}
            for o in observables:
                for key, shared, own in (
                    (o, self.distributions, p.distributions),
                    (f"{o}_slope", self.slopes, p.slopes),
                ):
                    if o in own:
                        props[key] = (own[o], True)
                    elif o in shared:
                        props[key] = (shared[o], False)
            resolved[p.name] = props
        for p in pops:
            for o in observables:
                if f"{o}_slope" in resolved[p.name] and o not in resolved[p.name]:
                    raise ValueError(
                        f"Slope for observable {o!r} has no distribution "
                        f"in population {p.name!r}"
                    )
        all_keys = [
            k
            for o in observables
            for k in (o, f"{o}_slope")
            if any(k in r for r in resolved.values())
        ]
        for key in all_keys:
            for name, props in resolved.items():
                if key not in props:
                    raise ValueError(
                        f"Property {key!r} is not declared for population {name!r}"
                    )
        # reorder each population's properties to the common order
        ordered = {
            name: {k: props[k] for k in all_keys} for name, props in resolved.items()
        }
        return tuple(observables), ordered

    def standardized_observables(self) -> tuple[str, ...]:
        """Return observables with a latent distribution in declaration order."""
        return self._observables

    def resolved(self) -> dict[str, dict[str, tuple[Component, bool]]]:
        """Return population name to property key to (component, is_own)."""
        return {name: dict(props) for name, props in self._resolved.items()}

    def summary(self) -> str:
        """Return a plain-text table of property by population."""
        names = list(self._resolved)
        first = self._resolved[names[0]]
        lines = [
            f"magnitude: {self.magnitude}",
            f"absolute magnitude prior: {self.absolute_magnitude}",
            f"dispersion prior: {self.dispersion}",
            "",
        ]
        width = max([len("property"), *(len(k) for k in first)])
        col = max(len(n) for n in names)
        col = max(col, len("shared"))
        lines.append(
            "property".ljust(width) + "  " + "  ".join(n.ljust(col) for n in names)
        )
        for key in first:
            cells = [
                ("own" if self._resolved[n][key][1] else "shared").ljust(col)
                for n in names
            ]
            lines.append(key.ljust(width) + "  " + "  ".join(cells))
        return "\n".join(lines)

    def to_spec(self) -> dict[str, Any]:
        """Return a canonical JSON-safe dict that ``from_spec`` rebuilds."""
        return {
            "magnitude": self.magnitude,
            "distributions": {k: v.to_spec() for k, v in self.distributions.items()},
            "slopes": {k: v.to_spec() for k, v in self.slopes.items()},
            "absolute_magnitude": self.absolute_magnitude.to_spec(),
            "dispersion": self.dispersion.to_spec(),
            "populations": [
                {
                    "name": p.name,
                    "distributions": {
                        k: v.to_spec() for k, v in p.distributions.items()
                    },
                    "slopes": {k: v.to_spec() for k, v in p.slopes.items()},
                }
                for p in self.populations
            ],
        }

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> SNTheory:
        """Build a theory from a ``to_spec`` dict, rejecting unknown or missing keys."""
        _check_keys("theory spec", spec, _THEORY_KEYS)
        pops = []
        for i, entry in enumerate(spec["populations"]):
            _check_keys(f"population spec {i}", entry, _POPULATION_KEYS)
            pops.append(
                SNPopulation(
                    entry["name"],
                    _components("population", entry["distributions"]),  # type: ignore[arg-type]
                    _components("standardization", entry["slopes"]),  # type: ignore[arg-type]
                )
            )
        return cls(
            magnitude=spec["magnitude"],
            distributions=_components("population", spec["distributions"]),  # type: ignore[arg-type]
            slopes=_components("standardization", spec["slopes"]),  # type: ignore[arg-type]
            absolute_magnitude=priors.from_spec(spec["absolute_magnitude"]),
            dispersion=priors.from_spec(spec["dispersion"]),
            populations=pops,
        )

    def __repr__(self) -> str:
        return (
            f"SNTheory(magnitude={self.magnitude!r}, "
            f"observables={self.standardized_observables()}, "
            f"populations={list(self._resolved)})"
        )


def _check_keys(where: str, spec: Mapping[str, Any], allowed: tuple[str, ...]) -> None:
    unknown = sorted(set(spec) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in {where}; allowed: {allowed}")
    missing = [k for k in allowed if k not in spec]
    if missing:
        raise ValueError(f"Missing key(s) {missing} in {where}")


def _components(kind: str, specs: Mapping[str, Any]) -> dict[str, Component]:
    return {k: components.from_spec(kind, v) for k, v in specs.items()}
