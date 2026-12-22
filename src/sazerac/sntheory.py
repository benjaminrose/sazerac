"""Declarative SN Ia theory: latent distributions, slopes and populations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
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

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "distributions", MappingProxyType(dict(self.distributions))
        )
        object.__setattr__(self, "slopes", MappingProxyType(dict(self.slopes)))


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
        for label, prior in (
            ("absolute_magnitude", absolute_magnitude),
            ("dispersion", dispersion),
        ):
            if not isinstance(prior, Prior):
                raise TypeError(f"{label} must be a Prior, got {type(prior).__name__}")
        self._magnitude = magnitude
        self._distributions: Mapping[str, Population] = MappingProxyType(
            dict(distributions or {})
        )
        self._slopes: Mapping[str, Standardization] = MappingProxyType(
            dict(slopes or {})
        )
        self._absolute_magnitude = absolute_magnitude
        self._dispersion = dispersion
        self._populations: tuple[SNPopulation, ...] = tuple(populations)
        self._observables, self._resolved = self._resolve()

    @property
    def magnitude(self) -> str:
        """The observed magnitude column name."""
        return self._magnitude

    @property
    def distributions(self) -> Mapping[str, Population]:
        """Read-only theory-level latent distributions."""
        return self._distributions

    @property
    def slopes(self) -> Mapping[str, Standardization]:
        """Read-only theory-level slopes."""
        return self._slopes

    @property
    def absolute_magnitude(self) -> Prior:
        """Prior on the absolute magnitude."""
        return self._absolute_magnitude

    @property
    def dispersion(self) -> Prior:
        """Prior on the intrinsic dispersion."""
        return self._dispersion

    @property
    def populations(self) -> tuple[SNPopulation, ...]:
        """The declared populations."""
        return self._populations

    def replace(
        self,
        *,
        magnitude: str | None = None,
        distributions: Mapping[str, Population] | None = None,
        slopes: Mapping[str, Standardization] | None = None,
        absolute_magnitude: Prior | None = None,
        dispersion: Prior | None = None,
        populations: Sequence[SNPopulation] | None = None,
    ) -> SNTheory:
        """Return a new theory with the given parts changed.

        ``distributions`` and ``slopes`` merge by observable; ``populations`` is
        replaced as a whole.
        """
        return type(self)(
            magnitude=self._magnitude if magnitude is None else magnitude,
            distributions={**self._distributions, **(distributions or {})},
            slopes={**self._slopes, **(slopes or {})},
            absolute_magnitude=(
                self._absolute_magnitude
                if absolute_magnitude is None
                else absolute_magnitude
            ),
            dispersion=self._dispersion if dispersion is None else dispersion,
            populations=self._populations if populations is None else populations,
        )

    def _resolve(
        self,
    ) -> tuple[tuple[str, ...], dict[str, dict[str, tuple[Component, bool]]]]:
        _check_types("theory", self._distributions, self._slopes, self._magnitude)
        names = [p.name for p in self._populations]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"Duplicate population name(s): {dupes}")
        pops = self._populations or (SNPopulation("all"),)
        for p in pops:
            _check_types(
                f"population {p.name!r}", p.distributions, p.slopes, self._magnitude
            )

        observables: list[str] = list(self._distributions)
        for p in pops:
            observables += [o for o in p.distributions if o not in observables]
        for o in (*self._slopes, *(s for p in pops for s in p.slopes)):
            if o not in observables:
                raise ValueError(f"Slope for observable {o!r} has no distribution")

        resolved: dict[str, dict[str, tuple[Component, bool]]] = {}
        for p in pops:
            props: dict[str, tuple[Component, bool]] = {}
            for o in observables:
                for key, shared, own in (
                    (o, self._distributions, p.distributions),
                    (f"{o}_slope", self._slopes, p.slopes),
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
        """Return the magnitude, a property-by-population table and the components."""
        names = list(self._resolved)
        first = self._resolved[names[0]]
        lines = [
            f"magnitude: {self._magnitude}",
            f"absolute magnitude prior: {self._absolute_magnitude}",
            f"dispersion prior: {self._dispersion}",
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
        return "\n".join([*lines, "", "components:", *self._component_lines()])

    def _component_lines(self) -> list[str]:
        """Return one line per component in use, with its fixed settings."""
        rows: dict[str, str] = {}
        for obs in self._observables:
            for key, role in ((obs, "population"), (f"{obs}_slope", "standardization")):
                for name, props in self._resolved.items():
                    if key not in props:
                        continue
                    component, own = props[key]
                    label = f"{obs} {role} [{name}]" if own else f"{obs} {role}"
                    settings = component.settings()
                    text = type(component).__name__
                    if settings:
                        values = ", ".join(f"{k}={v}" for k, v in settings.items())
                        text += f"  {values} (fixed)"
                    rows[label] = text
        width = max((len(label) for label in rows), default=0)
        return [f"  {label.ljust(width)}  {text}" for label, text in rows.items()]

    def to_spec(self) -> dict[str, Any]:
        """Return a canonical JSON-safe dict that ``from_spec`` rebuilds."""
        return {
            "magnitude": self._magnitude,
            "distributions": {k: v.to_spec() for k, v in self._distributions.items()},
            "slopes": {k: v.to_spec() for k, v in self._slopes.items()},
            "absolute_magnitude": self._absolute_magnitude.to_spec(),
            "dispersion": self._dispersion.to_spec(),
            "populations": [
                {
                    "name": p.name,
                    "distributions": {
                        k: v.to_spec() for k, v in p.distributions.items()
                    },
                    "slopes": {k: v.to_spec() for k, v in p.slopes.items()},
                }
                for p in self._populations
            ],
        }

    @classmethod
    def from_spec(cls, spec: Mapping[str, Any]) -> SNTheory:
        """Build a theory from a ``to_spec`` dict, rejecting unknown or missing keys."""
        _check_keys("theory spec", spec, _THEORY_KEYS)
        raw_pops = spec["populations"]
        if not isinstance(raw_pops, list):
            raise ValueError("'populations' in theory spec must be a list")
        pops = []
        for i, entry in enumerate(raw_pops):
            if not isinstance(entry, Mapping):
                raise ValueError(f"population spec {i} must be a mapping")
            _check_keys(f"population spec {i}", entry, _POPULATION_KEYS)
            if not isinstance(entry["name"], str):
                raise ValueError(f"'name' in population spec {i} must be a string")
            pops.append(
                SNPopulation(
                    entry["name"],
                    _populations(entry["distributions"]),
                    _standardizations(entry["slopes"]),
                )
            )
        return cls(
            magnitude=spec["magnitude"],
            distributions=_populations(spec["distributions"]),
            slopes=_standardizations(spec["slopes"]),
            absolute_magnitude=priors.from_spec(spec["absolute_magnitude"]),
            dispersion=priors.from_spec(spec["dispersion"]),
            populations=pops,
        )

    def __repr__(self) -> str:
        return (
            f"SNTheory(magnitude={self._magnitude!r}, "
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


def _populations(specs: Mapping[str, Any]) -> dict[str, Population]:
    out: dict[str, Population] = {}
    for k, v in specs.items():
        comp = components.from_spec("population", v)
        assert isinstance(comp, Population)
        out[k] = comp
    return out


def _standardizations(specs: Mapping[str, Any]) -> dict[str, Standardization]:
    out: dict[str, Standardization] = {}
    for k, v in specs.items():
        comp = components.from_spec("standardization", v)
        assert isinstance(comp, Standardization)
        out[k] = comp
    return out
