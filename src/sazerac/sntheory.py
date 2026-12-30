"""Declarative SN Ia theory: latent distributions, slopes and populations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from types import MappingProxyType
from typing import Any, Literal

from sazerac import components, priors
from sazerac.components import Component
from sazerac.contaminants import Contaminants, Outliers
from sazerac.populations import Population
from sazerac.priors import Dirichlet, Prior
from sazerac.standardizations import Standardization

__all__ = ["SNTheory", "SNPopulation"]

DEFAULT_ABSOLUTE_MAGNITUDE = priors.Normal(-19.0, 0.5)
DEFAULT_DISPERSION = priors.HalfCauchy(0.1)
DEFAULT_FRACTIONS = Dirichlet()
DEFAULT_OUTLIERS = Outliers()

_RESERVED_NAMES = ("outlier", "contaminant")
_GUIDE = "https://sazerac.readthedocs.io/en/latest/usage.html#keeping-populations-apart"

_THEORY_KEYS = (
    "magnitude",
    "distributions",
    "slopes",
    "absolute_magnitude",
    "dispersion",
    "populations",
    "fractions",
    "order_by",
    "identified_by_priors",
    "outliers",
    "contaminants",
)
_POPULATION_KEYS = ("name", "distributions", "slopes", "magnitude_offset")


@dataclass(frozen=True)
class SNPopulation:
    """A named population that overrides theory-level properties.

    ``magnitude_offset`` is the prior on its shift from the absolute magnitude; None
    makes the population a magnitude reference.
    """

    name: str
    distributions: Mapping[str, Population] = field(default_factory=dict)
    slopes: Mapping[str, Standardization] = field(default_factory=dict)
    magnitude_offset: Prior | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"Population name must be a string, got {self.name!r}")
        if not self.name.isidentifier() or self.name in _RESERVED_NAMES:
            raise ValueError(
                f"Population name {self.name!r} must be a valid Python identifier, "
                f"because it is part of parameter names, and not one of the reserved "
                f"names {_RESERVED_NAMES}"
            )
        offset = self.magnitude_offset
        if offset is not None and not isinstance(offset, Prior):
            raise TypeError(
                f"magnitude_offset must be a Prior, got {type(offset).__name__}"
            )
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
    """Declares how observables are distributed and standardized, per population.

    Populations of the same form need ``order_by="x1"``, which lists them in ascending
    order of their mean of that observable, or ``identified_by_priors=True``, which
    says that your own priors already keep them apart. See `Keeping populations apart
    <https://sazerac.readthedocs.io/en/latest/usage.html#keeping-populations-apart>`_.
    Every theory has an ``Outliers`` component unless ``outliers=False``;
    ``contaminants`` are used only for data with type probabilities below 1.
    """

    def __init__(
        self,
        magnitude: str = "m_B",
        distributions: Mapping[str, Population] | None = None,
        slopes: Mapping[str, Standardization] | None = None,
        absolute_magnitude: Prior = DEFAULT_ABSOLUTE_MAGNITUDE,
        dispersion: Prior = DEFAULT_DISPERSION,
        populations: Sequence[SNPopulation] = (),
        fractions: Dirichlet = DEFAULT_FRACTIONS,
        order_by: str | None = None,
        identified_by_priors: bool = False,
        outliers: Outliers | Literal[False] = DEFAULT_OUTLIERS,
        contaminants: Contaminants | Literal[False] = False,
    ) -> None:
        for label, prior in (
            ("absolute_magnitude", absolute_magnitude),
            ("dispersion", dispersion),
        ):
            if not isinstance(prior, Prior):
                raise TypeError(f"{label} must be a Prior, got {type(prior).__name__}")
        if not isinstance(fractions, Dirichlet):
            raise TypeError(
                f"fractions must be a Dirichlet, got {type(fractions).__name__}"
            )
        if order_by is not None and not isinstance(order_by, str):
            raise TypeError(f"order_by must be an observable name, got {order_by!r}")
        if not isinstance(identified_by_priors, bool):
            raise TypeError(
                f"identified_by_priors must be a bool, got {identified_by_priors!r}"
            )
        if outliers is not False and not isinstance(outliers, Outliers):
            raise TypeError(
                f"outliers must be an Outliers component or False, got {outliers!r}"
            )
        if contaminants is not False and not isinstance(contaminants, Contaminants):
            raise TypeError(
                "contaminants must be a Contaminants component, such as "
                f"PolynomialContaminants(), or False, got {contaminants!r}"
            )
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
        self._fractions = fractions
        self._order_by = order_by
        self._identified_by_priors = identified_by_priors
        self._outliers = outliers
        self._contaminants = contaminants
        self._observables, self._resolved = self._resolve()
        # These raise if a width or distribution is missing or unused.
        self.outlier_widths()
        self.contaminant_priors()
        self._check_mixture()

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

    @property
    def fractions(self) -> Dirichlet:
        """Prior on the fraction of SNe in each population."""
        return self._fractions

    @property
    def order_by(self) -> str | None:
        """The observable whose population means are in ascending order."""
        return self._order_by

    @property
    def identified_by_priors(self) -> bool:
        """Whether the declared priors alone keep the populations apart."""
        return self._identified_by_priors

    @property
    def outliers(self) -> Outliers | Literal[False]:
        """The outlier component, or False without one."""
        return self._outliers

    @property
    def contaminants(self) -> Contaminants | Literal[False]:
        """The contaminant component, or False without one."""
        return self._contaminants

    def replace(
        self,
        *,
        magnitude: str | None = None,
        distributions: Mapping[str, Population] | None = None,
        slopes: Mapping[str, Standardization] | None = None,
        absolute_magnitude: Prior | None = None,
        dispersion: Prior | None = None,
        populations: Sequence[SNPopulation] | None = None,
        fractions: Dirichlet | None = None,
        order_by: str | None = None,
        identified_by_priors: bool | None = None,
        outliers: Outliers | Literal[False] | None = None,
        contaminants: Contaminants | Literal[False] | None = None,
    ) -> SNTheory:
        """Return a new theory with the given parts changed; None means unchanged.

        ``distributions`` and ``slopes`` merge by observable; ``populations`` is
        replaced as a whole; ``outliers=False`` and ``contaminants=False`` remove
        those components. Removing ``order_by`` needs a new ``SNTheory``.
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
            fractions=self._fractions if fractions is None else fractions,
            order_by=self._order_by if order_by is None else order_by,
            identified_by_priors=(
                self._identified_by_priors
                if identified_by_priors is None
                else identified_by_priors
            ),
            outliers=self._outliers if outliers is None else outliers,
            contaminants=self._contaminants if contaminants is None else contaminants,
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

    def _check_mixture(self) -> None:
        """Check the options that relate populations to each other."""
        if self._populations and all(
            p.magnitude_offset is not None for p in self._populations
        ):
            raise ValueError(
                "Every population has a magnitude_offset; leave it out of one, which "
                "is then the reference that the absolute magnitude describes"
            )
        if self._order_by is None:
            return
        if self._identified_by_priors:
            raise ValueError(
                "Give either order_by or identified_by_priors=True, not both"
            )
        if len(self._populations) < 2:
            return
        obs = self._order_by
        if obs not in self._observables:
            raise ValueError(
                f"order_by={obs!r} is not an observable with a distribution; "
                f"choose one of {list(self._observables)}"
            )
        for name, props in self._resolved.items():
            component, own = props[obs]
            where = f"order_by={obs!r}: population {name!r}"
            if not own:
                raise ValueError(
                    f"{where} uses the shared {obs!r} distribution, so its mean "
                    "cannot be ordered; give every population its own distribution, "
                    "order by an observable whose distributions differ, or use "
                    "identified_by_priors=True"
                )
            assert isinstance(component, Population)
            kind = type(component).__name__
            if component.location is None:
                raise ValueError(
                    f"{where} uses {kind}, which declares no location parameter "
                    "(the name of its mean)"
                )
            prior = component.resolved_priors().get(component.location)
            if not isinstance(prior, priors.Normal):
                raise ValueError(
                    f"{where} needs a Normal prior on {component.location!r}, "
                    f"got {type(prior).__name__}"
                )

    def check_identified(self) -> None:
        """Raise if populations of the same form could swap labels.

        Two populations have the same form when every observable has the same
        distribution class in both; slope classes do not tell populations apart.
        """
        if self._order_by is not None or self._identified_by_priors:
            return
        for (a, first), (b, second) in combinations(self._resolved.items(), 2):
            if all(
                type(first[obs][0]) is type(second[obs][0]) for obs in self._observables
            ):
                raise ValueError(
                    f"Populations {a!r} and {b!r} have the same form, so they could "
                    "swap labels during sampling. Use order_by (for example "
                    'order_by="x1") to list the populations in ascending order of '
                    "their mean of that observable. Use identified_by_priors=True if "
                    f"your own priors already keep them apart. See {_GUIDE}"
                )

    def standardized_observables(self) -> tuple[str, ...]:
        """Return observables with a latent distribution in declaration order."""
        return self._observables

    def outlier_widths(self) -> dict[str, Prior]:
        """Return the outlier width prior of each standardized observable, if any."""
        if self._outliers is False:
            return {}
        return self._outliers.widths_for(self._magnitude, self._observables)

    def contaminant_priors(self) -> dict[str, Prior]:
        """Return the priors of the contaminants' own parameters, except slopes."""
        if self._contaminants is False:
            return {}
        unused = [o for o in self._contaminants.slopes if o not in self._observables]
        if unused:
            raise ValueError(
                f"The contaminants have a slope for {unused}, which the theory does "
                f"not use; its observables are {list(self._observables)}"
            )
        return self._contaminants.priors_for(self._magnitude, self._observables)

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
            *self._mixture_lines(),
            f"outliers: {'none' if self._outliers is False else 'included'}",
            f"contaminants: {self._contaminant_line()}",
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

    def _contaminant_line(self) -> str:
        """Return the contaminant component's name and probability limit."""
        if self._contaminants is False:
            return "none"
        limit = self._contaminants.probability_limit
        return f"{type(self._contaminants).__name__}, probability limit {limit}"

    def _mixture_lines(self) -> list[str]:
        """Return the summary lines of the options that relate populations."""
        lines = [
            f"magnitude offset [{p.name}] prior: {p.magnitude_offset}"
            for p in self._populations
            if p.magnitude_offset is not None
        ]
        several = len(self._populations) > 1
        if several:
            lines.append(f"fractions prior: {self._fractions}")
        if self._order_by is not None:
            order = " < ".join(self._resolved)
            how = order if several else "ignored with one population"
            lines.append(f"populations: ordered by mean {self._order_by}, {how}")
        elif self._identified_by_priors:
            lines.append("populations: identified by priors")
        return lines

    def _component_lines(self) -> list[str]:
        """Return one line per component in use, with its fixed settings."""
        rows: dict[str, str] = {}

        def add(label: str, component: Component) -> None:
            settings = component.settings()
            text = type(component).__name__
            if settings:
                values = ", ".join(f"{k}={v}" for k, v in settings.items())
                text += f"  {values} (fixed)"
            rows[label] = text

        for obs in self._observables:
            for key, role in ((obs, "population"), (f"{obs}_slope", "standardization")):
                for name, props in self._resolved.items():
                    if key not in props:
                        continue
                    component, own = props[key]
                    add(f"{obs} {role} [{name}]" if own else f"{obs} {role}", component)
        if self._contaminants is not False:
            for obs, slope in self._contaminants.slopes.items():
                add(f"{obs} standardization [contaminant]", slope)
        width = max((len(label) for label in rows), default=0)
        return [f"  {label.ljust(width)}  {text}" for label, text in rows.items()]

    def to_spec(self) -> dict[str, Any]:
        """Return a canonical JSON-safe dict that ``from_spec`` rebuilds."""
        outliers: dict[str, Any] | Literal[False] = False
        if self._outliers is not False:
            # Write the defaults in use too, so the spec states every prior.
            widths = {k: v.to_spec() for k, v in self.outlier_widths().items()}
            outliers = {**self._outliers.to_spec(), "widths": widths}
        contaminants: dict[str, Any] | Literal[False] = False
        if self._contaminants is not False:
            contaminants = self._contaminants.spec_for(self._observables)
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
                    "magnitude_offset": (
                        None
                        if p.magnitude_offset is None
                        else p.magnitude_offset.to_spec()
                    ),
                }
                for p in self._populations
            ],
            "fractions": self._fractions.to_spec(),
            "order_by": self._order_by,
            "identified_by_priors": self._identified_by_priors,
            "outliers": outliers,
            "contaminants": contaminants,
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
            offset = entry["magnitude_offset"]
            pops.append(
                SNPopulation(
                    entry["name"],
                    _populations(entry["distributions"]),
                    _standardizations(entry["slopes"]),
                    None if offset is None else priors.from_spec(offset),
                )
            )
        fractions = priors.from_spec(spec["fractions"])
        if not isinstance(fractions, Dirichlet):
            raise ValueError("'fractions' in theory spec must be a Dirichlet prior")
        return cls(
            magnitude=spec["magnitude"],
            distributions=_populations(spec["distributions"]),
            slopes=_standardizations(spec["slopes"]),
            absolute_magnitude=priors.from_spec(spec["absolute_magnitude"]),
            dispersion=priors.from_spec(spec["dispersion"]),
            populations=pops,
            fractions=fractions,
            order_by=spec["order_by"],
            identified_by_priors=spec["identified_by_priors"],
            outliers=_optional("outliers", spec["outliers"]),
            contaminants=_optional("contaminants", spec["contaminants"]),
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


def _optional(kind: str, spec: Any) -> Any:
    """Rebuild a component that a theory can leave out, where the spec is false."""
    if spec is False:
        return False
    if not isinstance(spec, Mapping):
        raise ValueError(
            f"{kind!r} in theory spec must be a component spec or false, got {spec!r}"
        )
    return components.from_spec(kind, spec)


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
