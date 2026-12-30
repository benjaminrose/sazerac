"""Components for objects that the SN Ia populations do not describe."""

from __future__ import annotations

import math
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from itertools import product
from types import MappingProxyType
from typing import Any, ClassVar, NamedTuple

import numpy as np
import pytensor.tensor as pt
from pytensor.tensor import TensorVariable

from sazerac import components
from sazerac import priors as _priors
from sazerac.components import Component, TensorLike
from sazerac.populations import (
    GaussianForm,
    GaussianMixtureForm,
    Population,
)
from sazerac.populations import (
    Normal as NormalPopulation,
)
from sazerac.priors import (
    Beta,
    HalfCauchy,
    HalfNormal,
    Normal,
    Prior,
    TruncatedNormal,
    Uniform,
)
from sazerac.standardizations import Standardization

__all__ = [
    "ContaminantTerm",
    "Contaminants",
    "Outliers",
    "PolynomialContaminants",
    "contaminant_weight",
]


class Outliers(Component):
    """Objects that no population describes, as one broad, unstandardized Gaussian
    around the mean SN Ia magnitude and zero for every other observable.

    ``widths`` are the priors on its standard deviation in those observables, added to
    the defaults for x1 and c; the prior ``sigma`` is for its width in magnitude.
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
        _check_fraction(self.resolved_priors()["fraction"])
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
        or if one that differs from its default is for an unused observable."""
        if magnitude in self._widths:
            raise ValueError(
                f"Outliers has a width for the magnitude {magnitude!r}; set that one "
                "with priors={'sigma': ...}"
            )
        # An unused default is harmless, and a spec lists the defaults it used.
        unused = [
            obs
            for obs, prior in self._widths.items()
            if obs not in observables and prior != self.default_widths.get(obs)
        ]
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
                f"The outlier component has no default width for {missing}. Check the "
                f"spelling: the observables with a default are "
                f"{list(self.default_widths)}. For another observable, give a prior "
                f"with outliers=Outliers(widths={{{example}}}), or remove the "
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


def _check_fraction(prior: Prior) -> None:
    """Raise unless the prior on the outlier fraction stays within 0 and 1."""
    if isinstance(prior, Beta):
        return
    if (
        isinstance(prior, (Uniform, TruncatedNormal))
        and prior.lower >= 0
        and prior.upper <= 1
    ):
        return
    raise ValueError(
        f"The prior on the outlier fraction cannot be {prior}; use a Beta, or a "
        "Uniform or TruncatedNormal with both bounds in [0, 1]"
    )


def contaminant_weight(
    type_probability: np.ndarray, scale: TensorLike, limit: float
) -> TensorVariable:
    """Return each SN's probability of being a contaminant, zero for a NaN entry.

    One minus the type probability is kept within ``limit`` of 0 and 1, then scaled
    as in Kessler & Scolnic (2017), Eqs. 6 and 7.
    """
    _check_limit(limit)
    present = np.isfinite(type_probability)
    q = np.where(present, np.clip(1.0 - type_probability, limit, 1.0 - limit), 0.0)
    # Without this, a NaN scale would reach the gradient through an SN without a type
    # probability.
    safe: Any = pt.switch(present, scale, 1.0)
    return safe * q / (1.0 - q + safe * q)


class ContaminantTerm(NamedTuple):
    """One Gaussian of the contaminants' distribution, with one value for all SNe or
    one per SN in every field.

    ``magnitude`` is relative to mu(z) + M_B, and its width replaces ``sigma_int``;
    ``observables`` are the true values, which shift the magnitude if ``standardized``.
    """

    weight: TensorLike
    magnitude: GaussianForm
    observables: Mapping[str, GaussianForm]
    standardized: bool


class Contaminants(Component, abstract=True):
    """Misclassified transients in a photometric sample, as a sum of Gaussians.

    A subclass writes ``terms``, and ``scale`` if S is not constant, with PyTensor
    functions of its parameters, which are scalars, or vectors if ``dims`` lists them.
    """

    kind = "contaminants"
    params = {"scale": Uniform(0.0, 10.0)}
    settings_keys: ClassVar[tuple[str, ...]] = ("probability_limit",)
    probability_limit: float = 0.001
    slopes: Mapping[str, Standardization] = MappingProxyType({})
    """Slopes of the contaminants' own, by observable; the others are shared."""

    def __init__(
        self,
        priors: Mapping[str, Prior] | None = None,
        probability_limit: float | None = None,
    ) -> None:
        super().__init__(priors)
        if probability_limit is not None:
            self.probability_limit = probability_limit
        _check_limit(self.probability_limit)
        if "scale" in self.resolved_priors():
            _check_not_negative("scale", self.resolved_priors()["scale"])

    @abstractmethod
    def terms(
        self, z: np.ndarray, observables: tuple[str, ...], **params: TensorVariable
    ) -> Sequence[ContaminantTerm]:
        """Return the Gaussian terms, whose weights are positive and sum to 1.

        ``z`` holds the SNe with a type probability, the same array in every call.
        """

    def scale(self, z: np.ndarray, **params: TensorVariable) -> TensorLike:
        """Return S, the factor on the odds of being a contaminant, per SN or for all;
        by default the parameter ``scale``."""
        if "scale" not in params:
            raise ValueError(
                f"{type(self).__name__} has no parameter 'scale', the factor S on the "
                "odds of being a contaminant. Add a prior for it to params, or write "
                "the method scale()"
            )
        return params["scale"]

    def dims(self, z: np.ndarray) -> Mapping[str, tuple[str, Sequence[Any]]]:
        """Return the dimension name and coordinate values of each vector parameter."""
        return {}

    def priors_for(
        self, magnitude: str, observables: tuple[str, ...]
    ) -> dict[str, Prior]:
        """Return the prior of every parameter that a theory's observables need."""
        return self.resolved_priors()

    def spec_for(self, observables: tuple[str, ...]) -> dict[str, Any]:
        """Return ``to_spec`` with the defaults that a theory's observables use."""
        return self.to_spec()

    def settings(self) -> dict[str, Any]:
        """Return the probability limit."""
        return {"probability_limit": self.probability_limit}


class PolynomialContaminants(Contaminants):
    """Contaminants whose mean offset and log scatter are quadratics through three
    ``redshifts`` (default: the minimum, the 98th percentile and their midpoint), and
    constant outside them.

    ``distributions`` (added to the defaults for x1 and c) and ``slopes`` are the
    contaminants' own; slopes that are not given are those of the SNe Ia.
    """

    params = {
        "offset": Normal(1.0, 1.0),
        "sigma": TruncatedNormal(1.0, 0.5, 0.2, 3.0),
        **Contaminants.params,
    }
    settings_keys = ("redshifts", "probability_limit", "slopes", "distributions")
    default_distributions: ClassVar[Mapping[str, Population]] = MappingProxyType(
        {
            "x1": NormalPopulation(
                {
                    "mu": Normal(0.0, 1.0),
                    "sigma": TruncatedNormal(1.0, 1.0, 0.2, 5.0),
                }
            ),
            "c": NormalPopulation(
                {
                    "mu": Normal(0.0, 0.2),
                    "sigma": TruncatedNormal(0.15, 0.15, 0.02, 1.0),
                }
            ),
        }
    )

    def __init__(
        self,
        redshifts: tuple[float, float, float] | None = None,
        probability_limit: float = 0.001,
        slopes: Mapping[str, Standardization] | None = None,
        distributions: Mapping[str, Population] | None = None,
        priors: Mapping[str, Prior] | None = None,
    ) -> None:
        super().__init__(priors, probability_limit)
        _check_not_negative("sigma", self.resolved_priors()["sigma"])
        self._redshifts = None
        if redshifts is not None:
            self._redshifts = tuple(float(z) for z in redshifts)
            if len(self._redshifts) != 3 or not _increasing(self._redshifts):
                raise ValueError(
                    "redshifts must be three different finite values in ascending "
                    f"order, got {redshifts}"
                )
        self.slopes = MappingProxyType(dict(slopes or {}))
        self._distributions = dict(distributions or {})
        for label, given, base in (
            ("slopes", self.slopes, Standardization),
            ("distributions", self._distributions, Population),
        ):
            for obs, component in given.items():
                if not isinstance(component, base):
                    raise TypeError(
                        f"PolynomialContaminants {label}[{obs!r}] must be a "
                        f"{base.__name__}, got {type(component).__name__}"
                    )

    @property
    def redshifts(self) -> tuple[float, ...] | None:
        """The three given redshifts, or None if the data set them."""
        return self._redshifts

    @property
    def distributions(self) -> dict[str, Population]:
        """The distribution of each observable, including unused defaults."""
        return {**self.default_distributions, **self._distributions}

    def priors_for(
        self, magnitude: str, observables: tuple[str, ...]
    ) -> dict[str, Prior]:
        """Return the priors for a theory's observables, raising if one has no
        distribution or if one that differs from its default is not used."""
        if magnitude in self._distributions:
            raise ValueError(
                f"PolynomialContaminants has a distribution for the magnitude "
                f"{magnitude!r}; set that one with "
                "priors={'offset': ..., 'sigma': ...}"
            )
        # An unused default is harmless, and a spec lists the defaults it used.
        defaults = self.default_distributions
        unused = [
            obs
            for obs, dist in self._distributions.items()
            if obs not in observables
            and not (
                obs in defaults
                and type(dist) is type(defaults[obs])
                and dist.to_spec() == defaults[obs].to_spec()
            )
        ]
        if unused:
            raise ValueError(
                f"PolynomialContaminants has a distribution for {unused}, which the "
                f"theory does not use; its observables are {list(observables)}"
            )
        distributions = self.distributions
        missing = [obs for obs in observables if obs not in distributions]
        if missing:
            example = ", ".join(f"{obs!r}: populations.Normal(...)" for obs in missing)
            raise ValueError(
                f"The contaminants have no default distribution for {missing}. Check "
                "the spelling: the observables with a default are "
                f"{list(defaults)}. For another observable, use "
                f"contaminants=PolynomialContaminants(distributions={{{example}}})"
            )
        out = self.resolved_priors()
        for obs in observables:
            for name, prior in distributions[obs].resolved_priors().items():
                out[f"{obs}_{name}"] = prior
        return out

    def dims(self, z: np.ndarray) -> Mapping[str, tuple[str, Sequence[float]]]:
        """Return the redshifts at which the offset and scatter are parameters."""
        nodes = self._nodes(z)
        return {"offset": ("redshift", nodes), "sigma": ("redshift", nodes)}

    def terms(
        self, z: np.ndarray, observables: tuple[str, ...], **params: TensorVariable
    ) -> list[ContaminantTerm]:
        """Return one standardized term, or one per combination of Gaussians."""
        nodes = self._nodes(z)
        inside = np.clip(z, nodes[0], nodes[2])
        basis = np.ones((len(z), 3))  # Lagrange polynomials: 1 at their own node
        for j, k in product(range(3), repeat=2):
            if j != k:
                basis[:, j] *= (inside - nodes[k]) / (nodes[j] - nodes[k])
        magnitude = GaussianForm(
            mean=pt.dot(basis, params["offset"]),
            sigma=pt.exp(pt.dot(basis, pt.log(params["sigma"]))),
        )
        gaussians = []
        for obs in observables:
            dist = self.distributions[obs]
            own = {p: params[f"{obs}_{p}"] for p in dist.resolved_priors()}
            form = dist.form(**own)
            if isinstance(form, GaussianForm):
                form = GaussianMixtureForm([1.0], [form.mean], [form.sigma])
            gaussians.append(
                list(zip(form.weights, form.means, form.sigmas, strict=True))
            )
        return [
            ContaminantTerm(
                weight=math.prod(w for w, _, _ in choice),
                magnitude=magnitude,
                observables={
                    obs: GaussianForm(mean, sigma)
                    for obs, (_, mean, sigma) in zip(observables, choice, strict=True)
                },
                standardized=True,
            )
            for choice in product(*gaussians)
        ]

    def _nodes(self, z: np.ndarray) -> tuple[float, ...]:
        """Return the given redshifts, or those that the data set."""
        if self._redshifts is not None:
            return self._redshifts
        # Not the maximum: a few very distant SNe would stretch the curve over a range
        # with almost no data.
        low, high = float(np.min(z)), float(np.quantile(z, 0.98))
        nodes = (low, (low + high) / 2, high)
        if len(np.unique(z)) < 3 or not _increasing(nodes):
            raise ValueError(
                "PolynomialContaminants needs SNe with a type probability at three or "
                "more different redshifts, spread enough that their minimum, 98th "
                f"percentile and midpoint differ; got {nodes}. Give three values with "
                "redshifts="
            )
        return nodes

    def settings(self) -> dict[str, Any]:
        """Return the constructor arguments as given; default distributions are left
        out."""
        return {
            "redshifts": None if self._redshifts is None else list(self._redshifts),
            **super().settings(),
            "slopes": {obs: c.to_spec() for obs, c in self.slopes.items()},
            "distributions": {
                obs: c.to_spec() for obs, c in self._distributions.items()
            },
        }

    def spec_for(self, observables: tuple[str, ...]) -> dict[str, Any]:
        """Return ``to_spec`` with every distribution that is used, also defaults."""
        used = {obs: self.distributions[obs].to_spec() for obs in observables}
        return {**self.to_spec(), "distributions": used}

    @classmethod
    def parse_settings(cls, settings: Mapping[str, Any]) -> dict[str, Any]:
        """Rebuild the slopes and distributions from their specs."""
        out = dict(settings)
        for key, kind in (
            ("slopes", "standardization"),
            ("distributions", "population"),
        ):
            if key not in out:
                continue
            if not isinstance(out[key], Mapping):
                raise ValueError(f"{key!r} in contaminants spec must be a mapping")
            out[key] = {k: components.from_spec(kind, v) for k, v in out[key].items()}
        return out


def _increasing(values: Sequence[float]) -> bool:
    """Tell whether finite values are in strictly ascending order."""
    return all(map(math.isfinite, values)) and all(
        a < b for a, b in zip(values[:-1], values[1:], strict=True)
    )


def _check_limit(limit: float) -> None:
    """Raise unless the probability limit is between 0 and 0.5."""
    if not 0 < limit < 0.5:
        raise ValueError(f"probability_limit must be between 0 and 0.5, got {limit}")


def _check_not_negative(name: str, prior: Prior) -> None:
    """Raise unless the prior on a contaminant parameter excludes negative values."""
    if isinstance(prior, (Beta, HalfNormal, HalfCauchy)):
        return
    if isinstance(prior, (Uniform, TruncatedNormal)) and prior.lower >= 0:
        return
    raise ValueError(
        f"The prior on the contaminants' {name!r} cannot be {prior}, because "
        f"{name!r} cannot be negative; use a HalfNormal, HalfCauchy or Beta, or a "
        "Uniform or TruncatedNormal with a lower bound of 0 or more"
    )
