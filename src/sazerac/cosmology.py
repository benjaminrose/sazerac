"""Cosmology components with an in-graph distance modulus."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar

import astropy.cosmology
import astropy.units as u
import numpy as np
import pytensor.tensor as pt
from astropy.cosmology import FLRW
from pytensor.tensor import TensorVariable

from sazerac import priors
from sazerac.components import Component
from sazerac.priors import Prior

__all__ = [
    "Cosmology",
    "FlatLambdaCDM",
    "FlatwCDM",
    "Flatw0waCDM",
    "LambdaCDM",
    "Fixed",
]

_C_KMS = 299792.458
_GL_NODES = 8
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_NODES)
_MAX_STEP = 0.25  # widest redshift interval given one set of nodes
_MIN_E2 = 1e-12  # floor on E^2, so impossible universes still give finite numbers


def _check_z(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(z)):
        raise ValueError("z must be finite")
    if np.any(z <= 0):
        raise ValueError(f"z must be positive; got min(z) = {z.min()}")
    return z


class Cosmology(Component, abstract=True):
    """A cosmological model giving E(z) and the distance modulus at fixed H0."""

    kind = "cosmology"
    H0_REF: ClassVar[float] = 70.0

    @abstractmethod
    def E(self, z: TensorVariable, **params: TensorVariable) -> TensorVariable:
        """Return the dimensionless Hubble rate H(z) / H0."""

    def distmod(self, z: np.ndarray, **params: TensorVariable) -> TensorVariable:
        """Return the distance modulus at redshifts ``z`` for a flat universe.

        An override must return ``+inf`` for every SN when the parameters make the
        universe impossible; ``build_model`` then gives each a log-likelihood of -inf.
        """
        z = _check_z(z)
        integral = self._comoving_integral(z, **params)
        d_l = (1.0 + z) * (_C_KMS / self.H0_REF) * integral
        return 5.0 * pt.log10(d_l) + 25.0

    def _comoving_integral(
        self, z: np.ndarray, **params: TensorVariable
    ) -> TensorVariable:
        """Integrate 1/E from 0 to each of the already checked redshifts ``z``.

        Gauss-Legendre nodes go on each interval between sorted unique redshifts,
        with intervals wider than ``_MAX_STEP`` split into equal steps.
        """
        zs = np.unique(z)
        starts = np.concatenate([[0.0], zs[:-1]])
        steps = np.ceil((zs - starts) / _MAX_STEP).astype(int)
        edges = np.concatenate(
            [[0.0]]
            + [
                np.linspace(a, b, n + 1)[1:]
                for a, b, n in zip(starts, zs, steps, strict=True)
            ]
        )
        lo = edges[:-1]
        half = np.diff(edges) / 2
        nodes = lo[:, None] + half[:, None] * (_GL_X[None, :] + 1)
        inv_e = 1.0 / self.E(pt.constant(nodes), **params)
        pieces = pt.sum(inv_e * (half[:, None] * _GL_W[None, :]), axis=1)
        return pt.cumsum(pieces)[np.searchsorted(edges, z) - 1]

    def astropy(self, **values: float) -> FLRW:
        """Return the equivalent AstroPy cosmology for the given parameter values."""
        raise NotImplementedError(f"{type(self).__name__} has no AstroPy equivalent")


class FlatLambdaCDM(Cosmology):
    """Flat Lambda-CDM with matter density ``Om0`` and no radiation."""

    params = {"Om0": priors.Uniform(0.0, 1.0)}

    def E(self, z: TensorVariable, **params: TensorVariable) -> TensorVariable:
        om = params["Om0"]
        return pt.sqrt(om * (1.0 + z) ** 3 + 1.0 - om)

    def astropy(self, **values: float) -> FLRW:
        return astropy.cosmology.FlatLambdaCDM(H0=self.H0_REF, Om0=values["Om0"])


class FlatwCDM(Cosmology):
    """Flat wCDM with constant dark-energy equation of state ``w0``, no radiation."""

    params = {
        "Om0": priors.Uniform(0.0, 1.0),
        "w0": priors.Uniform(-2.0, 0.0),
    }

    def E(self, z: TensorVariable, **params: TensorVariable) -> TensorVariable:
        om, w0 = params["Om0"], params["w0"]
        dark_energy = (1.0 + z) ** (3.0 * (1.0 + w0))
        return pt.sqrt(om * (1.0 + z) ** 3 + (1.0 - om) * dark_energy)

    def astropy(self, **values: float) -> FLRW:
        return astropy.cosmology.FlatwCDM(
            H0=self.H0_REF, Om0=values["Om0"], w0=values["w0"]
        )


class Flatw0waCDM(Cosmology):
    """Flat cosmology with w(a) = ``w0`` + ``wa`` (1 - a) and no radiation."""

    params = {
        "Om0": priors.Uniform(0.0, 1.0),
        "w0": priors.Uniform(-10.0, 5.0),
        "wa": priors.Uniform(-20.0, 10.0),
    }

    def E(self, z: TensorVariable, **params: TensorVariable) -> TensorVariable:
        om, w0, wa = params["Om0"], params["w0"], params["wa"]
        dark_energy = (1.0 + z) ** (3.0 * (1.0 + w0 + wa)) * pt.exp(
            -3.0 * wa * z / (1.0 + z)
        )
        return pt.sqrt(om * (1.0 + z) ** 3 + (1.0 - om) * dark_energy)

    def astropy(self, **values: float) -> FLRW:
        return astropy.cosmology.Flatw0waCDM(
            H0=self.H0_REF, Om0=values["Om0"], w0=values["w0"], wa=values["wa"]
        )


class LambdaCDM(Cosmology):
    """Curved Lambda-CDM with Omega_Lambda = 1 - ``Om0`` - ``Ok0`` and no radiation."""

    params = {
        "Om0": priors.Uniform(0.0, 1.0),
        "Ok0": priors.Uniform(-1.2, 2.0),
    }

    @staticmethod
    def _e_squared(
        z: TensorVariable, Om0: TensorVariable, Ok0: TensorVariable
    ) -> TensorVariable:
        return Om0 * (1.0 + z) ** 3 + Ok0 * (1.0 + z) ** 2 + 1.0 - Om0 - Ok0

    def E(self, z: TensorVariable, **params: TensorVariable) -> TensorVariable:
        """Return H(z) / H0, with E^2 floored at ``_MIN_E2``."""
        return pt.sqrt(pt.maximum(self._e_squared(z, **params), _MIN_E2))

    def distmod(self, z: np.ndarray, **params: TensorVariable) -> TensorVariable:
        """Return the distance modulus, ``+inf`` for every SN if it is impossible.

        Impossible means no Big Bang (E^2 <= 0 within the range of ``z``) or an SN at
        or beyond the antipode of a closed universe.
        """
        z = _check_z(z)
        om, ok = params["Om0"], params["Ok0"]
        integral = self._comoving_integral(z, **params)
        x = ok * integral**2

        # E^2 is 1 at z = 0, so its minimum is at max(z) or at the stationary point.
        # The stationary point is a backstop: no known case needs it, because the
        # integral across such a minimum is already far beyond the antipode.
        z_max = z.max()
        z_stationary = pt.clip(-2.0 * ok / (3.0 * om) - 1.0, 0.0, z_max)
        no_big_bang = (self._e_squared(z_max, om, ok) <= 0.0) | (
            self._e_squared(z_stationary, om, ok) <= 0.0
        )
        impossible = no_big_bang | pt.any(x <= -(np.pi**2))

        # Transverse distance = integral * S(x), S = sinh(sqrt x) / sqrt x and its
        # continuation to x < 0. Unused branches get safe inputs, because an inf there
        # becomes 0 * inf = NaN in the gradient: without a Big Bang x is about -1e12,
        # where the unselected sinh overflows, and near x = 0 root would divide by 0.
        x = pt.switch(impossible, 0.0, x)
        near_flat = pt.abs(x) < 1e-3
        root = pt.sqrt(pt.switch(near_flat, 1.0, pt.abs(x)))
        curved = pt.switch(x > 0.0, pt.sinh(root), pt.sin(root)) / root
        series = 1.0 + x / 6.0 + x**2 / 120.0 + x**3 / 5040.0
        transverse = integral * pt.switch(near_flat, series, curved)
        d_l = (1.0 + z) * (_C_KMS / self.H0_REF) * transverse
        return pt.switch(impossible, np.inf, 5.0 * pt.log10(d_l) + 25.0)

    def astropy(self, **values: float) -> FLRW:
        """Return the AstroPy equivalent, whose distances fail for Omega_Lambda < 0."""
        om, ok = values["Om0"], values["Ok0"]
        return astropy.cosmology.LambdaCDM(H0=self.H0_REF, Om0=om, Ode0=1.0 - om - ok)


_UNITS = {"H0": u.km / u.s / u.Mpc, "Tcmb0": u.K, "m_nu": u.eV}


class Fixed(Cosmology):
    """A fixed AstroPy cosmology whose distances enter the graph as constants."""

    params: ClassVar[dict[str, Prior]] = {}

    def __init__(
        self,
        cosmology: FLRW | None = None,
        *,
        astropy_class: str | None = None,
        priors: Mapping[str, Prior] | None = None,
        **parameters: Any,
    ) -> None:
        super().__init__(priors)
        if (cosmology is None) == (astropy_class is None):
            raise ValueError("Give exactly one of `cosmology` or `astropy_class`")
        if cosmology is None:
            cls = getattr(astropy.cosmology, str(astropy_class), None)
            if not (isinstance(cls, type) and issubclass(cls, FLRW)):
                raise ValueError(
                    f"astropy_class {astropy_class!r} is not an FLRW cosmology "
                    "class in astropy.cosmology"
                )
            kwargs = {
                k: (np.asarray(v) * _UNITS[k] if k in _UNITS and v is not None else v)
                for k, v in parameters.items()
            }
            try:
                cosmology = cls(**kwargs)
            except TypeError as exc:
                raise ValueError(
                    f"Invalid parameters for astropy_class {astropy_class!r}: {exc}"
                ) from exc
        elif parameters:
            raise ValueError("Pass parameters only together with `astropy_class`")
        self._cosmology: FLRW = cosmology

    @classmethod
    def spec_settings_keys(cls, spec: Mapping[str, Any]) -> tuple[str, ...]:
        """Accept every non-reserved key; the constructor validates the names."""
        return tuple(k for k in spec if k not in ("type", "priors"))

    def settings(self) -> dict[str, Any]:
        out: dict[str, Any] = {"astropy_class": type(self._cosmology).__name__}
        for key, value in self._cosmology.parameters.items():
            if isinstance(value, u.Quantity):
                value = value.to(_UNITS[key]).value
            if key == "m_nu" and (value is None or not np.any(value)):
                continue
            out[key] = None if value is None else np.asarray(value).tolist()
        return out

    def E(self, z: Any, **params: TensorVariable) -> TensorVariable:
        z_np = z.eval() if isinstance(z, TensorVariable) else np.asarray(z)
        return pt.constant(np.asarray(self._cosmology.efunc(z_np)))

    def distmod(self, z: np.ndarray, **params: TensorVariable) -> TensorVariable:
        """Return the AstroPy distance modulus rescaled to H0_REF, as a constant."""
        z = _check_z(z)
        h0 = float(self._cosmology.H0.to(_UNITS["H0"]).value)
        mu = self._cosmology.distmod(z).value + 5.0 * np.log10(h0 / self.H0_REF)
        return pt.constant(np.asarray(mu))

    def astropy(self, **values: float) -> FLRW:
        return self._cosmology
