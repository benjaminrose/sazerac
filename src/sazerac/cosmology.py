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

__all__ = ["Cosmology", "FlatLambdaCDM", "Fixed"]

_C_KMS = 299792.458
_GL_NODES = 8
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_GL_NODES)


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

        Integrates 1/E over [0, max(z)] with Gauss-Legendre nodes on each interval
        between consecutive sorted unique redshifts.
        """
        z = _check_z(z)
        zs, inverse = np.unique(z, return_inverse=True)
        lo = np.concatenate([[0.0], zs[:-1]])
        half = (zs - lo) / 2
        nodes = lo[:, None] + half[:, None] * (_GL_X[None, :] + 1)
        inv_e = 1.0 / self.E(pt.constant(nodes), **params)
        pieces = pt.sum(inv_e * (half[:, None] * _GL_W[None, :]), axis=1)
        integral = pt.cumsum(pieces)[inverse.reshape(-1)].reshape(z.shape)
        d_l = (1.0 + z) * (_C_KMS / self.H0_REF) * integral
        return 5.0 * pt.log10(d_l) + 25.0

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
