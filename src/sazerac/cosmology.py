"""
* cosmo = unity.Cosmology(astropy.cosmology.LambdaCDM)
* if you want the astropy object you call it as cosmo.cosmology
* from unity.cosmology import LambdaCDM, wCDM.
"""

from dataclasses import dataclass

from astropy import cosmology


__all__ = ["Cosmology", "FlatLambdaCDM", "LambdaCDM", "wCDM", "w0waCDM"]


@dataclass
class Cosmology:
    """Class for supenrova specific cosmology options.

    cosmo_vars:
        List of variables to varry
    """

    cosmology: cosmology
    cosmo_vars: list[str]

    def distmod(self, z):
        return self.cosmology.distmod(z)


class FlatLambdaCDM(Cosmology):
    """A Cosmology class with the settings asosociated with Lambda_CDM"""

    def __init__(self, **kwargs):
        cosmology_ = cosmology.FlatLambdaCDM(**kwargs)
        cosmo_vars = ["Om0"]
        super().__init__(cosmology_, cosmo_vars)


class LambdaCDM(Cosmology):
    """A Cosmology class with the settings asosociated with Lambda_CDM"""

    def __init__(self, **kwargs):
        cosmology_ = cosmology.LambdaCDM(**kwargs)
        cosmo_vars = ["Om0", "Ode0"]
        super().__init__(cosmology_, cosmo_vars)


class wCDM(Cosmology):
    """A Cosmology class with the settings asosociated with wCDM"""

    def __init__(self, **kwargs):
        cosmology_ = cosmology.wCDM(**kwargs)
        cosmo_vars = ["Om0", "Ode0", "w0"]
        super().__init__(cosmology_, cosmo_vars)


class w0waCDM(Cosmology):
    """A Cosmology class with the settings asosociated with w0waCDM"""

    def __init__(self, **kwargs):
        cosmology_ = cosmology.w0waCDM(**kwargs)
        cosmo_vars = ["Om0", "Ode0", "w0", "wa"]
        super().__init__(cosmology_, cosmo_vars)
