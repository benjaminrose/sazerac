"""Bayesian Type Ia supernova cosmology."""

from importlib.metadata import version as _version

from sazerac import populations, priors, standardizations
from sazerac.contaminants import Outliers, PolynomialContaminants
from sazerac.cosmology import Fixed, FlatLambdaCDM, Flatw0waCDM, FlatwCDM, LambdaCDM
from sazerac.sazerac import Sazerac
from sazerac.sndata import SNData
from sazerac.sntheory import SNPopulation, SNTheory

__all__ = [
    "SNData",
    "SNTheory",
    "SNPopulation",
    "Outliers",
    "PolynomialContaminants",
    "Sazerac",
    "FlatLambdaCDM",
    "FlatwCDM",
    "Flatw0waCDM",
    "LambdaCDM",
    "Fixed",
    "priors",
    "populations",
    "standardizations",
]

__version__ = _version("sazerac")
