"""Bayesian Type Ia supernova cosmology."""

from importlib.metadata import version

from .cosmology import *  # noqa: F403
from .sazerac import *  # noqa: F403
from .sndata import *  # noqa: F403
from .sntheory import *  # noqa: F403

__version__ = version("sazerac")
