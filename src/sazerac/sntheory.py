"""
* sn = SNTheory(variables, standardization, population)
"""

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["SNTheory"]

# "uniform", "asymmetric gaussian", "double gaussian", "generalised normal"
_obs_parent_populations = ["normal", "skewed normal"]
_standardizations = ["linear", "step", "broken linear"]
# _standardization_priors = ["uniform", "gaussian"]


@dataclass()
class SNTheory:
    # these are still used in the __repl__ and __eq__ and other methods.
    variables: list[str]
    standardization: list[str]
    populations: list[str]

    def __init__(
        self,
        variables: list[str],
        standardization: list[str],
        populations: list[str],
    ):
        self.variables = variables
        self.standardization = standardization
        self.populations = populations
        self._validate()

    def _validate(self):
        self._validate_type(self.standardization)
        self._validate_type(self.populations)

        assert len(self.variables) == len(self.standardization) == len(self.populations)

        for type in self.standardization:
            if type not in _standardizations:
                raise RuntimeError(
                    f"Asked for standardization {type}. "
                    f"Must be one of {_standardizations}"
                )

        for type in self.populations:
            if type not in _obs_parent_populations:
                raise RuntimeError(
                    f"Asked for standardization {type}. "
                    f"Must be one of {_obs_parent_populations}"
                )

    def _validate_type(self, varibale):
        if not isinstance(varibale, Iterable) or isinstance(varibale, str):
            raise RuntimeError("Need an iterable that is not a string.")

    def append(
        self,
        variables: list[str],
        standardization: list[str],
        populations: list[str],
    ):
        self.variables += variables
        self.standardization += standardization
        self.populations += populations
        # This throws the error after it messes up the object. It crashes the
        # program, but you don't have a working SNTheory object anymore.
        self._validate()
