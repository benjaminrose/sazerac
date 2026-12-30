"""Combine data, theory and cosmology into a model, then sample and check it."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import graphviz
import numpy as np
import pymc as pm
import xarray

from sazerac.builder import (
    build_model,
    component_names,
    contaminant_dims,
    ordered_means,
    parameter_groups,
    parameter_priors,
)
from sazerac.contaminants import Contaminants, Outliers
from sazerac.cosmology import Cosmology
from sazerac.diagnostics import ConvergenceWarning, check_convergence
from sazerac.graph import model_graph, save_graph
from sazerac.populations import Population
from sazerac.priors import Dirichlet, Prior
from sazerac.sndata import SNData
from sazerac.sntheory import SNPopulation, SNTheory
from sazerac.spec import model_to_spec
from sazerac.standardizations import Standardization

__all__ = ["Sazerac"]


_READ_ONLY = ("data", "theory", "cosmology", "name", "model")


class Sazerac:
    """A validated analysis of SN data under a theory and cosmology, with its model.

    The inputs and the model are read-only, so they always describe the same analysis.
    """

    def __init__(
        self,
        data: SNData,
        theory: SNTheory,
        cosmology: Cosmology,
        name: str = "sazerac",
    ) -> None:
        self._data = data
        self._theory = theory
        self._cosmology = cosmology
        self._name = name
        self._model = build_model(data, theory, cosmology, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _READ_ONLY:
            raise AttributeError(
                f"{name!r} is read-only, because the model is built from the inputs "
                "once; use replace() to build a new one (see the usage guide)"
            )
        super().__setattr__(name, value)

    @property
    def data(self) -> SNData:
        """The observed supernovae."""
        return self._data

    @property
    def theory(self) -> SNTheory:
        """The declared SN theory."""
        return self._theory

    @property
    def cosmology(self) -> Cosmology:
        """The cosmology component."""
        return self._cosmology

    @property
    def name(self) -> str:
        """The analysis label."""
        return self._name

    @property
    def model(self) -> pm.Model:
        """The PyMC model built from the inputs."""
        return self._model

    def replace(
        self,
        *,
        data: SNData | None = None,
        theory: SNTheory | None = None,
        cosmology: Cosmology | None = None,
        name: str | None = None,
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
    ) -> Sazerac:
        """Return a new, unsampled analysis with the given parts changed.

        ``None`` means unchanged; ``outliers=False`` and ``contaminants=False`` remove
        those components. The arguments from ``magnitude`` on go to
        ``SNTheory.replace`` and cannot be combined with ``theory``.
        """
        arguments = {
            "magnitude": magnitude,
            "distributions": distributions,
            "slopes": slopes,
            "absolute_magnitude": absolute_magnitude,
            "dispersion": dispersion,
            "populations": populations,
            "fractions": fractions,
            "order_by": order_by,
            "identified_by_priors": identified_by_priors,
            "outliers": outliers,
            "contaminants": contaminants,
        }
        theory_changes: dict[str, Any] = {
            k: v for k, v in arguments.items() if v is not None
        }
        if theory is not None and theory_changes:
            raise TypeError(
                f"give either theory or {sorted(theory_changes)} to replace(), not both"
            )
        if theory is None:
            theory = self.theory
            if theory_changes:
                theory = theory.replace(**theory_changes)
        return type(self)(
            data=self.data if data is None else data,
            theory=theory,
            cosmology=self.cosmology if cosmology is None else cosmology,
            name=self.name if name is None else name,
        )

    def sample(
        self,
        draws: int = 1000,
        tune: int = 1000,
        chains: int = 4,
        nuts_sampler: str = "nutpie",
        random_seed: int | None = None,
        **kwargs: Any,
    ) -> xarray.DataTree:
        """Sample the posterior, storing the pointwise log-likelihood and model spec.

        The log-likelihood is always stored (overriding ``idata_kwargs``); each "obs"
        term is the full per-SN marginal, though its observed value is the m_B column.
        """
        idata_kwargs = dict(kwargs.pop("idata_kwargs", None) or {})
        idata_kwargs.pop("log_likelihood", None)  # computed below instead
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            nuts_sampler=nuts_sampler,
            random_seed=random_seed,
            model=self.model,
            idata_kwargs=idata_kwargs,
            **kwargs,
        )
        pm.compute_log_likelihood(
            idata, var_names=["obs"], model=self.model, progressbar=False
        )
        idata.attrs["sazerac_spec"] = json.dumps(
            model_to_spec(self.theory, self.cosmology)
        )
        report = check_convergence(idata)
        if not report.ok:
            warnings.warn(str(report), ConvergenceWarning, stacklevel=2)
        return idata

    def graph(self, **kwargs: Any) -> graphviz.Digraph:
        """Draw the sampled model with parameters boxed by role, without sampling.

        Takes ``var_names`` and ``graph_attr``, as in ``graph.model_graph``.
        """
        groups = parameter_groups(self.theory, self.cosmology, self.data)
        return model_graph(self.model, groups, **kwargs)

    def save_graph(self, path: str | os.PathLike[str], **kwargs: Any) -> Path:
        """Write ``graph(**kwargs)`` to ``path``, as in ``graph.save_graph``."""
        return save_graph(self.graph(**kwargs), path)

    def summary(self) -> str:
        """Return the theory summary, each parameter's prior and the cosmology."""
        priors = parameter_priors(self.theory, self.cosmology, self.data)
        width = max(len(n) for n in priors)
        lines = [
            f"analysis: {self.name}",
            f"supernovae: {self.data.n_sn}",
            f"mixture components: {', '.join(component_names(self.theory, self.data))}",
            f"contaminants in this model: {self._contaminant_status()}",
            "",
            self.theory.summary(),
            "",
            f"cosmology: {type(self.cosmology).__name__} {self.cosmology.settings()}",
            "",
            "parameters:",
            *(f"  {n.ljust(width)}  {p}" for n, p in priors.items()),
        ]
        for dim, values in dict(
            contaminant_dims(self.theory, self.data).values()
        ).items():
            shown = ", ".join(
                f"{v:.4g}" if isinstance(v, float) else str(v) for v in values
            )
            lines.append(f"  {dim}: {shown}")
        order = ordered_means(self.theory)
        if order is not None:
            vector, means = order
            lines.append(f"  ordered: {' < '.join(means)} (sampled as {vector})")
        return "\n".join(lines)

    def _contaminant_status(self) -> str:
        """Say whether the contaminants are in the model, and why."""
        declared = self.theory.contaminants is not False
        probability = self.data.type_probability
        if probability is None:
            why = "the data has no type probabilities"
        elif not self.data.is_photometric:
            why = "every type probability is 1"
        elif declared:
            n_typed = int(np.isfinite(probability).sum())
            return f"active, {n_typed} supernovae have a type probability"
        else:
            return "none declared, although the data has type probabilities below 1"
        return f"{'inactive' if declared else 'none declared'}, {why}"

    def __repr__(self) -> str:
        return (
            f"Sazerac(name={self.name!r}, n_sn={self.data.n_sn}, "
            f"theory={self.theory!r}, cosmology={type(self.cosmology).__name__})"
        )
