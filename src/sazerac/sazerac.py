"""Combine data, theory and cosmology into a model, then sample and check it."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

import graphviz
import pymc as pm
import xarray

from sazerac.builder import build_model, parameter_groups, parameter_priors
from sazerac.cosmology import Cosmology
from sazerac.diagnostics import ConvergenceWarning, check_convergence
from sazerac.graph import model_graph, save_graph
from sazerac.sndata import SNData
from sazerac.sntheory import SNTheory
from sazerac.spec import model_to_spec

__all__ = ["Sazerac"]


class Sazerac:
    """A validated analysis of SN data under a theory and cosmology, with its model."""

    def __init__(
        self,
        data: SNData,
        theory: SNTheory,
        cosmology: Cosmology,
        name: str = "sazerac",
    ) -> None:
        self.data = data
        self.theory = theory
        self.cosmology = cosmology
        self.name = name
        self.model: pm.Model = build_model(data, theory, cosmology, name)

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
        groups = parameter_groups(self.theory, self.cosmology)
        return model_graph(self.model, groups, **kwargs)

    def save_graph(self, path: str | os.PathLike[str], **kwargs: Any) -> Path:
        """Write ``graph(**kwargs)`` to ``path``, as in ``graph.save_graph``."""
        return save_graph(self.graph(**kwargs), path)

    def summary(self) -> str:
        """Return the theory summary, each parameter's prior and the cosmology."""
        priors = parameter_priors(self.theory, self.cosmology)
        width = max(len(n) for n in priors)
        lines = [
            f"analysis: {self.name}",
            f"supernovae: {self.data.n_sn}",
            "",
            self.theory.summary(),
            "",
            f"cosmology: {type(self.cosmology).__name__} {self.cosmology.settings()}",
            "",
            "parameters:",
            *(f"  {n.ljust(width)}  {p}" for n, p in priors.items()),
        ]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"Sazerac(name={self.name!r}, n_sn={self.data.n_sn}, "
            f"theory={self.theory!r}, cosmology={type(self.cosmology).__name__})"
        )
