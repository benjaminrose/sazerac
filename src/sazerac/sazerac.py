"""
* scope = Scope(data, sn, cosmology)
* scope.sample(chains, ...)
"""

import warnings

import numpy as np
import pymc

from .sndata import SNData

# from .sntheory import SNTheory
# from .cosmology import Cosmology


__all__ = ["Sazerac"]


class Sazerac:
    """ksjdfl

    Does the docs show that Unity.model is the pymc model and can be sued with
    `pm.model_to_graphviz()`
    """

    def __init__(self, data, sntheory, cosmology, name="UNITY"):
        """ """
        self.name = name

        if isinstance(data, SNData):
            self.sndata = data
        else:
            self.sndata = SNData(data)
        self.data = self.sndata.data
        self._sntheory = sntheory
        self._cosmology = cosmology

        # make data a known type
        self._update_model()

    def __str__(self):
        doc = f"""Unity model using:
        {self.sntheory}
        
        {self.cosmology}
        
        {self.data[:5]}
        """
        return doc

    def __repr__(self):
        return f"Unity('{self.sntheory}', {self.cosmology})"

    def __eq__(self, other: object) -> bool:
        raise NotImplementedError

    def _update_model(self):
        self.model = pymc.Model(
            name=self.name,
            coords={
                "observation": np.arange(len(self.data)),
                "vars": np.arange(
                    len(self.sntheory.variables) + len(self.cosmology.cosmo_vars)
                ),
            },
        )

        with self.model:
            M0 = pymc.Uniform("M'_0", lower=-19.4, upper=-19.2)
            sigma_int = pymc.HalfCauchy("σ", 0.05)

        _standardization = []
        for pop, var, stand in zip(
            self.sntheory.populations,
            self.sntheory.variables,
            self.sntheory.standardization,
            strict=True,
        ):
            true_dist = self._add_population(
                pop,
                var,
                self.data[var],
                # TODO: This should be the error.
                self.data[var],
            )
            _standardization.append(self._add_standardization(stand, var, true_dist))

        ## start building up target_true_theory.
        # target = mu + M
        target = self.cosmology.distmod(self.data["z"]).value + M0
        for stand in _standardization:
            target -= stand

        if self.sndata.m_err in self.data.colnames:
            m_err = self.data[self.sndata.m_err]
        else:
            # TODO: placeholder until data always carries magnitude errors.
            m_err = np.full(len(self.data), 0.1)
            warnings.warn(
                f"Column '{self.sndata.m_err}' not found; "
                "using placeholder m_err = 0.1.",
                stacklevel=2,
            )

        with self.model:
            target_true = pymc.Normal(
                f"{self.sndata.m}_true",
                mu=target,
                sigma=sigma_int,
                dims="observation",
            )

            # Observed space parameters
            pymc.Normal(
                f"{self.sndata.m}",
                mu=target_true,
                sigma=m_err,
                observed=self.data[self.sndata.m],
                dims="observation",
            )

    def _add_standardization(self, type, var_name, true_dist):
        """
        Add the standardization
        """
        if type == "linear":
            with self.model:
                theta_cosmo = pymc.Uniform(f"θ_{var_name}", lower=1.2, upper=1.3)
                return pymc.math.tan(theta_cosmo) * true_dist
        elif type == "step":
            raise NotImplementedError
        elif type == "broken linear":
            raise NotImplementedError
            with self.model:
                self.theta_cosmo = pymc.Uniform(f"θ_{var_name}", lower=1.2, upper=1.3)
                self.delta_theta = pymc.Normal(f"Δ_θ_{var_name}", mu=0, sigma=0.15)
                return pymc.math.tan(theta_cosmo) * true_dist
        else:
            raise RuntimeError(f"Standardization {type} is not yet implimented")

    def _add_population(self, type, var_name, data, data_err):
        """ """
        if type == "skewed normal":
            with self.model:
                pop_mean = pymc.Cauchy(f"μ_{var_name}", alpha=0, beta=0.3)
                pop_scatter = pymc.Uniform(f"σ_{var_name}", lower=0.01, upper=0.2)
                pop_skewness = pymc.Uniform(f"α_{var_name}", lower=-0.1, upper=2.0)

                true = pymc.SkewNormal(
                    f"{var_name}_true",
                    mu=pop_mean,
                    sigma=pop_scatter,
                    alpha=pop_skewness,
                    dims="observation",
                )

                pymc.Normal(f"{var_name}", mu=true, sigma=data_err, observed=data)
        elif type == "normal":
            with self.model:
                pop_mean = pymc.Cauchy(f"μ_{var_name}", alpha=0, beta=0.3)
                pop_scatter = pymc.Uniform(f"σ_{var_name}", lower=0.01, upper=0.2)

                true = pymc.Normal(
                    f"{var_name}_true",
                    mu=pop_mean,
                    sigma=pop_scatter,
                    dims="observation",
                )

                pymc.Normal(f"{var_name}", mu=true, sigma=data_err, observed=data)
        else:
            raise RuntimeError(f"Population {type} is not yet implimented")

        return true

    ############
    # Properties
    ############

    @property
    def sntheory(self):
        return self._sntheory

    @sntheory.setter
    def sntheory(self, sntheory):
        self._sntheory = sntheory
        self._update_model()

    @property
    def cosmology(self):
        return self._cosmology

    @cosmology.setter
    def cosmology(self, cosmology):
        self._cosmology = cosmology
        self._update_model()

    ########
    # Sample
    ########

    def sample(
        self,
        sample_kwrds: dict | None = None,
        prior_predit=True,
        posterior_predit=True,
        idata_kwargs: dict | None = None,
        **kwrds,
    ):
        """
        Returns
        -------
        arvis.InferanceData
        """
        if sample_kwrds is None:
            sample_kwrds = {"draws": 50, "tune": 50, "chains": 1}
        if idata_kwargs is None:
            idata_kwargs = {"log_likelihood": True}

        with self.model:
            idata = pymc.sample(
                **sample_kwrds,
                idata_kwargs=idata_kwargs,
                **kwrds,
            )
            if prior_predit:
                idata.extend(pymc.sample_prior_predictive())
            if posterior_predit:
                idata.extend(pymc.sample_posterior_predictive(idata))

        return idata

    # v2
    # def save(self, filename):
    #     pass
    #
    # @class_method
    # def load(cls, filename):
    #     pass
    #
    # - give use access to prior values
