"""Smoke test for an installed sazerac build."""

import numpy as np
import pytensor.tensor as pt

import sazerac
from sazerac.populations import Normal
from sazerac.standardizations import Linear

print(sazerac.__version__)

data = sazerac.SNData.from_table(
    {
        "z": [0.05, 0.1, 0.2, 0.4, 0.8],
        "m_B": [17.4, 19.0, 20.5, 22.2, 24.0],
        "m_B_err": [0.1] * 5,
        "x1": [0.0, 1.0, -0.5, 0.3, -1.2],
        "x1_err": [0.2] * 5,
        "c": [0.01, -0.05, 0.1, 0.0, 0.03],
        "c_err": [0.03] * 5,
    },
    ["m_B", "x1", "c"],
    errors={"m_B": "m_B_err", "x1": "x1_err", "c": "c_err"},
)
assert data.n_sn == 5 and data.covariance.shape == (5, 3, 3)

theory = sazerac.SNTheory(
    distributions={"x1": Normal(), "c": Normal()},
    slopes={"x1": Linear(), "c": Linear()},
)
assert theory.standardized_observables() == ("x1", "c")

mu = sazerac.FlatLambdaCDM().distmod(np.array([0.1]), Om0=pt.constant(0.3)).eval()
assert mu[0] > 0

analysis = sazerac.Sazerac(data, theory, sazerac.FlatLambdaCDM())
print(analysis.summary())
model = analysis.model
assert model.named_vars_to_dims["obs"] == ("sn",)
logp = model.compile_logp()(model.initial_point())
assert np.isfinite(logp), logp
assert "outlier_fraction" in model.named_vars
assert not analysis.replace(outliers=False).theory.outliers

print("smoke test ok")
