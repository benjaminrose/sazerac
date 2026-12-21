"""Smoke test for an installed sazerac build."""

import numpy as np
import pytensor.tensor as pt

import sazerac
from sazerac.populations import Normal
from sazerac.standardizations import Linear

print(sazerac.__version__)

data = sazerac.SNData.from_table(
    {
        "z": [0.1, 0.2],
        "m_B": [19.0, 20.5],
        "m_B_err": [0.1, 0.1],
        "x1": [0.0, 1.0],
        "x1_err": [0.2, 0.2],
    },
    ["m_B", "x1"],
    errors={"m_B": "m_B_err", "x1": "x1_err"},
)
assert data.n_sn == 2 and data.covariance.shape == (2, 2, 2)

theory = sazerac.SNTheory(distributions={"x1": Normal()}, slopes={"x1": Linear()})
assert theory.standardized_observables() == ("x1",)
print(theory.summary())

mu = sazerac.FlatLambdaCDM().distmod(np.array([0.1]), Om0=pt.constant(0.3)).eval()
assert mu[0] > 0

print("smoke test ok")
