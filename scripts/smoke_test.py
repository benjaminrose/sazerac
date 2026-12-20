"""Smoke test for an installed sazerac build."""

import numpy as np
import pytensor.tensor as pt

import sazerac

print(sazerac.__version__)

data = sazerac.SNData(
    {"z": [0.1, 0.2], "m": [19.0, 20.5], "m_err": [0.1, 0.1], "x1": [0.0, 1.0]}
)
assert len(data.data) == 2

theory = sazerac.SNTheory(["x1"], ["linear"], ["normal"])
assert theory.variables == ["x1"]

mu = sazerac.FlatLambdaCDM().distmod(np.array([0.1]), Om0=pt.constant(0.3)).eval()
assert mu[0] > 0

print("smoke test ok")
