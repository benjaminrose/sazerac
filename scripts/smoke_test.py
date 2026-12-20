"""Smoke test for an installed sazerac build."""

import sazerac

print(sazerac.__version__)

data = sazerac.SNData(
    {"z": [0.1, 0.2], "m": [19.0, 20.5], "m_err": [0.1, 0.1], "x1": [0.0, 1.0]}
)
assert len(data.data) == 2

theory = sazerac.SNTheory(["x1"], ["linear"], ["normal"])
assert theory.variables == ["x1"]

cosmo = sazerac.FlatLambdaCDM(H0=70, Om0=0.3)
assert cosmo.distmod(0.1).value > 0

print("smoke test ok")
