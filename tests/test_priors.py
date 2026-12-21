import json
import math

import pymc as pm
import pytest

from sazerac import priors
from sazerac.priors import (
    HalfCauchy,
    HalfNormal,
    Normal,
    TanAngle,
    Uniform,
    from_spec,
)


def test_normal_creates_named_variable():
    with pm.Model() as m:
        Normal(0.0, 1.0).to_pymc("a")
    assert "a" in m.named_vars


def test_dims_are_applied():
    with pm.Model(coords={"sn": range(3)}) as m:
        HalfNormal(1.0).to_pymc("s", dims="sn")
    assert m.named_vars_to_dims["s"] == ("sn",)


def test_tan_angle_is_deterministic_of_angle():
    with pm.Model() as m:
        TanAngle(-1.4, 1.4).to_pymc("slope")
    assert "slope_angle" in m.named_vars
    assert "slope" in [v.name for v in m.deterministics]


def test_tan_angle_returns_the_deterministic():
    with pm.Model() as m:
        v = TanAngle(-1.4, 1.4).to_pymc("slope")
    assert v is m["slope"]


@pytest.mark.parametrize(
    "make",
    [
        lambda: Uniform(1.0, 0.0),
        lambda: Uniform(1.0, 1.0),
        lambda: HalfNormal(-1.0),
        lambda: HalfNormal(0.0),
        lambda: HalfCauchy(0.0),
        lambda: Normal(0.0, 0.0),
        lambda: Normal(math.nan, 1.0),
        lambda: Normal(0.0, math.inf),
        lambda: Uniform(-math.inf, 1.0),
        lambda: TanAngle(-2.0, 1.0),
        lambda: TanAngle(-1.0, 1.6),
        lambda: TanAngle(-math.pi / 2, 1.0),
        lambda: TanAngle(0.5, 0.1),
    ],
)
def test_invalid_parameters_raise(make):
    with pytest.raises(ValueError):
        make()


@pytest.mark.parametrize(
    "p",
    [
        Normal(0.0, 1.0),
        HalfNormal(2.0),
        HalfCauchy(0.1),
        Uniform(-1.0, 1.0),
        TanAngle(-1.4, 1.4),
    ],
)
def test_prior_spec_roundtrip(p):
    spec = p.to_spec()
    assert spec["dist"] == type(p).__name__
    assert from_spec(json.loads(json.dumps(spec))) == p


def test_integers_become_floats():
    p = Normal(0, 1)
    assert p == Normal(0.0, 1.0)
    assert all(type(v) is float for k, v in p.to_spec().items() if k != "dist")


def test_prior_spec_unknown_dist_raises():
    with pytest.raises(ValueError, match="Gamma"):
        from_spec({"dist": "Gamma", "alpha": 1.0})


def test_prior_spec_missing_dist_raises():
    with pytest.raises(ValueError, match="dist"):
        from_spec({"mu": 0.0})


def test_prior_spec_unknown_field_raises():
    with pytest.raises(ValueError, match="tau"):
        from_spec({"dist": "Normal", "mu": 0.0, "sigma": 1.0, "tau": 2.0})


def test_prior_spec_missing_field_raises():
    with pytest.raises(ValueError, match="sigma"):
        from_spec({"dist": "Normal", "mu": 0.0})


def test_priors_module_is_documented():
    text = open("docs/reference.md").read()
    assert priors.__name__ in text
