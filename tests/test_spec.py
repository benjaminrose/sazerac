"""Tests for the model spec round-trip."""

import json

import pytest

from sazerac import FlatLambdaCDM, SNPopulation, SNTheory, priors
from sazerac.populations import Normal
from sazerac.spec import SPEC_VERSION, model_from_spec, model_to_spec
from sazerac.standardizations import BrokenLinear, Linear, Quadratic


def tripp():
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
    )


def test_model_spec_roundtrip():
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": BrokenLinear(break_point=0.0), "c": Quadratic()},
    )
    spec = model_to_spec(theory, FlatLambdaCDM())
    t2, c2 = model_from_spec(spec)
    assert model_to_spec(t2, c2) == spec


def test_populations_roundtrip():
    theory = SNTheory(
        distributions={"x1": Normal()},
        slopes={"x1": Linear()},
        populations=[
            SNPopulation("fast", distributions={"x1": Normal()}),
            SNPopulation("slow"),
        ],
    )
    spec = model_to_spec(theory, FlatLambdaCDM())
    t2, c2 = model_from_spec(spec)
    assert model_to_spec(t2, c2) == spec
    assert list(t2.resolved()) == ["fast", "slow"]


def test_mixture_options_roundtrip():
    theory = SNTheory(
        populations=[
            SNPopulation(
                "fast",
                distributions={"x1": Normal()},
                magnitude_offset=priors.Normal(0.0, 0.1),
            ),
            SNPopulation("slow", distributions={"x1": Normal()}),
        ],
        fractions=priors.Dirichlet(2.0),
        order_by="x1",
    )
    spec = json.loads(json.dumps(model_to_spec(theory, FlatLambdaCDM())))
    rebuilt, _ = model_from_spec(spec)
    assert rebuilt.to_spec() == theory.to_spec() == spec["theory"]
    assert rebuilt.populations[0].magnitude_offset == priors.Normal(0.0, 0.1)
    assert rebuilt.populations[1].magnitude_offset is None
    assert rebuilt.fractions == priors.Dirichlet(2.0)
    assert (rebuilt.order_by, rebuilt.identified_by_priors) == ("x1", False)


@pytest.mark.parametrize(
    "key", ["fractions", "order_by", "identified_by_priors", "outliers", "contaminants"]
)
def test_missing_mixture_key_raises(key):
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    del spec["theory"][key]
    with pytest.raises(ValueError, match=key):
        model_from_spec(spec)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("fractions", priors.Normal(0.0, 1.0).to_spec()),
        ("order_by", 3),
        ("identified_by_priors", "yes"),
    ],
)
def test_malformed_mixture_options_raise(key, value):
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    spec["theory"][key] = value
    with pytest.raises((TypeError, ValueError), match=key):
        model_from_spec(spec)


def test_spec_is_json_safe():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    assert json.loads(json.dumps(spec)) == spec
    assert spec["spec_version"] == SPEC_VERSION


def test_wrong_spec_version_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM()) | {"spec_version": 99}
    with pytest.raises(ValueError, match="99"):
        model_from_spec(spec)


def test_missing_spec_version_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    del spec["spec_version"]
    with pytest.raises(ValueError, match="spec_version"):
        model_from_spec(spec)


def test_unknown_nested_key_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    spec["theory"]["colour"] = {}
    with pytest.raises(ValueError, match="colour"):
        model_from_spec(spec)


def test_unknown_top_level_and_population_keys_raise():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    with pytest.raises(ValueError, match="extra"):
        model_from_spec(spec | {"extra": 1})
    spec["theory"]["populations"] = [
        {
            "name": "a",
            "distributions": {},
            "slopes": {},
            "magnitude_offset": None,
            "bogus": 1,
        }
    ]
    with pytest.raises(ValueError, match="bogus"):
        model_from_spec(spec)


def test_missing_theory_key_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    del spec["theory"]["dispersion"]
    with pytest.raises(ValueError, match="dispersion"):
        model_from_spec(spec)


def test_non_cosmology_component_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    spec["cosmology"] = {"type": "Normal"}
    with pytest.raises(ValueError):
        model_from_spec(spec)


def test_bool_spec_version_raises():
    spec = model_to_spec(tripp(), FlatLambdaCDM()) | {"spec_version": True}
    with pytest.raises(ValueError, match="spec_version"):
        model_from_spec(spec)


@pytest.mark.parametrize(
    ("populations", "match"),
    [
        ("nope", "populations"),
        (["nope"], "population spec 0"),
        ([{"name": "a", "distributions": {}, "slopes": {}}], "magnitude_offset"),
        (
            [
                {
                    "name": 3,
                    "distributions": {},
                    "slopes": {},
                    "magnitude_offset": None,
                }
            ],
            "'name'",
        ),
    ],
)
def test_malformed_population_specs_raise(populations, match):
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    spec["theory"]["populations"] = populations
    with pytest.raises(ValueError, match=match):
        model_from_spec(spec)
