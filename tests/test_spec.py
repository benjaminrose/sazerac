"""Tests for the model spec round-trip."""

import json

import pytest

from sazerac import FlatLambdaCDM, SNPopulation, SNTheory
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
        {"name": "a", "distributions": {}, "slopes": {}, "bogus": 1}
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
        ([{"name": 3, "distributions": {}, "slopes": {}}], "name"),
    ],
)
def test_malformed_population_specs_raise(populations, match):
    spec = model_to_spec(tripp(), FlatLambdaCDM())
    spec["theory"]["populations"] = populations
    with pytest.raises(ValueError, match=match):
        model_from_spec(spec)
