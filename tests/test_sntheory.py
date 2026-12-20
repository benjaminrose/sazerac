"""Tests for SNTheory declarations and resolution."""

import pytest

from sazerac import SNPopulation, SNTheory
from sazerac.populations import Normal
from sazerac.priors import HalfCauchy
from sazerac.priors import Normal as NormalPrior
from sazerac.standardizations import Linear


def tripp():
    return SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
    )


def test_standardized_observables_order():
    assert tripp().standardized_observables() == ("x1", "c")


def test_observables_order_theory_then_populations():
    t = SNTheory(
        distributions={"x1": Normal()},
        populations=[
            SNPopulation("a", distributions={"c": Normal(), "x1": Normal()}),
            SNPopulation("b", distributions={"c": Normal(), "x1": Normal()}),
        ],
    )
    assert t.standardized_observables() == ("x1", "c")


def test_defaults():
    t = SNTheory()
    assert t.magnitude == "m_B"
    assert t.absolute_magnitude == NormalPrior(-19.0, 0.5)
    assert t.dispersion == HalfCauchy(0.1)


def test_implicit_single_population_all_shared():
    r = tripp().resolved()
    assert list(r) == ["all"] and all(not own for _, own in r["all"].values())
    assert list(r["all"]) == ["x1", "x1_slope", "c", "c_slope"]


def test_population_override_marked_own():
    t = SNTheory(
        distributions={"x1": Normal()},
        slopes={"x1": Linear()},
        populations=[SNPopulation("a", distributions={"x1": Normal()})],
    )
    assert list(t.resolved()) == ["a"]
    assert t.resolved()["a"]["x1"][1] is True
    assert t.resolved()["a"]["x1_slope"][1] is False


def test_banana_split_pattern_declared_only_in_populations():
    t = SNTheory(
        slopes={"x1": Linear()},
        populations=[
            SNPopulation("fast", distributions={"x1": Normal()}),
            SNPopulation("slow", distributions={"x1": Normal()}),
        ],
    )
    assert all(r["x1"][1] for r in t.resolved().values())


def test_slope_without_distribution_raises():
    with pytest.raises(ValueError, match="c"):
        SNTheory(distributions={"x1": Normal()}, slopes={"c": Linear()})


def test_magnitude_in_distributions_raises():
    with pytest.raises(ValueError, match="m_B"):
        SNTheory(distributions={"m_B": Normal()})
    with pytest.raises(ValueError, match="m_B"):
        SNTheory(slopes={"m_B": Linear()})


def test_duplicate_population_names_raise():
    with pytest.raises(ValueError, match="dup"):
        SNTheory(populations=[SNPopulation("dup"), SNPopulation("dup")])


def test_property_missing_in_a_population_raises():
    with pytest.raises(ValueError, match="x1.*slow"):
        SNTheory(
            populations=[
                SNPopulation("fast", distributions={"x1": Normal()}),
                SNPopulation("slow"),
            ]
        )


def test_wrong_component_types_raise():
    with pytest.raises(TypeError, match="x1"):
        SNTheory(distributions={"x1": Linear()})  # type: ignore[dict-item]
    with pytest.raises(TypeError, match="x1"):
        SNTheory(distributions={"x1": Normal()}, slopes={"x1": Normal()})  # type: ignore[dict-item]


def test_summary_lists_properties():
    s = tripp().summary()
    assert "x1_slope" in s and "shared" in s and "all" in s
    assert "absolute magnitude prior" in s and "dispersion prior" in s


def test_summary_marks_own():
    t = SNTheory(
        distributions={"x1": Normal()},
        populations=[
            SNPopulation("a", distributions={"x1": Normal()}),
            SNPopulation("b"),
        ],
    )
    row = next(line for line in t.summary().splitlines() if line.startswith("x1"))
    assert row.split() == ["x1", "own", "shared"]
