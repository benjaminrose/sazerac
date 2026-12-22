"""Tests for SNTheory declarations and resolution."""

import pytest

from sazerac import SNPopulation, SNTheory, populations, priors
from sazerac.populations import Normal
from sazerac.priors import HalfCauchy
from sazerac.priors import Normal as NormalPrior
from sazerac.standardizations import BrokenLinear, Linear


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


def component_rows(theory: SNTheory) -> list[str]:
    lines = theory.summary().splitlines()
    start = lines.index("components:") + 1
    return [" ".join(line.split()) for line in lines[start:]]


def test_summary_lists_components_with_fixed_settings():
    t = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": BrokenLinear(break_point=0.0), "c": BrokenLinear()},
    )
    assert component_rows(t) == [
        "x1 population Normal",
        "x1 standardization BrokenLinear break_point=0.0 (fixed)",
        "c population Normal",
        "c standardization BrokenLinear",
    ]


def test_summary_names_the_population_of_own_components():
    t = SNTheory(
        distributions={"x1": Normal()},
        slopes={"x1": Linear()},
        populations=[
            SNPopulation("a", slopes={"x1": BrokenLinear(break_point=0.5)}),
            SNPopulation("b"),
        ],
    )
    assert component_rows(t) == [
        "x1 population Normal",
        "x1 standardization [a] BrokenLinear break_point=0.5 (fixed)",
        "x1 standardization Linear",
    ]


def test_caller_mutation_has_no_effect():
    d = {"x1": Normal()}
    s = {"x1": Linear()}
    pd = {"x1": Normal()}
    pop = SNPopulation("a", distributions=pd)
    t = SNTheory(distributions=d, slopes=s, populations=[pop])
    before = t.to_spec()
    d["c"] = Normal()
    s["c"] = Linear()
    pd["c"] = Normal()
    assert t.to_spec() == before
    assert list(pop.distributions) == ["x1"]


def test_read_only_attributes():
    t = tripp()
    for attr in (
        "magnitude",
        "distributions",
        "slopes",
        "absolute_magnitude",
        "dispersion",
        "populations",
    ):
        with pytest.raises(AttributeError):
            setattr(t, attr, None)
    with pytest.raises(TypeError):
        t.distributions["z"] = Normal()  # type: ignore[index]
    with pytest.raises(TypeError):
        SNPopulation("a").slopes["x"] = Linear()  # type: ignore[index]


def test_prior_type_checked():
    with pytest.raises(TypeError, match="dispersion"):
        SNTheory(dispersion=0.1)  # type: ignore[arg-type]


def test_replace_merges_by_observable_and_keeps_the_rest():
    theory = SNTheory(
        distributions={"x1": populations.Normal(), "c": populations.Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        dispersion=priors.HalfNormal(0.2),
    )
    before = theory.to_spec()
    new = theory.replace(slopes={"x1": BrokenLinear(break_point=0.0)})
    expected = theory.to_spec()
    expected["slopes"]["x1"] = BrokenLinear(break_point=0.0).to_spec()
    assert new.to_spec() == expected
    assert theory.to_spec() == before


def test_replace_magnitude_distributions_and_global_priors():
    theory = SNTheory(
        distributions={
            "x1": populations.Normal(),
            "c": populations.Normal(priors={"mu": priors.Normal(0.0, 0.1)}),
        },
    )
    x1 = populations.Normal(priors={"mu": priors.Normal(0.0, 2.0)})
    new = theory.replace(
        magnitude="mag",
        distributions={"x1": x1},
        absolute_magnitude=priors.Normal(-19.3, 0.1),
        dispersion=priors.HalfNormal(0.2),
    )
    assert new.magnitude == "mag"
    assert new.distributions["x1"] is x1
    assert new.distributions["c"] is theory.distributions["c"]
    assert new.absolute_magnitude == priors.Normal(-19.3, 0.1)
    assert new.dispersion == priors.HalfNormal(0.2)


def test_replace_populations_as_a_whole():
    theory = SNTheory(
        distributions={"x1": populations.Normal()},
        slopes={"x1": Linear()},
        populations=[SNPopulation("a"), SNPopulation("b")],
    )
    replaced = theory.replace(populations=[SNPopulation("d")])
    assert [p.name for p in replaced.populations] == ["d"]
    assert theory.replace(populations=()).populations == ()
    assert [p.name for p in theory.replace(magnitude="mag").populations] == ["a", "b"]


def test_replace_rejects_unknown_argument():
    with pytest.raises(TypeError, match="slope"):
        SNTheory(distributions={}, slopes={}).replace(slope={})
