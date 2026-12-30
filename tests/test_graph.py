"""Tests for parameter groups and the model graph drawn with role boxes."""

import re
import shutil

import numpy as np
import pymc as pm
import pytest
from astropy.cosmology import FlatLambdaCDM as AstropyFlatLambdaCDM
from synthetic import NO_TYPES, make_single_population, make_two_populations
from test_sazerac import broken_theory, tripp

from sazerac import (
    Fixed,
    FlatLambdaCDM,
    PolynomialContaminants,
    Sazerac,
    SNData,
    SNPopulation,
    SNTheory,
    components,
    priors,
)
from sazerac.builder import parameter_groups
from sazerac.graph import graph_layout, model_graph
from sazerac.populations import GaussianForm, Normal, Population
from sazerac.standardizations import Linear, Quadratic

DATA_BOX = "cluster_Data and likelihood"
# A DOT node name, quoted when it is not a plain identifier.
ID = r'"[^"]*"|[^\s"]+'


def analysis(theory=None, cosmology=None) -> Sazerac:
    return Sazerac(
        make_single_population(20, 1),
        theory or tripp(),
        cosmology or FlatLambdaCDM(),
    )


def node_boxes(source: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return each node statement of DOT source with its enclosing subgraphs."""
    out, stack = [], []
    for line in source.splitlines():
        if opened := re.match(r'\t*subgraph (?:"([^"]*)"|(\S+)) \{$', line):
            stack.append(opened[1] or opened[2])
        elif re.match(r"\t+\}$", line):
            stack.pop()
        elif node := re.match(rf"\t+({ID}) \[label=", line):
            out.append((node[1].strip('"'), tuple(stack)))
    assert out and len(out) == source.count("[label="), "unparsed node statement"
    assert not stack, "unbalanced subgraphs"
    return out


def node_statements(source: str) -> list[tuple[str, str]]:
    """Return each node with all of its attributes (label, shape, style)."""
    found = re.findall(rf"^\t+({ID}) \[(label=.*?)\]$", source, re.M | re.S)
    assert found and len(found) == source.count("[label="), "unparsed node statement"
    return sorted((name.strip('"'), attrs) for name, attrs in found)


def edge_statements(source: str) -> list[tuple[str, str]]:
    found = re.findall(rf"^\t+({ID}) -> ({ID})$", source, re.M)
    assert found and len(found) == source.count(" -> "), "unparsed edge statement"
    return sorted((tail.strip('"'), head.strip('"')) for tail, head in found)


def test_parameter_groups_tripp():
    groups = parameter_groups(tripp(outliers=False), FlatLambdaCDM(), NO_TYPES)
    assert list(groups.items()) == [
        ("M_B", "Intrinsic SN"),
        ("sigma_int", "Intrinsic SN"),
        ("Om0", "Cosmology: FlatLambdaCDM"),
        ("x1_mu", "x1 population: Normal"),
        ("x1_sigma", "x1 population: Normal"),
        ("x1_slope", "x1 standardization: Linear"),
        ("c_mu", "c population: Normal"),
        ("c_sigma", "c population: Normal"),
        ("c_slope", "c standardization: Linear"),
    ]


def test_layout_puts_angles_with_slopes():
    s = analysis(broken_theory(None))
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology, s.data))
    assert layout["x1 standardization: BrokenLinear"] == [
        "x1_slope_low_angle",
        "x1_slope_low",
        "x1_slope_high_angle",
        "x1_slope_high",
        "x1_break_point",
    ]  # order as created in the model
    assert list(layout) == [
        "Intrinsic SN",
        "Cosmology: FlatLambdaCDM",
        "x1 population: Normal",
        "x1 standardization: BrokenLinear",
        "c population: Normal",
        "c standardization: Linear",
    ]


def test_layout_collects_ungrouped_scalars_and_skips_arrays():
    with pm.Model() as model:
        pm.Normal("a")
        pm.Normal("b_angle")
        pm.Normal("v", shape=3)
    assert graph_layout(model, {}) == {"Other": ["a", "b_angle"]}
    assert graph_layout(model, {"b": "B"}) == {"Other": ["a"], "B": ["b_angle"]}


def test_layout_boxes_vectors_that_have_a_group():
    with pm.Model() as model:
        pm.Normal("a")
        pm.Normal("v", shape=3)
        pm.Normal("w", shape=3)
    assert graph_layout(model, {"v": "V"}) == {"Other": ["a"], "V": ["v"]}


def test_graph_boxes_of_two_populations():
    theory = SNTheory(
        distributions={"c": Normal()},
        slopes={"x1": Linear(), "c": Linear()},
        populations=[
            SNPopulation(
                "fast",
                distributions={"x1": Normal()},
                slopes={"x1": Linear()},
                magnitude_offset=priors.Normal(0.0, 0.1),
            ),
            SNPopulation("slow", distributions={"x1": Normal()}),
        ],
        order_by="x1",
        outliers=False,
    )
    s = Sazerac(make_two_populations(20, 1), theory, FlatLambdaCDM())
    populations = ("cluster_Populations", "clusterpopulation (2)")
    fast, slow = ("cluster_Population: fast",), ("cluster_Population: slow",)
    c_slope = ("cluster_c standardization: Linear",)
    x1_slope = ("cluster_x1 standardization: Linear",)
    expected = {
        "M_B": ("cluster_Intrinsic SN",),
        "sigma_int": ("cluster_Intrinsic SN",),
        "Om0": ("cluster_Cosmology: FlatLambdaCDM",),
        "fraction": populations,
        "x1_mu_ordered": populations,
        "M_B_offset_fast": fast,
        "x1_mu_fast": fast,
        "x1_sigma_fast": fast,
        "x1_slope_fast": fast,
        "x1_slope_fast_angle": fast,
        "x1_mu_slow": slow,
        "x1_sigma_slow": slow,
        "x1_slope": x1_slope,
        "x1_slope_angle": x1_slope,
        "c_mu": ("cluster_c population: Normal",),
        "c_sigma": ("cluster_c population: Normal",),
        "c_slope": c_slope,
        "c_slope_angle": c_slope,
        "observations": (DATA_BOX, "clustersn (20) x observable (3)"),
        "obs": (DATA_BOX, "clustersn (20)"),
    }
    assert sorted(node_boxes(s.graph().source)) == sorted(expected.items())
    assert_matches_pymc(s)
    edges = edge_statements(s.graph().source)
    assert ("x1_mu_ordered", "x1_mu_fast") in edges
    assert ("x1_mu_fast", "obs") in edges and ("fraction", "obs") in edges


def test_graph_boxes_the_outliers():
    s = analysis()
    names = [f"outlier_{p}" for p in ("fraction", "sigma", "x1_sigma", "c_sigma")]
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology, s.data))
    assert layout["Outliers"] == names
    source = s.graph().source
    boxes = dict(node_boxes(source))
    assert all(boxes[name] == ("cluster_Outliers",) for name in names)
    assert {(name, "obs") for name in names} <= set(edge_statements(source))


def test_graph_boxes_the_contaminants():
    base = make_single_population(20, 1)
    table = base.table
    table["p_ia"] = np.linspace(0.0, 1.0, 20)
    data = SNData(table, base.observables, base.covariance, type_probability="p_ia")
    theory = tripp(contaminants=PolynomialContaminants(slopes={"x1": Linear()}))
    s = Sazerac(data, theory, FlatLambdaCDM())
    names = ["offset", "sigma", "scale", "x1_mu", "x1_sigma", "c_mu", "c_sigma"]
    names = [f"contaminant_{n}" for n in (*names, "x1_slope_angle", "x1_slope")]
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology, s.data))
    assert layout["Contaminants"] == names
    assert "Other" not in layout
    source = s.graph().source
    box, plate = "cluster_Contaminants", "clustercontaminant_redshift (3)"
    vectors = ("contaminant_offset", "contaminant_sigma")
    boxes = dict(node_boxes(source))
    for name in names:
        assert boxes[name] == ((box, plate) if name in vectors else (box,))
    used = {(n, "obs") for n in names if not n.endswith("_angle")}
    assert used <= set(edge_statements(source))


def test_fixed_break_has_no_break_node():
    s = analysis(broken_theory(0.0))
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology, s.data))
    assert "x1_break_point" not in sum(layout.values(), [])
    assert "Other" not in layout


def test_fixed_cosmology_has_no_cosmology_box():
    s = analysis(cosmology=Fixed(AstropyFlatLambdaCDM(H0=70, Om0=0.3)))
    layout = graph_layout(s.model, parameter_groups(s.theory, s.cosmology, s.data))
    assert not any(k.startswith("Cosmology") for k in layout)
    assert "cluster_Cosmology" not in s.graph().source


def test_user_component_grouped_by_role():
    snapshot = components._snapshot_registry()
    try:

        class GraphCentered(Population):
            params = {"center": priors.Normal(0, 5), "width": priors.HalfNormal(1)}

            def form(self, **params):
                return GaussianForm(params["center"], params["width"])

            def draw(self, rng, size, **params):
                return rng.normal(params["center"], params["width"], size)

        theory = SNTheory(
            distributions={"x1": GraphCentered(), "c": Normal()},
            slopes={"x1": Linear(), "c": Linear()},
        )
        groups = parameter_groups(theory, FlatLambdaCDM(), NO_TYPES)
        assert groups["x1_center"] == "x1 population: GraphCentered"
        assert groups["x1_width"] == "x1 population: GraphCentered"
    finally:
        components._restore_registry(snapshot)


def test_graph_boxes_every_node_once_by_role():
    boxes = node_boxes(analysis().graph().source)
    expected = {
        name: (f"cluster_{label}",)
        for name, label in parameter_groups(tripp(), FlatLambdaCDM(), NO_TYPES).items()
    }
    expected["x1_slope_angle"] = expected["x1_slope"]
    expected["c_slope_angle"] = expected["c_slope"]
    expected["observations"] = (DATA_BOX, "clustersn (20) x observable (3)")
    expected["obs"] = (DATA_BOX, "clustersn (20)")
    assert sorted(boxes) == sorted(expected.items())


def test_graph_box_labels():
    source = analysis().graph().source
    for label in ["Intrinsic SN", "x1 population: Normal", "Data and likelihood"]:
        assert re.search(rf'label="?{label}"?[ \]\n]', source)


def assert_matches_pymc(s: Sazerac) -> None:
    ours, theirs = s.graph().source, pm.model_to_graphviz(s.model).source
    assert node_statements(ours) == node_statements(theirs)
    assert edge_statements(ours) == edge_statements(theirs)
    drawn = sorted(name.replace(":", "&") for name in s.model.named_vars)
    assert [n for n, _ in node_statements(ours)] == drawn
    assert ("observations", "obs") in edge_statements(ours)


def test_graph_matches_pymc_tripp():
    assert_matches_pymc(analysis())


def test_graph_matches_pymc_broken_linear():
    assert_matches_pymc(analysis(broken_theory(None)))


def test_graph_matches_pymc_quadratic():
    theory = SNTheory(
        distributions={"x1": Normal(), "c": Normal()},
        slopes={"x1": Quadratic(), "c": Linear()},
    )
    assert_matches_pymc(analysis(theory))


def test_graph_matches_pymc_user_component_with_colon():
    snapshot = components._snapshot_registry()
    try:

        class ColonNamed(Population):
            params = {"mean:x1": priors.Normal(0, 5), "width": priors.HalfNormal(1)}

            def form(self, **params):
                return GaussianForm(params["mean:x1"], params["width"])

            def draw(self, rng, size, **params):
                return rng.normal(params["mean:x1"], params["width"], size)

        s = analysis(
            SNTheory(
                distributions={"x1": ColonNamed(), "c": Normal()},
                slopes={"x1": Linear(), "c": Linear()},
            )
        )
        assert_matches_pymc(s)
        source = s.graph().source
        box = ("cluster_x1 population: ColonNamed",)
        assert ("x1_mean&x1", box) in node_boxes(source)
        assert ("x1_mean&x1", "obs") in edge_statements(source)
    finally:
        components._restore_registry(snapshot)


def test_var_names_keeps_only_those_nodes_and_boxes():
    s = analysis()
    source = s.graph(var_names=["x1_slope"]).source
    box = ("cluster_x1 standardization: Linear",)
    assert sorted(node_boxes(source)) == [("x1_slope", box), ("x1_slope_angle", box)]
    assert edge_statements(source) == [("x1_slope_angle", "x1_slope")]
    assert source.count("subgraph") == 1


def test_model_graph_passes_graph_attr():
    s = analysis()
    groups = parameter_groups(s.theory, s.cosmology, s.data)
    graph = model_graph(s.model, groups, graph_attr={"rankdir": "LR"})
    assert graph.graph_attr == {"rankdir": "LR"}


def analysis_without_dot(monkeypatch) -> Sazerac:
    """Return an analysis whose graph is already compiled, then empty PATH."""
    s = analysis()
    s.graph()  # PyTensor's C compiler may need PATH (g++ looks up `as` there).
    monkeypatch.setenv("PATH", "")
    return s


@pytest.mark.parametrize("extension", [".dot", ".gv"])
def test_save_source_without_dot_program(tmp_path, monkeypatch, extension):
    s = analysis_without_dot(monkeypatch)
    path = tmp_path / f"model{extension}"
    assert s.save_graph(str(path)) == path
    assert path.read_text() == s.graph().source
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(shutil.which("dot") is None, reason="needs Graphviz dot")
@pytest.mark.parametrize(
    ("name", "magic"),
    [("model.SVG", b"<?xml"), ("model.pdf", b"%PDF"), ("model.png", b"\x89PNG")],
)
def test_save_rendered(tmp_path, name, magic):
    out = analysis().save_graph(tmp_path / name)
    assert out == tmp_path / name
    assert out.read_bytes().startswith(magic)
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_save_graph_passes_graph_options(tmp_path):
    out = analysis().save_graph(tmp_path / "model.dot", var_names=["x1_slope"])
    assert "x1_slope" in out.read_text()
    assert "obs" not in out.read_text()


def test_missing_dot_message(tmp_path, monkeypatch):
    s = analysis_without_dot(monkeypatch)
    with pytest.raises(RuntimeError) as error:
        s.save_graph(tmp_path / "model.svg")
    for text in [
        "brew install graphviz",
        "conda install -c conda-forge graphviz",
        "apt install graphviz",
        ".dot",
    ]:
        assert text in str(error.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("path_variable", ["", None])
def test_unsupported_extension(tmp_path, monkeypatch, path_variable):
    s = analysis() if path_variable is None else analysis_without_dot(monkeypatch)
    with pytest.raises(ValueError, match=r"\.dot.*\.png"):
        s.save_graph(tmp_path / "model.jpg")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["model.dot", "model.svg"])
def test_missing_directory(tmp_path, monkeypatch, name):
    s = analysis_without_dot(monkeypatch)
    with pytest.raises(FileNotFoundError, match="nope"):
        s.save_graph(tmp_path / "nope" / name)
    assert list(tmp_path.iterdir()) == []
