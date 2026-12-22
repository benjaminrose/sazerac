"""Draw a model's PyMC graph with its parameters boxed by role."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import graphviz
import pymc as pm
from pymc.model_graph import (
    ModelGraph,
    NodeInfo,
    create_plate_label_with_dim_length,
    update_node_formatters,
)

__all__ = ["graph_layout", "model_graph"]

_DATA_GROUP = "Data and likelihood"


def graph_layout(model: pm.Model, groups: Mapping[str, str]) -> dict[str, list[str]]:
    """Map each group label to its scalar node names, in model order.

    A ``<name>_angle`` node joins the group of ``<name>``; uncovered scalar nodes go to
    ``"Other"``, and array nodes are left to PyMC's plates.
    """
    layout: dict[str, list[str]] = {}
    for name, var in model.named_vars.items():
        if var.ndim:
            continue
        label = groups.get(name)
        if label is None and name.endswith("_angle"):
            label = groups.get(name.removesuffix("_angle"))
        layout.setdefault(label or "Other", []).append(name)
    return layout


def model_graph(
    model: pm.Model,
    groups: Mapping[str, str],
    *,
    var_names: Iterable[str] | None = None,
    graph_attr: Mapping[str, str] | None = None,
) -> graphviz.Digraph:
    """Draw PyMC's nodes, edges and plates, with scalar nodes boxed by group.

    PyMC's dimensioned plates sit together in a "Data and likelihood" box.
    """
    pymc_graph = ModelGraph(model)
    var_names = None if var_names is None else list(var_names)
    plates = pymc_graph.get_plates(var_names=var_names)
    nodes: dict[str, NodeInfo] = {
        str(node.var.name): node for plate in plates for node in plate.variables
    }
    formatters = update_node_formatters({})
    graph = graphviz.Digraph(model.name, graph_attr=graph_attr)

    def add_node(sub: graphviz.Digraph, name: str) -> None:
        node = nodes[name]
        # ":" means a port in DOT, so PyMC replaces it in node names.
        sub.node(name.replace(":", "&"), **formatters[node.node_type](node.var))

    for label, names in graph_layout(model, groups).items():
        shown = [name for name in names if name in nodes]
        if not shown:
            continue
        with graph.subgraph(name=f"cluster_{label}") as box:
            box.attr(label=label)
            for name in shown:
                add_node(box, name)

    dimensioned = [plate for plate in plates if plate.dim_info]
    if dimensioned:
        with graph.subgraph(name=f"cluster_{_DATA_GROUP}") as box:
            box.attr(label=_DATA_GROUP)
            for plate in dimensioned:
                label = create_plate_label_with_dim_length(plate.dim_info)
                with box.subgraph(name=f"cluster{label}") as sub:
                    for name in sorted(str(node.var.name) for node in plate.variables):
                        add_node(sub, name)
                    sub.attr(label=label, labeljust="r", labelloc="b", style="rounded")

    for child, parent in sorted(pymc_graph.edges(var_names=var_names)):
        graph.edge(parent, child)
    return graph
