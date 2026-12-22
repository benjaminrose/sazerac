"""Draw a model's PyMC graph with its parameters boxed by role."""

from __future__ import annotations

import os
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import graphviz
import pymc as pm
from pymc.model_graph import (
    ModelGraph,
    NodeInfo,
    create_plate_label_with_dim_length,
    update_node_formatters,
)

__all__ = ["GRAPH_FORMATS", "graph_layout", "model_graph", "save_graph"]

GRAPH_FORMATS: tuple[str, ...] = (".dot", ".gv", ".svg", ".pdf", ".png")
_DATA_GROUP = "Data and likelihood"


def graph_layout(model: pm.Model, groups: Mapping[str, str]) -> dict[str, list[str]]:
    """Map each group label to its node names, in model order.

    A ``<name>_angle`` node joins the group of ``<name>``; scalar nodes without a group
    go to ``"Other"``, and array nodes without one are left to PyMC's plates.
    """
    layout: dict[str, list[str]] = {}
    for name, var in model.named_vars.items():
        label = groups.get(name)
        if label is None and name.endswith("_angle"):
            label = groups.get(name.removesuffix("_angle"))
        if label is None and var.ndim:
            continue
        layout.setdefault(label or "Other", []).append(name)
    return layout


def model_graph(
    model: pm.Model,
    groups: Mapping[str, str],
    *,
    var_names: Iterable[str] | None = None,
    graph_attr: Mapping[str, str] | None = None,
) -> graphviz.Digraph:
    """Draw PyMC's nodes, edges and plates, with nodes boxed by group.

    An array node keeps its plate inside its group's box; the plates of array nodes
    without a group sit together in a "Data and likelihood" box.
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

    def add_box(label: str, names: Collection[str]) -> None:
        """Draw a labeled box with the given nodes, array nodes inside plates."""
        if not names:
            return
        with graph.subgraph(name=f"cluster_{label}") as box:
            box.attr(label=label)
            for plate in plates:
                members = {str(node.var.name) for node in plate.variables}
                inside = [name for name in names if name in members]
                if not inside:
                    continue
                if not plate.dim_info:
                    for name in inside:
                        add_node(box, name)
                    continue
                plate_label = create_plate_label_with_dim_length(plate.dim_info)
                with box.subgraph(name=f"cluster{plate_label}") as sub:
                    for name in sorted(inside):
                        add_node(sub, name)
                    sub.attr(
                        label=plate_label, labeljust="r", labelloc="b", style="rounded"
                    )

    remaining = dict.fromkeys(nodes)
    for label, names in graph_layout(model, groups).items():
        shown = [name for name in names if name in nodes]
        add_box(label, shown)
        for name in shown:
            del remaining[name]
    add_box(_DATA_GROUP, remaining)

    for child, parent in sorted(pymc_graph.edges(var_names=var_names)):
        graph.edge(parent, child)
    return graph


def save_graph(graph: graphviz.Digraph, path: str | os.PathLike[str]) -> Path:
    """Write ``graph`` to ``path`` in the format of its extension and return the path.

    ``.dot`` and ``.gv`` write the DOT source; other formats need the ``dot`` program.
    """
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in GRAPH_FORMATS:
        raise ValueError(
            f"unsupported graph extension {path.suffix!r}; "
            f"use one of {', '.join(GRAPH_FORMATS)}"
        )
    if not path.parent.is_dir():
        raise FileNotFoundError(f"directory {str(path.parent)!r} does not exist")
    if extension in (".dot", ".gv"):
        path.write_text(graph.source, encoding="utf-8")
        return path
    try:
        # pipe, not render: it writes no intermediate source file.
        rendered = graph.pipe(format=extension[1:])
    except graphviz.ExecutableNotFound as error:
        raise RuntimeError(
            f"writing {extension} needs the Graphviz 'dot' program; install it with "
            "'brew install graphviz', 'conda install -c conda-forge graphviz' or "
            "'apt install graphviz' (a .dot file can be written without it)"
        ) from error
    path.write_bytes(rendered)
    return path
