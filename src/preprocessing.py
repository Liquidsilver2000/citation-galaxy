"""Visible-graph preparation, stable layout and selected neighborhoods."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from data.generate_data import validate_citation_data


def visible_graph(
    papers: pd.DataFrame,
    references: pd.DataFrame,
    *,
    year_cutoff: int,
    topics: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the induced graph containing only visible nodes and internal edges."""

    visible = papers[papers["year"] <= int(year_cutoff)]
    if topics is not None:
        visible = visible[visible["topic"].isin(topics)]
    visible = visible.copy().reset_index(drop=True)
    node_ids = set(visible["paper_id"])
    edges = (
        references[
            references["source_paper_id"].isin(node_ids)
            & references["target_paper_id"].isin(node_ids)
        ]
        .copy()
        .reset_index(drop=True)
    )
    return visible, edges


def citation_counts(papers: pd.DataFrame, references: pd.DataFrame) -> pd.DataFrame:
    """Count incoming and outgoing references inside the supplied visible graph."""

    output = papers[["paper_id"]].copy()
    incoming = references.groupby("target_paper_id").size()
    outgoing = references.groupby("source_paper_id").size()
    output["citation_count"] = output["paper_id"].map(incoming).fillna(0).astype(int)
    output["outgoing_count"] = output["paper_id"].map(outgoing).fillna(0).astype(int)
    return output


def stable_layout(
    papers: pd.DataFrame,
    references: pd.DataFrame,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute one deterministic full-corpus layout reused by every filter."""

    graph = nx.Graph()
    graph.add_nodes_from(papers["paper_id"])
    graph.add_edges_from(
        references[["source_paper_id", "target_paper_id"]].itertuples(index=False, name=None)
    )
    components = sorted(
        nx.connected_components(graph),
        key=lambda component: (-len(component), min(component)),
    )
    connected = [component for component in components if len(component) > 1]
    singletons = sorted(component.pop() for component in components if len(component) == 1)
    positions: dict[str, np.ndarray] = {}
    for component_number, component in enumerate(connected):
        subgraph = graph.subgraph(component)
        component_positions = nx.spring_layout(
            subgraph,
            seed=seed + component_number,
            k=2.2 / np.sqrt(len(component)),
            iterations=180,
            scale=0.82,
        )
        x_offset = (component_number - (len(connected) - 1) / 2) * 1.9
        for paper_id, position in component_positions.items():
            positions[paper_id] = position + np.array([x_offset, 0.0])

    # A deterministic outer ring keeps uncited singleton components visible
    # without allowing them to compress the main component into a small core.
    ring_radius = max(1.15, 0.95 * len(connected))
    for index, paper_id in enumerate(singletons):
        angle = 2 * np.pi * index / max(len(singletons), 1)
        positions[paper_id] = np.array([ring_radius * np.cos(angle), ring_radius * np.sin(angle)])

    layout = pd.DataFrame(
        {
            "paper_id": list(papers["paper_id"]),
            "x": [float(positions[paper_id][0]) for paper_id in papers["paper_id"]],
            "y": [float(positions[paper_id][1]) for paper_id in papers["paper_id"]],
        }
    )
    return layout


def year_topic_counts(papers: pd.DataFrame) -> pd.DataFrame:
    """Aggregate visible paper counts with explicit year and topic units."""

    if papers.empty:
        return pd.DataFrame(columns=["year", "topic", "papers"])
    return papers.groupby(["year", "topic"], sort=True).size().rename("papers").reset_index()


def selected_neighborhood(
    papers: pd.DataFrame,
    references: pd.DataFrame,
    selected_paper: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return visible incoming and outgoing references with paper metadata."""

    metadata = papers[["paper_id", "title", "topic", "year"]]
    incoming_edges = references[references["target_paper_id"] == selected_paper]
    outgoing_edges = references[references["source_paper_id"] == selected_paper]
    incoming = incoming_edges.merge(
        metadata,
        left_on="source_paper_id",
        right_on="paper_id",
        how="left",
    ).drop(columns="paper_id")
    outgoing = outgoing_edges.merge(
        metadata,
        left_on="target_paper_id",
        right_on="paper_id",
        how="left",
    ).drop(columns="paper_id")
    return incoming.reset_index(drop=True), outgoing.reset_index(drop=True)


def quality_report(papers: pd.DataFrame, references: pd.DataFrame) -> pd.DataFrame:
    """Calculate reproducible corpus quality and graph edge-case checks."""

    validate_citation_data(papers, references)
    counts = citation_counts(papers, references)
    graph = nx.Graph()
    graph.add_nodes_from(papers["paper_id"])
    graph.add_edges_from(references.itertuples(index=False, name=None))
    rows = [
        ("Papers", len(papers)),
        ("Reference edges", len(references)),
        ("Publication years", papers["year"].nunique()),
        ("Topics", papers["topic"].nunique()),
        ("Missing paper fields", int(papers.isna().sum().sum())),
        ("Missing reference fields", int(references.isna().sum().sum())),
        ("Duplicate citation edges", int(references.duplicated().sum())),
        ("Uncited papers", int((counts["citation_count"] == 0).sum())),
        (
            "Isolated papers",
            int((counts[["citation_count", "outgoing_count"]].sum(axis=1) == 0).sum()),
        ),
        ("Weakly connected components", nx.number_connected_components(graph)),
    ]
    return pd.DataFrame(rows, columns=["Check", "Value"])
