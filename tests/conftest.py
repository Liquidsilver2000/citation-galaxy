"""Shared deterministic citation fixtures."""

from __future__ import annotations

import pytest

from data.generate_data import generate_citation_data
from src.model import rank_visible_graph
from src.preprocessing import stable_layout, visible_graph


@pytest.fixture(scope="session")
def default_run() -> dict[str, object]:
    papers, references = generate_citation_data()
    visible_a, edges_a = visible_graph(papers, references, year_cutoff=2020)
    visible_b, edges_b = visible_graph(papers, references, year_cutoff=2025)
    return {
        "papers": papers,
        "references": references,
        "visible_a": visible_a,
        "edges_a": edges_a,
        "visible_b": visible_b,
        "edges_b": edges_b,
        "result_a": rank_visible_graph(visible_a, edges_a),
        "result_b": rank_visible_graph(visible_b, edges_b),
        "layout": stable_layout(papers, references, seed=42),
    }
