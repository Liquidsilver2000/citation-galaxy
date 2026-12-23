"""Custom PageRank, baseline, evaluation and export checks."""

from __future__ import annotations

import io
import json

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    compare_cutoffs,
    evaluate_rankings,
    filter_rankings,
    publication_age_summary,
    rankings_to_csv,
    settings_to_json,
)
from src.model import pagerank, rank_visible_graph


def test_pagerank_sums_to_one_on_nonempty_graph(default_run: dict[str, object]) -> None:
    result = default_run["result_a"]
    assert result.pagerank.converged
    assert result.pagerank.scores["pagerank"].sum() == pytest.approx(1.0, abs=1e-12)
    assert result.pagerank.iterations == 32
    assert (result.pagerank.history["probability_sum"] - 1.0).abs().max() < 1e-12


def test_pagerank_empty_graph_is_a_helpful_empty_result() -> None:
    result = pagerank([], pd.DataFrame(columns=["source_paper_id", "target_paper_id"]))
    assert result.scores.empty
    assert result.iterations == 0
    assert result.converged


def test_custom_pagerank_matches_networkx_reference(default_run: dict[str, object]) -> None:
    visible = default_run["visible_a"]
    edges = default_run["edges_a"]
    graph = nx.DiGraph()
    graph.add_nodes_from(visible["paper_id"])
    graph.add_edges_from(edges.itertuples(index=False, name=None))
    reference = nx.pagerank(graph, alpha=0.85, tol=1e-12, max_iter=1000)
    custom = default_run["result_a"].pagerank.scores.set_index("paper_id")["pagerank"]
    for paper_id, score in reference.items():
        assert custom.loc[paper_id] == pytest.approx(score, abs=1e-10)


def test_dangling_nodes_redistribute_probability() -> None:
    edges = pd.DataFrame([{"source_paper_id": "A", "target_paper_id": "B"}])
    result = pagerank(["A", "B", "C"], edges)
    assert result.dangling_nodes == 2
    assert result.scores["pagerank"].sum() == pytest.approx(1.0)
    assert (result.scores["pagerank"] > 0).all()


def test_citation_baseline_uses_competition_ties() -> None:
    papers = pd.DataFrame(
        {
            "paper_id": ["A", "B", "C"],
            "title": ["A", "B", "C"],
            "topic": ["T"] * 3,
            "year": [2020] * 3,
            "isolated_by_design": [False] * 3,
        }
    )
    edges = pd.DataFrame(
        [
            {"source_paper_id": "A", "target_paper_id": "C"},
            {"source_paper_id": "B", "target_paper_id": "C"},
        ]
    )
    rankings = rank_visible_graph(papers, edges).rankings.set_index("paper_id")
    assert rankings.loc["C", "citation_count"] == 2
    assert rankings.loc["C", "citation_rank"] == 1
    assert rankings.loc["A", "citation_rank"] == 2
    assert rankings.loc["B", "citation_rank"] == 2


def test_metrics_ties_components_and_reference_arithmetic(default_run: dict[str, object]) -> None:
    metrics = evaluate_rankings(default_run["result_a"], default_run["edges_a"])
    assert metrics.visible_papers == 105
    assert metrics.visible_references == 342
    assert metrics.disconnected_components == 8
    assert metrics.largest_component_papers == 98
    assert metrics.top_10_overlap == 7
    assert metrics.pagerank_sum == pytest.approx(1.0)
    assert metrics.uncited_papers == 31


def test_cutoff_comparison_and_new_papers(default_run: dict[str, object]) -> None:
    compared = compare_cutoffs(default_run["result_a"], default_run["result_b"])
    common = compared.dropna(subset=["pagerank_rank_shift"])
    assert len(compared) == 180
    assert len(common) == 105
    assert compared["new_at_cutoff_b"].sum() == 75
    first = compared.iloc[0]
    assert first["paper_id"] == "P-105"
    assert first["pagerank_rank_shift"] == 28


def test_publication_age_bias_is_measured(default_run: dict[str, object]) -> None:
    summary = publication_age_summary(default_run["result_b"].rankings)
    assert summary.iloc[0]["Median publication year"] == 2019.5
    assert summary.iloc[1]["Median publication year"] == 2014.0
    assert summary.iloc[1]["Mean incoming citations"] > 0


def test_filter_csv_and_json_exports(default_run: dict[str, object]) -> None:
    rankings = default_run["result_a"].rankings
    filtered = filter_rankings(rankings, paper_ids=["P-003", "P-006"])
    restored = pd.read_csv(io.StringIO(rankings_to_csv(filtered)))
    assert len(restored) == 2
    assert set(restored["paper_id"]) == {"P-003", "P-006"}
    assert np.isclose(restored["pagerank"].sum(), filtered["pagerank"].sum(), atol=1e-11)
    settings = json.loads(settings_to_json({"seed": 42, "cutoff_a": 2020}))
    assert settings == {"seed": 42, "cutoff_a": 2020}
