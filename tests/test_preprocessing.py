"""Generation, temporal-direction and visible-graph checks."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_data import GenerationConfig, generate_citation_data, validate_citation_data
from src.model import rank_visible_graph
from src.preprocessing import selected_neighborhood, year_topic_counts


def test_default_corpus_schema_and_scale(default_run: dict[str, object]) -> None:
    papers = default_run["papers"]
    references = default_run["references"]
    assert papers.shape == (180, 5)
    assert references.shape == (641, 2)
    assert papers["topic"].nunique() == 5
    assert papers["year"].nunique() == 12
    assert papers["year"].min() == 2014
    assert papers["year"].max() == 2025
    assert not papers.isna().any().any()
    assert not references.isna().any().any()


def test_every_citation_goes_strictly_backward(default_run: dict[str, object]) -> None:
    papers = default_run["papers"]
    references = default_run["references"]
    validate_citation_data(papers, references)
    years = papers.set_index("paper_id")["year"]
    source_years = years.loc[references["source_paper_id"]].to_numpy()
    target_years = years.loc[references["target_paper_id"]].to_numpy()
    assert bool((source_years > target_years).all())
    assert not (references["source_paper_id"] == references["target_paper_id"]).any()


def test_generation_reproducibility_and_seed_sensitivity() -> None:
    config = GenerationConfig(n_papers=60, n_years=6, seed=42)
    papers_a, edges_a = generate_citation_data(config)
    papers_b, edges_b = generate_citation_data(config)
    papers_c, _ = generate_citation_data(GenerationConfig(n_papers=60, n_years=6, seed=43))
    pd.testing.assert_frame_equal(papers_a, papers_b)
    pd.testing.assert_frame_equal(edges_a, edges_b)
    assert not papers_a["title"].equals(papers_c["title"])


def test_uncited_isolates_and_bounds(default_run: dict[str, object]) -> None:
    result = default_run["result_b"]
    rankings = result.rankings
    isolated = rankings[rankings["isolated_by_design"]]
    assert len(isolated) == 12
    assert (isolated["citation_count"] == 0).all()
    assert (isolated["outgoing_count"] == 0).all()
    assert (rankings["citation_count"] == 0).sum() == 42
    with pytest.raises(ValueError, match="divisible"):
        generate_citation_data(GenerationConfig(n_papers=61, n_years=6))


def test_visible_nodes_alone_determine_rankings(default_run: dict[str, object]) -> None:
    visible = default_run["visible_a"]
    edges = default_run["edges_a"]
    baseline = rank_visible_graph(visible, edges).rankings
    hidden = default_run["papers"][default_run["papers"]["year"] > 2020].iloc[0]
    augmented = pd.concat(
        [
            default_run["references"],
            pd.DataFrame([{"source_paper_id": hidden["paper_id"], "target_paper_id": "P-003"}]),
        ],
        ignore_index=True,
    )
    changed = rank_visible_graph(visible, augmented).rankings
    pd.testing.assert_frame_equal(baseline, changed)
    node_ids = set(visible["paper_id"])
    assert set(edges["source_paper_id"]) <= node_ids
    assert set(edges["target_paper_id"]) <= node_ids


def test_layout_is_stable_when_visible_graph_changes(default_run: dict[str, object]) -> None:
    layout = default_run["layout"]
    visible = default_run["visible_a"]
    merged = visible[["paper_id"]].merge(layout, on="paper_id")
    original = layout[layout["paper_id"].isin(visible["paper_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(merged, original)
    assert layout["paper_id"].is_unique
    assert len(layout) == 180


def test_year_topic_counts_and_neighborhood(default_run: dict[str, object]) -> None:
    visible = default_run["visible_a"]
    edges = default_run["edges_a"]
    counts = year_topic_counts(visible)
    assert counts["papers"].sum() == len(visible)
    incoming, outgoing = selected_neighborhood(visible, edges, "P-003")
    assert len(incoming) == 13
    assert (incoming["target_paper_id"] == "P-003").all()
    assert (outgoing["source_paper_id"] == "P-003").all()
