"""Graph evaluation, cutoff comparison and export helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import networkx as nx
import pandas as pd

from src.model import RankingResult


@dataclass(frozen=True)
class RankingMetrics:
    visible_papers: int
    visible_references: int
    uncited_papers: int
    disconnected_components: int
    largest_component_papers: int
    tied_citation_papers: int
    spearman_pagerank_vs_citations: float
    top_10_overlap: int
    pagerank_iterations: int
    pagerank_sum: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_rankings(
    result: RankingResult,
    visible_references: pd.DataFrame,
) -> RankingMetrics:
    """Measure baseline agreement, ties, components and probability feasibility."""

    rankings = result.rankings
    if rankings.empty:
        return RankingMetrics(
            visible_papers=0,
            visible_references=0,
            uncited_papers=0,
            disconnected_components=0,
            largest_component_papers=0,
            tied_citation_papers=0,
            spearman_pagerank_vs_citations=0.0,
            top_10_overlap=0,
            pagerank_iterations=0,
            pagerank_sum=0.0,
        )
    graph = nx.Graph()
    graph.add_nodes_from(rankings["paper_id"])
    graph.add_edges_from(visible_references.itertuples(index=False, name=None))
    components = list(nx.connected_components(graph)) if len(graph) else []
    citation_counts = rankings["citation_count"].value_counts()
    tied_papers = int(citation_counts[citation_counts > 1].sum())
    top_page = set(rankings.nlargest(min(10, len(rankings)), "pagerank")["paper_id"])
    top_citation = set(
        rankings.sort_values(["citation_count", "paper_id"], ascending=[False, True]).head(
            min(10, len(rankings))
        )["paper_id"]
    )
    spearman = (
        float(rankings["pagerank"].corr(rankings["citation_count"], method="spearman"))
        if len(rankings) > 1
        and rankings["pagerank"].nunique() > 1
        and rankings["citation_count"].nunique() > 1
        else 0.0
    )
    return RankingMetrics(
        visible_papers=len(rankings),
        visible_references=len(visible_references),
        uncited_papers=int((rankings["citation_count"] == 0).sum()),
        disconnected_components=len(components),
        largest_component_papers=max((len(component) for component in components), default=0),
        tied_citation_papers=tied_papers,
        spearman_pagerank_vs_citations=spearman,
        top_10_overlap=len(top_page & top_citation),
        pagerank_iterations=result.pagerank.iterations,
        pagerank_sum=float(rankings["pagerank"].sum()),
    )


def compare_cutoffs(
    result_a: RankingResult,
    result_b: RankingResult,
) -> pd.DataFrame:
    """Compare common papers and identify papers newly visible at cutoff B."""

    columns = [
        "paper_id",
        "title",
        "topic",
        "year",
        "citation_count",
        "citation_rank",
        "pagerank",
        "pagerank_rank",
    ]
    a = result_a.rankings[columns].rename(columns={name: f"{name}_a" for name in columns[4:]})
    b = result_b.rankings[columns].rename(columns={name: f"{name}_b" for name in columns[4:]})
    compared = a.merge(b, on=["paper_id", "title", "topic", "year"], how="outer")
    compared["new_at_cutoff_b"] = compared["pagerank_rank_a"].isna()
    compared["pagerank_rank_shift"] = compared["pagerank_rank_a"] - compared["pagerank_rank_b"]
    compared["incoming_citation_change"] = (
        compared["citation_count_b"] - compared["citation_count_a"]
    )
    return compared.sort_values(
        ["pagerank_rank_shift", "paper_id"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


def publication_age_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    """Quantify publication-age bias among the visible top-20 rankings."""

    if rankings.empty:
        return pd.DataFrame(columns=["Group", "Median publication year", "Mean incoming citations"])
    top_page = rankings.nsmallest(min(20, len(rankings)), "pagerank_rank")
    top_citations = rankings.nsmallest(min(20, len(rankings)), "citation_rank")
    rows = [
        ("All visible papers", rankings["year"].median(), rankings["citation_count"].mean()),
        ("Top 20 PageRank", top_page["year"].median(), top_page["citation_count"].mean()),
        (
            "Top 20 citation count",
            top_citations["year"].median(),
            top_citations["citation_count"].mean(),
        ),
    ]
    return pd.DataFrame(
        rows, columns=["Group", "Median publication year", "Mean incoming citations"]
    )


def filter_rankings(
    rankings: pd.DataFrame,
    *,
    paper_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Filter the visible ranking table for display and matching CSV export."""

    output = rankings
    if paper_ids:
        output = output[output["paper_id"].isin(paper_ids)]
    return output.sort_values(["pagerank_rank", "citation_rank", "paper_id"]).reset_index(drop=True)


def rankings_to_csv(rankings: pd.DataFrame) -> str:
    """Serialize stable ranking fields without local paths or implementation objects."""

    columns = [
        "paper_id",
        "title",
        "topic",
        "year",
        "citation_count",
        "outgoing_count",
        "citation_rank",
        "pagerank",
        "pagerank_rank",
        "pagerank_rank_gain",
    ]
    output = rankings[columns].copy()
    output["pagerank"] = output["pagerank"].round(12)
    return output.to_csv(index=False)


def settings_to_json(settings: dict[str, Any]) -> str:
    return json.dumps(settings, indent=2, sort_keys=True) + "\n"
