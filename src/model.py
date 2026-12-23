"""Custom PageRank and citation-count ranking on the visible graph."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.preprocessing import citation_counts


@dataclass
class PageRankResult:
    scores: pd.DataFrame
    iterations: int
    converged: bool
    history: pd.DataFrame
    dangling_nodes: int


@dataclass
class RankingResult:
    rankings: pd.DataFrame
    pagerank: PageRankResult


def pagerank(
    nodes: list[str],
    edges: pd.DataFrame,
    *,
    damping: float = 0.85,
    tolerance: float = 1e-12,
    max_iterations: int = 1000,
) -> PageRankResult:
    """Compute unweighted PageRank by power iteration with dangling redistribution.

    The implementation uses only the supplied node list and edges. Every dangling
    node's probability mass is redistributed uniformly at each iteration.
    """

    if not 0.0 < damping < 1.0:
        raise ValueError("damping must be strictly between zero and one")
    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("tolerance must be positive and max_iterations at least one")
    count = len(nodes)
    history_columns = ["iteration", "l1_delta", "probability_sum"]
    if count == 0:
        return PageRankResult(
            scores=pd.DataFrame(columns=["paper_id", "pagerank"]),
            iterations=0,
            converged=True,
            history=pd.DataFrame(columns=history_columns),
            dangling_nodes=0,
        )

    index = {paper_id: i for i, paper_id in enumerate(nodes)}
    valid_edges = edges[edges["source_paper_id"].isin(index) & edges["target_paper_id"].isin(index)]
    source = valid_edges["source_paper_id"].map(index).to_numpy(dtype=int)
    target = valid_edges["target_paper_id"].map(index).to_numpy(dtype=int)
    out_degree = np.bincount(source, minlength=count).astype(float)
    dangling = out_degree == 0
    scores = np.full(count, 1.0 / count, dtype=float)
    history: list[dict[str, float | int]] = []
    converged = False

    for iteration in range(1, max_iterations + 1):
        incoming = np.zeros(count, dtype=float)
        nonzero = out_degree[source] > 0
        np.add.at(incoming, target[nonzero], scores[source[nonzero]] / out_degree[source[nonzero]])
        dangling_mass = float(scores[dangling].sum())
        updated = (1.0 - damping) / count + damping * (incoming + dangling_mass / count)
        updated /= updated.sum()
        delta = float(np.abs(updated - scores).sum())
        scores = updated
        history.append(
            {"iteration": iteration, "l1_delta": delta, "probability_sum": float(scores.sum())}
        )
        if delta < tolerance:
            converged = True
            break

    return PageRankResult(
        scores=pd.DataFrame({"paper_id": nodes, "pagerank": scores}),
        iterations=len(history),
        converged=converged,
        history=pd.DataFrame(history, columns=history_columns),
        dangling_nodes=int(dangling.sum()),
    )


def rank_visible_graph(
    visible_papers: pd.DataFrame,
    visible_references: pd.DataFrame,
    *,
    damping: float = 0.85,
) -> RankingResult:
    """Rank PageRank and incoming-citation baseline under identical conditions."""

    nodes = visible_papers["paper_id"].tolist()
    node_set = set(nodes)
    internal_edges = visible_references[
        visible_references["source_paper_id"].isin(node_set)
        & visible_references["target_paper_id"].isin(node_set)
    ].copy()
    result = pagerank(nodes, internal_edges, damping=damping)
    rankings = visible_papers.merge(
        citation_counts(visible_papers, internal_edges), on="paper_id"
    ).merge(result.scores, on="paper_id", validate="one_to_one")
    rankings["citation_rank"] = (
        rankings["citation_count"].rank(method="min", ascending=False).astype(int)
    )
    rankings["pagerank_rank"] = rankings["pagerank"].rank(method="min", ascending=False).astype(int)
    rankings["pagerank_rank_gain"] = rankings["citation_rank"] - rankings["pagerank_rank"]
    rankings = rankings.sort_values(
        ["pagerank", "citation_count", "paper_id"], ascending=[False, False, True]
    ).reset_index(drop=True)
    return RankingResult(rankings=rankings, pagerank=result)
