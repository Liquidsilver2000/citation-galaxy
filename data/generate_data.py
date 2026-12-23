"""Deterministic generation of fictional papers and backward citations."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

TOPICS = [
    "Machine Learning",
    "Climate Informatics",
    "Computational Biology",
    "Digital Humanities",
    "Quantum Computing",
]
PAPER_COLUMNS = ["paper_id", "title", "topic", "year", "isolated_by_design"]
REFERENCE_COLUMNS = ["source_paper_id", "target_paper_id"]


@dataclass(frozen=True)
class GenerationConfig:
    n_papers: int = 180
    n_years: int = 12
    seed: int = 42
    final_year: int = 2025

    def validate(self) -> None:
        if not 60 <= self.n_papers <= 600:
            raise ValueError("n_papers must be between 60 and 600")
        if not 4 <= self.n_years <= 20:
            raise ValueError("n_years must be between 4 and 20")
        if self.n_papers % self.n_years:
            raise ValueError("n_papers must be divisible by n_years")
        if self.n_papers // self.n_years < 5:
            raise ValueError("Each year needs at least five papers")
        if not 0 <= self.seed <= 9999:
            raise ValueError("seed must be between 0 and 9999")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def generate_citation_data(
    config: GenerationConfig = GenerationConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a balanced topic/year corpus with recency- and topic-biased citations.

    The first paper in each year is isolated by design: it has no outgoing
    references and is excluded from all citation targets. This guarantees
    uncited papers, singleton components and exact rank ties. No values are missing.
    """

    config.validate()
    rng = np.random.default_rng(config.seed)
    start_year = config.final_year - config.n_years + 1
    per_year = config.n_papers // config.n_years
    adjectives = [
        "Adaptive",
        "Distributed",
        "Probabilistic",
        "Interpretable",
        "Robust",
        "Multiscale",
    ]
    methods = [
        "Graph Models",
        "Neural Sampling",
        "Bayesian Inference",
        "Tensor Methods",
        "Causal Mapping",
        "Kernel Learning",
    ]
    contexts = [
        "Open Archives",
        "Complex Systems",
        "Scientific Discovery",
        "Networked Evidence",
        "Uncertain Environments",
        "Research Communities",
    ]
    records: list[dict[str, object]] = []
    paper_number = 0

    for year_offset in range(config.n_years):
        year = start_year + year_offset
        for slot in range(per_year):
            paper_number += 1
            paper_id = f"P-{paper_number:03d}"
            isolated = slot == 0
            topic = TOPICS[(slot + year_offset * 2) % len(TOPICS)]
            title = (
                f"{adjectives[int(rng.integers(len(adjectives)))]} "
                f"{methods[int(rng.integers(len(methods)))]} for "
                f"{contexts[int(rng.integers(len(contexts)))]} · {paper_id}"
            )
            records.append(
                {
                    "paper_id": paper_id,
                    "title": title,
                    "topic": topic,
                    "year": year,
                    "isolated_by_design": isolated,
                }
            )

    papers = pd.DataFrame.from_records(records)
    edges: list[tuple[str, str]] = []
    for source in papers.itertuples(index=False):
        if source.isolated_by_design or source.year == start_year:
            continue
        candidates = papers[(papers["year"] < source.year) & ~papers["isolated_by_design"]].copy()
        if candidates.empty:
            continue
        ages = source.year - candidates["year"].to_numpy()
        same_topic = (candidates["topic"] == source.topic).to_numpy(dtype=float)
        weights = np.exp(-ages / 7.0) * (0.8 + 3.2 * same_topic)
        weights *= rng.lognormal(mean=0.0, sigma=0.35, size=len(candidates))
        probabilities = weights / weights.sum()
        count = min(int(rng.integers(2, 7)), len(candidates))
        target_indexes = rng.choice(len(candidates), size=count, replace=False, p=probabilities)
        for target_index in target_indexes:
            edges.append((source.paper_id, candidates.iloc[int(target_index)]["paper_id"]))

    references = pd.DataFrame(edges, columns=REFERENCE_COLUMNS)
    references = references.drop_duplicates().sort_values(REFERENCE_COLUMNS).reset_index(drop=True)
    papers["year"] = papers["year"].astype(int)
    papers["isolated_by_design"] = papers["isolated_by_design"].astype(bool)
    validate_citation_data(papers, references)
    return papers, references


def validate_citation_data(papers: pd.DataFrame, references: pd.DataFrame) -> None:
    """Validate identifiers, uniqueness and strict backward-time citation direction."""

    if set(papers.columns) != set(PAPER_COLUMNS):
        raise ValueError(f"Paper columns must be {PAPER_COLUMNS}")
    if list(references.columns) != REFERENCE_COLUMNS:
        raise ValueError(f"Reference columns must be {REFERENCE_COLUMNS}")
    if papers["paper_id"].duplicated().any() or papers["title"].duplicated().any():
        raise ValueError("Paper identifiers and titles must be unique")
    if papers[PAPER_COLUMNS].isna().any().any() or references.isna().any().any():
        raise ValueError("This synthetic generator intentionally has no missing values")
    if references.duplicated(REFERENCE_COLUMNS).any():
        raise ValueError("Duplicate citation edges are not allowed")
    known = set(papers["paper_id"])
    if not set(references["source_paper_id"]).issubset(known) or not set(
        references["target_paper_id"]
    ).issubset(known):
        raise ValueError("Every citation endpoint must be a known paper")
    if (references["source_paper_id"] == references["target_paper_id"]).any():
        raise ValueError("Self-citations are not allowed in this demonstration")
    years = papers.set_index("paper_id")["year"]
    backward = (
        years.loc[references["source_paper_id"]].to_numpy()
        > years.loc[references["target_paper_id"]].to_numpy()
    )
    if not bool(np.all(backward)):
        raise ValueError("Every citation must point to a strictly earlier publication year")
