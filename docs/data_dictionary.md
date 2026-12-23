# Data dictionary

## Paper records: `data/generate_data.py`

One row is one fictional paper.

| Field | Type | Units / values | Description |
|---|---|---|---|
| `paper_id` | string | `P-001` … | Unique stable paper identifier used in selections and exports. |
| `title` | string | generated title | Unique fictional title with method, context and identifier suffix. |
| `topic` | string | one of five topics | Balanced synthetic research topic. |
| `year` | integer | publication year | Strict temporal ordering field; no month or day is generated. |
| `isolated_by_design` | boolean | true/false | True for one paper per year with no incoming or outgoing references. |

## Reference edges

One row is one directed citation from a later source paper to an earlier target paper.

| Field | Type | Description |
|---|---|---|
| `source_paper_id` | string | Citing paper; must be a known visible or hidden paper ID. |
| `target_paper_id` | string | Cited paper; publication year must be strictly earlier than source. |

## Prepared graph fields

| Field | Units / values | Description |
|---|---|---|
| `x`, `y` | layout coordinates | Stable full-corpus spring-layout position; not a model feature. |
| `citation_count` | incoming references | Count of visible edges targeting the paper. |
| `outgoing_count` | outgoing references | Count of visible edges sourced by the paper; zero identifies a dangling node. |
| `citation_rank` | competition rank | Rank by descending citation count; ties share a rank and later ranks skip. |
| `pagerank` | probability | Custom power-iteration score; sums to one across visible nodes. |
| `pagerank_rank` | competition rank | Rank by descending PageRank score. |
| `pagerank_rank_gain` | rank positions | Citation rank minus PageRank rank; positive favors PageRank position. |
| `iteration` | iteration number | One custom PageRank power iteration. |
| `l1_delta` | probability mass | Sum of absolute score changes from the previous iteration. |
| `probability_sum` | probability | Sum after the iteration; one within floating-point tolerance. |

## Cutoff comparison fields

Columns ending `_a` and `_b` contain citation count/rank and PageRank score/rank at the corresponding cutoff. `pagerank_rank_shift = pagerank_rank_a - pagerank_rank_b`; positive means improvement at B. `incoming_citation_change = citation_count_b - citation_count_a`. `new_at_cutoff_b` is true when the paper is absent at A and visible at B. Comparisons for papers missing at either cutoff have null rank shifts.

## Filtered CSV export

The CSV includes `paper_id`, `title`, `topic`, `year`, `citation_count`, `outgoing_count`, `citation_rank`, `pagerank` rounded to 12 decimals, `pagerank_rank`, and `pagerank_rank_gain`. It contains all visible cutoff-A rows matching the optional paper filter, not merely the 100-row screen preview.

## Settings JSON export

The JSON records seed, paper/year scale, visible topics, both cutoffs, damping, tolerance, cutoff-A iterations, stable-layout description and citation direction. It contains no credentials or personal paths.
