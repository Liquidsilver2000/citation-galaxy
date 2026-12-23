# Methodology

## Decision and scope

Citation Galaxy explores how reading priorities change when directed citation-network position is used instead of raw incoming citation counts. All papers, topics, titles and references are fictional and generated locally. Results describe only the current synthetic visible graph; they are not claims about research quality, readers or deployment.

## Generation

The default configuration is seed 42, 180 papers, five balanced topics and 12 publication years (2014–2025), with 15 papers per year. Titles combine fictional method and context phrases with a unique paper identifier. Every regular paper published after the first year cites two to six earlier works. Candidate references are weighted by recency, same-topic preference and lognormal noise, then sampled without replacement. Every edge points from a source paper to a target in a strictly earlier year. Self-citations and duplicate edges are excluded.

The first paper in each year is isolated by design: it has no outgoing references and is excluded from every target set. This guarantees 12 singleton components, uncited papers and exact citation-count ties. Other recent papers may also be uncited. No fields are missing. Publication year is the only date field; no month or day is invented.

## Visible graph and stable layout

A year cutoff retains papers whose year is at most the cutoff. Topic filters further restrict nodes. The visible reference set is the induced subgraph: both source and target must be visible. Hidden nodes cannot contribute citations, outgoing degrees, dangling mass or PageRank scores.

One deterministic component-aware force layout is computed on the full fixed corpus. Each non-singleton component receives a seeded NetworkX spring layout with 180 iterations and scale-adjusted spacing; components are offset horizontally, and singleton papers are placed on a deterministic outer ring so they remain visible without compressing the main component. All cutoffs and selections reuse these coordinates. Layout position is a visualization device, not a ranking feature.

## Citation-count baseline

Incoming citation count is the number of visible references targeting a paper. Outgoing count is the number of visible references sourced by that paper. Both methods use identical nodes and edges. Citation ranks use competition ranking: equal counts share the best occupied rank, and subsequent ranks skip positions. For example, counts 9, 8, 8, 7 produce ranks 1, 2, 2, 4.

## Custom PageRank

`src/model.py` implements unweighted PageRank by power iteration with damping 0.85, L1 tolerance `1e-12` and at most 1,000 iterations. For visible node count `n`, the initial score is `1/n`. At each iteration:

1. A node with outgoing edges distributes its current score equally across those edges.
2. The total score of dangling nodes is redistributed uniformly across all `n` nodes.
3. Teleportation contributes `(1 - damping) / n` to every node.
4. The updated vector is normalized and its L1 change is recorded.

The algorithm returns scores, iteration count, convergence status, full history and dangling-node count. Scores sum to one on every nonempty graph, within floating-point tolerance. An empty graph returns an empty converged result. The test suite compares the implementation with `networkx.pagerank` under the same induced graph and damping.

## Comparison metrics

- **Visible papers:** number of nodes after year/topic filtering.
- **Visible references:** number of internal directed edges.
- **Uncited papers:** visible papers with incoming citation count zero.
- **Disconnected components:** weakly connected components, treating edges as undirected for connectivity.
- **Top-10 overlap:** size of the intersection between the first 10 PageRank-sorted papers and the first 10 citation-sorted papers, with paper ID breaking citation ties.
- **Spearman association:** rank correlation between PageRank scores and incoming citation counts.
- **Papers involved in citation ties:** number of papers whose citation count occurs more than once.
- **PageRank rank gain:** citation rank minus PageRank rank; positive means PageRank assigns the better numerical rank.
- **Cutoff rank shift:** PageRank rank at A minus rank at B for papers visible at both cutoffs; positive means improvement at B. Papers absent at either cutoff have no rank shift.
- **New at cutoff B:** papers visible at B but not A.
- **Publication-age summary:** median year and mean incoming citations for all visible papers and each method's top 20.

## Limitations and edge cases

Citation networks measure recognition within the generated graph, not validity or research quality. PageRank's recursive endorsement assumption can reinforce publication-age bias because older papers have more time to accumulate references. Recent uncited papers are a cold-start case where neither method can recover quality. Disconnected components share one global probability vector; PageRank is not normalized separately per component. Citation ties make top-10 cutoff membership sensitive to deterministic tie-breaking. Topic filtering can remove pathways and substantially change ranks. No external citation database or runtime network data is used.
