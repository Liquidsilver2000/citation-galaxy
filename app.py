"""Citation Galaxy — standalone Streamlit application."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from data.generate_data import TOPICS, GenerationConfig, generate_citation_data
from src.evaluation import (
    compare_cutoffs,
    evaluate_rankings,
    filter_rankings,
    publication_age_summary,
    rankings_to_csv,
    settings_to_json,
)
from src.model import RankingResult, rank_visible_graph
from src.preprocessing import (
    quality_report,
    selected_neighborhood,
    stable_layout,
    visible_graph,
    year_topic_counts,
)
from src.visualization import (
    convergence_figure,
    network_figure,
    rank_shift_figure,
    year_topic_figure,
)

DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "dataset_scale": "Default · 180 papers × 12 years",
    "cutoff_a": 2020,
    "cutoff_b": 2025,
    "topics": TOPICS,
    "selected_paper": "P-002",
}
SCALES = {
    "Small · 60 papers × 6 years": (60, 6),
    "Default · 180 papers × 12 years": (180, 12),
    "Large · 360 papers × 15 years": (360, 15),
}
DAMPING = 0.85


@st.cache_data(show_spinner=False)
def cached_generation(seed: int, n_papers: int, n_years: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_citation_data(GenerationConfig(n_papers=n_papers, n_years=n_years, seed=seed))


@st.cache_data(show_spinner=False)
def cached_layout(papers: pd.DataFrame, references: pd.DataFrame, seed: int) -> pd.DataFrame:
    return stable_layout(papers, references, seed=seed)


@st.cache_data(show_spinner=False)
def cached_ranking(
    papers: pd.DataFrame,
    references: pd.DataFrame,
    cutoff: int,
    topics: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, RankingResult]:
    visible_papers, visible_references = visible_graph(
        papers, references, year_cutoff=cutoff, topics=list(topics)
    )
    result = rank_visible_graph(visible_papers, visible_references, damping=DAMPING)
    return visible_papers, visible_references, result


def reset_defaults() -> None:
    st.session_state.clear()
    st.session_state.update(DEFAULTS)


def ensure_state() -> None:
    for key, value in DEFAULTS.items():
        st.session_state.setdefault(key, value)


def settings_payload(
    seed: int,
    scale: str,
    cutoff_a: int,
    cutoff_b: int,
    topics: list[str],
    result_a: RankingResult,
) -> dict[str, Any]:
    n_papers, n_years = SCALES[scale]
    return {
        "project": "Citation Galaxy",
        "synthetic_demonstration": True,
        "seed": seed,
        "n_papers": n_papers,
        "n_years": n_years,
        "topics": topics,
        "year_cutoff_a": cutoff_a,
        "year_cutoff_b": cutoff_b,
        "damping": DAMPING,
        "pagerank_tolerance": 1e-12,
        "pagerank_iterations_a": result_a.pagerank.iterations,
        "layout": "Component-aware seeded spring layout with singleton ring; fixed full-corpus coordinates reused across filters",
        "citation_direction": "source paper to strictly earlier target paper",
    }


def _network_selected_paper() -> str | None:
    event = st.session_state.get("citation_network")
    if not isinstance(event, dict):
        return None
    for point in event.get("selection", {}).get("points", []):
        customdata = point.get("customdata")
        if isinstance(customdata, (list, tuple)) and customdata:
            return str(customdata[0])
    return None


def _scenario_changes(
    seed: int, scale: str, cutoff_a: int, cutoff_b: int, topics: list[str]
) -> pd.DataFrame:
    rows = [
        ("Seed", DEFAULTS["seed"], seed),
        ("Dataset scale", DEFAULTS["dataset_scale"], scale),
        ("Year cutoff A", DEFAULTS["cutoff_a"], cutoff_a),
        ("Year cutoff B", DEFAULTS["cutoff_b"], cutoff_b),
        ("Topics", ", ".join(DEFAULTS["topics"]), ", ".join(topics)),
    ]
    return pd.DataFrame(
        [
            {
                "Setting": name,
                "Default": str(default),
                "Current": str(current),
                "Changed": default != current,
            }
            for name, default, current in rows
        ]
    )


def _selected_row(result: RankingResult, paper_id: str) -> pd.Series | None:
    selected = result.rankings[result.rankings["paper_id"] == paper_id]
    return None if selected.empty else selected.iloc[0]


@st.dialog("Project case study", width="large")
def show_case_study(context: dict[str, Any]) -> None:
    metrics_a = context["metrics_a"]
    metrics_b = context["metrics_b"]
    age = context["age"]
    poor = context["poor"]
    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown(
        f"""
### Executive summary
Citation Galaxy asks how a research team's reading priorities change when influence is measured
by PageRank rather than incoming citation counts. At cutoff **{context["cutoff_a"]}**, the visible
graph contains **{metrics_a.visible_papers} papers** and **{metrics_a.visible_references} references**.
PageRank and citation counts share **{metrics_a.top_10_overlap} of their top 10** papers.

### Problem
Citation counts are simple and transparent, but they treat every incoming reference alike.
PageRank gives more weight to references from influential papers and redistributes mass from
nodes without outgoing references. The viewer must decide whether that extra network structure
changes which papers deserve attention, and at what cost in age bias and interpretability.

### Data
The fixed fictional corpus has **{context["n_papers"]} papers**, five topics and
**{context["n_years"]} publication years**, generated with seed **{context["seed"]}**. Every edge
points from a paper to a strictly earlier work. One paper per year is isolated by design, creating
uncited papers, disconnected components and exact ties. No fields are missing.

### Method
The year and topic controls create an induced visible graph. Only visible nodes and their internal
edges determine citation counts and PageRank. Custom power iteration uses damping **0.85**, uniform
dangling-mass redistribution and an L1 convergence tolerance of **1e-12**. PageRank probability
sums to **{metrics_a.pagerank_sum:.12f}** at cutoff A. The force-directed layout is computed once
on the full corpus and reused so filtering does not move nodes.

### Measured results
Cutoff A converged in **{metrics_a.pagerank_iterations} iterations** and has
**{metrics_a.disconnected_components} weakly connected components**. Cutoff B has
**{metrics_b.visible_papers} papers**, **{metrics_b.visible_references} references** and
**{metrics_b.top_10_overlap} top-10 overlaps**. The Spearman association between PageRank and
citation count at cutoff A is **{metrics_a.spearman_pagerank_vs_citations:.3f}**.

### Limitations
The generator controls citation behavior, so these rankings are not evidence about real research
quality. PageRank measures directed network position, not validity or social impact. Citation ties
use competition ranking: equal values share a rank and subsequent ranks skip positions. Disconnected
components share the same global probability mass. At cutoff A, the top-20 PageRank median year is
**{age.iloc[1]["Median publication year"]:.1f}**, compared with **{age.iloc[0]["Median publication year"]:.1f}** for all visible papers.

### Guided experiment
Compare two year cutoffs in **Scenario comparison**. Positive rank shift means a paper's PageRank
rank improves at cutoff B; newly visible papers have no cutoff-A rank. One measured poor case is
**{poor["paper_id"]} ({int(poor["year"])})**, an uncited recent paper whose network ranking cannot
recover quality from absent citations. Return to the default scenario with one click; changing only
cutoffs reuses the fixed sample and stable layout.
"""
    )
    if st.button("Close case study", key="close_case_study"):
        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Citation Galaxy",
        page_icon="✦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_state()
    st.markdown(
        """
<style>
:root { --navy:#080C16; --panel:#101827; --cyan:#42DCE8; --muted:#AAB8CA; --white:#F2F6FA; --line:#1E3B47; }
html, body, [class*="css"] { font-family:"Segoe UI", Arial, sans-serif; }
.stApp { background:var(--navy); color:var(--white); }
.stAppViewContainer { background:radial-gradient(circle at 82% 0%, #0D1B27 0%, #080C16 34%); }
.block-container { max-width:1560px; padding:2rem 2.2rem 4rem; }
h1,h2,h3 { color:var(--white); letter-spacing:-.025em; }
h1 { font-size:clamp(2.1rem,4vw,4rem); line-height:1.05; margin-bottom:1rem; }
h2 { font-size:1.55rem; margin-top:1.1rem; } h3 { font-size:1.08rem; }
p,li,label,.stMarkdown { font-size:16px; line-height:1.62; }
.stMarkdown p { color:#C5D0DE; }
[data-testid="stSidebar"] { background:rgba(12,20,32,.97); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding:1.5rem 1.2rem; }
[data-testid="stMetric"] { background:rgba(16,24,39,.82); border:1px solid var(--line); padding:18px; }
[data-testid="stMetricLabel"] { color:var(--muted); font-family:Consolas,monospace; text-transform:uppercase; letter-spacing:.06em; }
[data-testid="stMetricValue"],[data-testid="stMetricDelta"] { font-family:Consolas,monospace; }
[data-testid="stMetricValue"] { color:var(--white); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button { min-height:48px; color:var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color:var(--cyan); border-bottom:2px solid var(--cyan); }
button,[role="button"],input,select { transition:border-color .16s ease,background-color .16s ease; }
button:focus-visible,[role="button"]:focus-visible,input:focus-visible,select:focus-visible,a:focus-visible { outline:3px solid var(--cyan)!important; outline-offset:3px; }
.stButton button,.stDownloadButton button { min-height:44px; border:1px solid #2D6670; background:#122532; color:var(--white); }
.stButton button:hover,.stDownloadButton button:hover { border-color:var(--cyan); background:#17333E; }
.stButton button[kind="primary"] { background:var(--cyan); color:#071117; font-weight:700; }
.eyebrow { font-family:Consolas,monospace; font-size:.78rem; letter-spacing:.15em; color:var(--cyan); text-transform:uppercase; }
.synthetic { display:inline-block; border:1px solid #2D6670; background:#10242D; padding:5px 10px; color:#8EE7ED; font-family:Consolas,monospace; font-size:.78rem; }
.first-action { max-width:72ch; font-size:1.05rem; color:#C5D0DE; border-left:2px solid var(--cyan); padding-left:16px; }
.section-note { color:var(--muted); max-width:75ch; }
.small-mono { font-family:Consolas,monospace; color:var(--muted); font-size:.82rem; }
[data-testid="stDataFrame"] { border:1px solid var(--line); }
[data-testid="stDialog"] [role="dialog"] { max-height:86vh; overflow-y:auto; background:#101827; }
hr { border-color:var(--line); }
@media (max-width:700px) { .block-container { padding:1.2rem 1rem 3rem; } h1 { font-size:2.2rem; } [data-testid="stMetric"] { padding:14px; } }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto!important; transition:none!important; animation:none!important; } }
</style>
""",
        unsafe_allow_html=True,
    )

    selected_from_network = _network_selected_paper()
    if selected_from_network:
        st.session_state["selected_paper"] = selected_from_network

    with st.sidebar:
        st.markdown('<div class="eyebrow">Experiment controls</div>', unsafe_allow_html=True)
        st.markdown("### Fixed corpus. Visible rankings.")
        st.caption(
            "Seed or scale changes regenerate papers. Cutoff and topic changes reuse the fixed corpus and layout, then rank only the induced visible graph."
        )
        st.number_input("Random seed", min_value=0, max_value=9999, step=1, key="seed")
        st.selectbox("Dataset scale", options=list(SCALES), key="dataset_scale")
        st.multiselect("Visible topics", TOPICS, key="topics")
        st.button("Reset to default scenario", on_click=reset_defaults, use_container_width=True)
        st.markdown("---")
        st.markdown("**Ranking definitions**")
        st.caption(
            "Citation rank uses incoming references in the visible graph. PageRank uses damping 0.85 and uniform dangling redistribution. Ties share competition ranks. Positive rank shift at B means an improved numerical rank."
        )

    seed = int(st.session_state["seed"])
    scale = str(st.session_state["dataset_scale"])
    n_papers, n_years = SCALES[scale]
    topics = list(st.session_state["topics"])

    with st.spinner("Preparing the fixed citation corpus…"):
        papers, references = cached_generation(seed, n_papers, n_years)
        layout = cached_layout(papers, references, seed)

    first_year = int(papers["year"].min())
    final_year = int(papers["year"].max())
    with st.sidebar:
        st.slider("Year cutoff A", first_year, final_year, key="cutoff_a")
        st.slider("Year cutoff B", first_year, final_year, key="cutoff_b")
    cutoff_a = int(st.session_state["cutoff_a"])
    cutoff_b = int(st.session_state["cutoff_b"])
    topic_key = tuple(sorted(topics))
    visible_a, edges_a, result_a = cached_ranking(papers, references, cutoff_a, topic_key)
    visible_b, edges_b, result_b = cached_ranking(papers, references, cutoff_b, topic_key)
    metrics_a = evaluate_rankings(result_a, edges_a)
    metrics_b = evaluate_rankings(result_b, edges_b)
    age_summary = publication_age_summary(result_a.rankings)
    comparison = compare_cutoffs(result_a, result_b)

    settings = settings_payload(seed, scale, cutoff_a, cutoff_b, topics, result_a)
    with st.sidebar:
        st.download_button(
            "Download reproducible settings · JSON",
            data=settings_to_json(settings),
            file_name="citation_galaxy_settings.json",
            mime="application/json",
            use_container_width=True,
        )

    st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.75rem!important}
.simulation-label{display:inline-flex;align-items:center;width:fit-content;max-width:100%;color:#42DCE8;background:rgba(66,220,232,.08);border:1px solid rgba(66,220,232,.35);border-radius:999px;padding:7px 16px;font-size:11px;line-height:1.4;font-weight:700;letter-spacing:1.25px;text-transform:uppercase;white-space:normal;overflow-wrap:anywhere;margin:0 0 20px}
h1{color:#F8FAFC!important;font-size:clamp(24px,4vw,44px)!important;font-weight:800!important;line-height:1.18!important;margin:0 0 8px!important}
</style>""",unsafe_allow_html=True)
    st.markdown('<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>', unsafe_allow_html=True)
    st.title("Citation Galaxy")
    st.markdown(
        """
**Decision to explore:** which papers rise when references from influential works count
for more than raw citation totals? Start with the two year cutoffs, then select a paper
to trace its incoming and outgoing references through the stable constellation.
"""
    )
    st.markdown(
        '<p class="first-action">First action: compare cutoff A with cutoff B, then use the paper selector or box-select network nodes to inspect one paper and its rank shifts.</p>',
        unsafe_allow_html=True,
    )

    if result_a.rankings.empty:
        st.warning(
            "No papers are visible. Add at least one topic in the sidebar to compute rankings."
        )
        st.dataframe(quality_report(papers, references), hide_index=True, use_container_width=True)
        return

    poor_candidates = result_a.rankings[result_a.rankings["citation_count"] == 0].sort_values(
        ["year", "paper_id"], ascending=[False, True]
    )
    poor = poor_candidates.iloc[0]
    if st.button("View Case Study", type="primary"):
        show_case_study(
            {
                "metrics_a": metrics_a,
                "metrics_b": metrics_b,
                "age": age_summary,
                "poor": poor,
                "cutoff_a": cutoff_a,
                "n_papers": n_papers,
                "n_years": n_years,
                "seed": seed,
            }
        )

    paper_options = result_a.rankings["paper_id"].tolist()
    if st.session_state["selected_paper"] not in paper_options:
        preferred = DEFAULTS["selected_paper"]
        st.session_state["selected_paper"] = (
            preferred if preferred in paper_options else paper_options[0]
        )
    selected_paper = str(st.session_state["selected_paper"])
    selected_a = _selected_row(result_a, selected_paper)
    selected_b = _selected_row(result_b, selected_paper)
    if selected_a is None:
        st.session_state["selected_paper"] = paper_options[0]
        st.rerun()
    selected_b_rank = int(selected_b["pagerank_rank"]) if selected_b is not None else None
    selected_b_citations = int(selected_b["citation_count"]) if selected_b is not None else None

    st.markdown("### Visible-graph decision summary")
    st.caption(
        f"Fixed sample: {n_papers} papers · seed {seed} · cutoff A {cutoff_a}, cutoff B {cutoff_b} · selected {selected_paper} · deltas are B minus A"
    )
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Visible papers",
        f"{metrics_a.visible_papers} papers",
        f"{metrics_b.visible_papers - metrics_a.visible_papers:+d}",
    )
    kpi2.metric(
        "Visible references",
        f"{metrics_a.visible_references} edges",
        f"{metrics_b.visible_references - metrics_a.visible_references:+d}",
    )
    kpi3.metric(
        "Selected PageRank rank",
        f"#{int(selected_a['pagerank_rank'])}",
        f"{selected_b_rank - int(selected_a['pagerank_rank']):+d}"
        if selected_b_rank is not None
        else "Not visible at B",
        delta_color="inverse",
    )
    kpi4.metric(
        "Selected incoming citations",
        f"{int(selected_a['citation_count'])} citations",
        f"{selected_b_citations - int(selected_a['citation_count']):+d}"
        if selected_b_citations is not None
        else None,
    )

    st.markdown("## Stable constellation → selected evidence")
    st.markdown(
        '<p class="section-note">Node positions are fixed for the full corpus. Topic color and marker shape are redundant; labels identify the top 10, selected paper and its incoming/outgoing neighbors. Amber marks incoming references, cyan outgoing references.</p>',
        unsafe_allow_html=True,
    )
    network_column, detail_column = st.columns([1.65, 1], gap="large")
    with network_column:
        st.plotly_chart(
            network_figure(result_a.rankings, edges_a, layout, selected_paper),
            use_container_width=True,
            key="citation_network",
            on_select="rerun",
            selection_mode=["box", "lasso"],
            config={"displaylogo": False, "displayModeBar": True},
        )
        st.caption(
            "Interaction: drag a box or lasso around nodes to select a paper. The selector at right is the keyboard equivalent. Node size encodes PageRank; positions do not change when filters change."
        )
        with st.expander("Network ranking · table alternative"):
            st.dataframe(
                result_a.rankings[
                    [
                        "paper_id",
                        "title",
                        "topic",
                        "year",
                        "citation_count",
                        "citation_rank",
                        "pagerank",
                        "pagerank_rank",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={"pagerank": st.column_config.NumberColumn(format="%.8f")},
            )
    with detail_column:
        st.selectbox("Selected paper", options=paper_options, key="selected_paper")
        selected_paper = str(st.session_state["selected_paper"])
        selected_a = _selected_row(result_a, selected_paper)
        selected_b = _selected_row(result_b, selected_paper)
        st.markdown(f"### {selected_paper} · {selected_a['title'].split(' · ')[0]}")
        st.markdown(
            f"**{selected_a['topic']}** · **{int(selected_a['year'])}**  \n"
            f"PageRank rank A: **#{int(selected_a['pagerank_rank'])}** · score **{selected_a['pagerank']:.8f}**  \n"
            f"Citation rank A: **#{int(selected_a['citation_rank'])}** · **{int(selected_a['citation_count'])} incoming**  \n"
            f"Outgoing references: **{int(selected_a['outgoing_count'])}**"
        )
        if selected_b is not None:
            st.markdown(
                f"At cutoff B ({cutoff_b}): PageRank **#{int(selected_b['pagerank_rank'])}**, "
                f"citation **#{int(selected_b['citation_rank'])}**, "
                f"**{int(selected_b['citation_count'])} incoming**."
            )
        else:
            st.info(f"{selected_paper} is not visible at cutoff B ({cutoff_b}).")
        incoming, outgoing = selected_neighborhood(visible_a, edges_a, selected_paper)
        with st.expander(f"Incoming references · {len(incoming)}", expanded=True):
            if incoming.empty:
                st.info(
                    "No incoming references in the visible graph. This is an uncited-paper edge case, not missing data."
                )
            else:
                st.dataframe(
                    incoming[["source_paper_id", "title", "year"]],
                    hide_index=True,
                    use_container_width=True,
                )
        with st.expander(f"Outgoing references · {len(outgoing)}"):
            if outgoing.empty:
                st.info(
                    "No outgoing references. PageRank redistributes this dangling node's mass uniformly."
                )
            else:
                st.dataframe(
                    outgoing[["target_paper_id", "title", "year"]],
                    hide_index=True,
                    use_container_width=True,
                )

    st.markdown("### Publication year × topic")
    st.plotly_chart(
        year_topic_figure(visible_a, selected_paper),
        use_container_width=True,
        config={"displaylogo": False, "displayModeBar": True},
    )
    with st.expander("Year-by-topic counts · table alternative"):
        st.dataframe(year_topic_counts(visible_a), use_container_width=True, hide_index=True)

    st.markdown("## Clickable analysis workflow")
    tabs = st.tabs(
        [
            "1 · Inputs",
            "2 · Preparation",
            "3 · Analysis",
            "4 · Evaluation",
            "5 · Scenario comparison",
        ]
    )

    with tabs[0]:
        st.markdown("### Inputs · inspect fictional papers and references")
        st.markdown(
            "Each year has a balanced five-topic cycle. Regular papers cite two to six earlier works with recency and same-topic bias plus lognormal weight noise. The first paper each year is isolated by design. No values are missing, and every citation points to a strictly earlier year."
        )
        input_left, input_right = st.columns(2)
        input_left.markdown("**Paper records**")
        input_left.dataframe(papers.head(14), use_container_width=True, hide_index=True)
        input_right.markdown("**Paper-to-reference edges**")
        input_right.dataframe(references.head(14), use_container_width=True, hide_index=True)
        st.dataframe(quality_report(papers, references), use_container_width=True, hide_index=True)

    with tabs[1]:
        st.markdown("### Preparation · induced visible graph and stable coordinates")
        st.markdown(
            "Filtering first selects visible paper nodes, then retains only references whose two endpoints are visible. Hidden papers cannot contribute citations or PageRank mass. The component-aware full-corpus layout is computed once with the selected seed; non-singleton components use spring force layouts and singleton papers occupy an outer ring. Cutoff changes reveal subsets without moving nodes."
        )
        preparation = pd.DataFrame(
            {
                "Record": [
                    "Cutoff A visible papers",
                    "Cutoff A internal edges",
                    "Cutoff B visible papers",
                    "Cutoff B internal edges",
                    "Layout rows",
                    "Layout x range",
                    "Layout y range",
                ],
                "Value": [
                    f"{len(visible_a):,}",
                    f"{len(edges_a):,}",
                    f"{len(visible_b):,}",
                    f"{len(edges_b):,}",
                    f"{len(layout):,}",
                    f"{layout['x'].min():.4f} → {layout['x'].max():.4f}",
                    f"{layout['y'].min():.4f} → {layout['y'].max():.4f}",
                ],
            }
        )
        st.dataframe(preparation, hide_index=True, use_container_width=True)
        prep_left, prep_right = st.columns(2)
        prep_left.markdown("**Visible induced references**")
        prep_left.dataframe(edges_a.head(16), use_container_width=True, hide_index=True)
        prep_right.markdown("**Actual stable node coordinates**")
        prep_right.dataframe(
            layout[layout["paper_id"].isin(paper_options[:12])],
            use_container_width=True,
            hide_index=True,
        )

    with tabs[2]:
        st.markdown("### Analysis · custom PageRank power iteration")
        st.markdown(
            "Each iteration distributes a node's score equally along outgoing references, redistributes dangling mass uniformly, and adds teleportation probability. The modeling assumption is that a citation from an influential paper is a stronger endorsement than one from a weakly connected paper. That assumption can reinforce publication-age bias."
        )
        analysis_left, analysis_right = st.columns([1.2, 1])
        analysis_left.plotly_chart(
            convergence_figure(result_a.pagerank.history), use_container_width=True
        )
        analysis_right.markdown(
            f"**Converged:** {result_a.pagerank.converged}  \n"
            f"**Iterations:** {result_a.pagerank.iterations}  \n"
            f"**Damping:** {DAMPING:.2f}  \n"
            f"**Dangling visible nodes:** {result_a.pagerank.dangling_nodes}  \n"
            f"**Final probability sum:** {result_a.rankings['pagerank'].sum():.12f}  \n"
            f"**Final L1 change:** {result_a.pagerank.history.iloc[-1]['l1_delta']:.3e}"
        )
        st.dataframe(result_a.pagerank.history.tail(10), use_container_width=True, hide_index=True)
        st.markdown("**Top visible papers · PageRank compared with citation baseline**")
        st.dataframe(
            result_a.rankings.head(15)[
                [
                    "paper_id",
                    "year",
                    "citation_count",
                    "citation_rank",
                    "pagerank",
                    "pagerank_rank",
                    "pagerank_rank_gain",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with tabs[3]:
        st.markdown("### Evaluation · PageRank versus the identical-graph baseline")
        evaluation_summary = pd.DataFrame(
            [
                {
                    "Measure": "Visible papers",
                    "Cutoff A": metrics_a.visible_papers,
                    "Cutoff B": metrics_b.visible_papers,
                },
                {
                    "Measure": "Visible references",
                    "Cutoff A": metrics_a.visible_references,
                    "Cutoff B": metrics_b.visible_references,
                },
                {
                    "Measure": "Uncited papers",
                    "Cutoff A": metrics_a.uncited_papers,
                    "Cutoff B": metrics_b.uncited_papers,
                },
                {
                    "Measure": "Disconnected components",
                    "Cutoff A": metrics_a.disconnected_components,
                    "Cutoff B": metrics_b.disconnected_components,
                },
                {
                    "Measure": "Top-10 method overlap",
                    "Cutoff A": metrics_a.top_10_overlap,
                    "Cutoff B": metrics_b.top_10_overlap,
                },
                {
                    "Measure": "PageRank / citation Spearman",
                    "Cutoff A": metrics_a.spearman_pagerank_vs_citations,
                    "Cutoff B": metrics_b.spearman_pagerank_vs_citations,
                },
            ]
        )
        st.dataframe(evaluation_summary, use_container_width=True, hide_index=True)
        st.markdown(
            f"Citation counts contain **{metrics_a.tied_citation_papers} papers involved in ties** at cutoff A. Ties share the same competition rank, so the next rank skips positions. The visible graph has **{metrics_a.disconnected_components} components**; its largest contains **{metrics_a.largest_component_papers} papers**. PageRank remains normalized across the whole graph rather than ranking each component separately."
        )
        st.markdown("#### Measured publication-age bias")
        st.dataframe(age_summary, use_container_width=True, hide_index=True)
        st.markdown(
            f"**Poor-result case:** {poor['paper_id']} was published in **{int(poor['year'])}** and has **0 incoming citations** in visible graph A. Its PageRank rank is **#{int(poor['pagerank_rank'])}**. Neither method can infer research quality from absent references; recent papers are especially exposed to this cold-start limitation."
        )
        st.markdown("#### Filtered visible rankings")
        export_papers = st.multiselect(
            "Optional paper filter for table and CSV",
            options=paper_options,
            default=[],
            help="Leave empty to export every visible paper at cutoff A.",
        )
        filtered = filter_rankings(result_a.rankings, paper_ids=export_papers)
        if filtered.empty:
            st.info(
                "No ranking rows match this paper filter. Clear the filter to restore the visible ranking table."
            )
        else:
            st.caption(
                f"Showing up to 100 of {len(filtered):,} visible papers. The CSV contains every matching row."
            )
            st.dataframe(
                filtered.head(100)[
                    [
                        "paper_id",
                        "title",
                        "topic",
                        "year",
                        "citation_count",
                        "citation_rank",
                        "pagerank",
                        "pagerank_rank",
                        "pagerank_rank_gain",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.download_button(
            "Download filtered rankings · CSV",
            data=rankings_to_csv(filtered),
            file_name="citation_galaxy_filtered_rankings.csv",
            mime="text/csv",
            disabled=filtered.empty,
        )

    with tabs[4]:
        st.markdown("### Scenario comparison · two cutoffs, one fixed corpus")
        st.button(
            "Run one-click default scenario", key="default_scenario_main", on_click=reset_defaults
        )
        changes = _scenario_changes(seed, scale, cutoff_a, cutoff_b, topics)
        changed = changes[changes["Changed"]]
        if changed.empty:
            st.success(
                "No settings changed: this is the default seed, scale, topic set and 2020/2025 cutoff comparison."
            )
        else:
            st.warning(
                "Changed settings: "
                + "; ".join(changed["Setting"].tolist())
                + ". All other default settings remain unchanged."
            )
        st.dataframe(changes, use_container_width=True, hide_index=True)
        common = comparison.dropna(subset=["pagerank_rank_shift"])
        improved = int((common["pagerank_rank_shift"] > 0).sum())
        declined = int((common["pagerank_rank_shift"] < 0).sum())
        unchanged = int((common["pagerank_rank_shift"] == 0).sum())
        new_at_b = int(comparison["new_at_cutoff_b"].sum())
        st.markdown(
            f"Among **{len(common)} papers visible at both cutoffs**, **{improved} improved**, **{declined} declined**, and **{unchanged} kept the same PageRank rank**. **{new_at_b} papers are newly visible at cutoff B**. Rank shifts compare positions, not absolute research quality."
        )
        if common.empty:
            st.info(
                "No papers occur at both cutoffs, so rank shifts are undefined. Choose overlapping cutoffs or restore the default scenario."
            )
        else:
            st.plotly_chart(rank_shift_figure(comparison), use_container_width=True)
            st.dataframe(
                common.head(20)[
                    [
                        "paper_id",
                        "title",
                        "year",
                        "pagerank_rank_a",
                        "pagerank_rank_b",
                        "pagerank_rank_shift",
                        "citation_count_a",
                        "citation_count_b",
                        "incoming_citation_change",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.markdown("#### Where the simple baseline performs poorly")
        baseline_case = result_a.rankings.sort_values(
            ["pagerank_rank_gain", "citation_count"], ascending=[False, False]
        ).iloc[0]
        st.markdown(
            f"**{baseline_case['paper_id']}** has **{int(baseline_case['citation_count'])} incoming citations**. Its citation-count rank is **#{int(baseline_case['citation_rank'])}**, while its PageRank rank is **#{int(baseline_case['pagerank_rank'])}**. The simple baseline misses the influence of its citing network; conversely, PageRank's older-paper advantage is quantified above rather than treated as research quality."
        )
        st.info(
            "Interpretation boundary: these are synthetic graph measurements only. No claim is made about real papers, research impact, readers, customers or deployment outcomes."
        )

    st.markdown("---")
    st.markdown(
        '<p class="small-mono">Standalone local project · deterministic corpus and layout · custom PageRank · no runtime network data</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
