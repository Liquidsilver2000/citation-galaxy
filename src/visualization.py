"""Reusable Plotly views for citation-network exploration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

NAVY = "#080C16"
PANEL = "#101827"
CYAN = "#42DCE8"
WHITE = "#F2F6FA"
MUTED = "#9AAABC"
GRID = "#203044"
AMBER = "#F2B84B"
RED = "#F27878"
GREEN = "#65D6AD"
TOPIC_COLORS = {
    "Machine Learning": "#42DCE8",
    "Climate Informatics": "#65D6AD",
    "Computational Biology": "#F2B84B",
    "Digital Humanities": "#F27878",
    "Quantum Computing": "#B6A1E8",
}
TOPIC_SYMBOLS = {
    "Machine Learning": "circle",
    "Climate Informatics": "square",
    "Computational Biology": "diamond",
    "Digital Humanities": "cross",
    "Quantum Computing": "triangle-up",
}


def _style(fig: go.Figure, height: int = 440) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=24, r=24, t=52, b=24),
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(family="Consolas, 'Courier New', monospace", color=WHITE, size=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=MUTED),
        ),
        hoverlabel=dict(bgcolor=NAVY, font_color=WHITE),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def _edge_trace(
    edges: pd.DataFrame,
    positions: pd.DataFrame,
    *,
    color: str,
    width: float,
    name: str,
) -> go.Scatter:
    coordinates = positions.set_index("paper_id")
    x: list[float | None] = []
    y: list[float | None] = []
    for edge in edges.itertuples(index=False):
        source = coordinates.loc[edge.source_paper_id]
        target = coordinates.loc[edge.target_paper_id]
        x.extend([float(source["x"]), float(target["x"]), None])
        y.extend([float(source["y"]), float(target["y"]), None])
    return go.Scatter(
        x=x,
        y=y,
        mode="lines",
        name=name,
        line=dict(color=color, width=width),
        hoverinfo="skip",
        showlegend=False,
    )


def network_figure(
    rankings: pd.DataFrame,
    references: pd.DataFrame,
    layout: pd.DataFrame,
    selected_paper: str,
) -> go.Figure:
    """Draw a stable selectable graph and the selected citation neighborhood."""

    positioned = rankings.merge(layout, on="paper_id", validate="one_to_one")
    coordinates = positioned[["paper_id", "x", "y"]]
    fig = go.Figure()
    fig.add_trace(
        _edge_trace(references, coordinates, color="#2A3B4D", width=0.65, name="References")
    )
    incoming = references[references["target_paper_id"] == selected_paper]
    outgoing = references[references["source_paper_id"] == selected_paper]
    if not incoming.empty:
        fig.add_trace(_edge_trace(incoming, coordinates, color=AMBER, width=2.0, name="Incoming"))
    if not outgoing.empty:
        fig.add_trace(_edge_trace(outgoing, coordinates, color=CYAN, width=2.0, name="Outgoing"))

    incoming_nodes = set(incoming["source_paper_id"])
    outgoing_nodes = set(outgoing["target_paper_id"])
    maximum = max(float(positioned["pagerank"].max()), 1e-15)
    for topic, subset in positioned.groupby("topic", sort=True):
        border_colors = []
        border_widths = []
        labels = []
        for row in subset.itertuples(index=False):
            if row.paper_id == selected_paper:
                border_colors.append(WHITE)
                border_widths.append(4)
                labels.append("SEL")
            elif row.paper_id in incoming_nodes:
                border_colors.append(AMBER)
                border_widths.append(2.4)
                labels.append("IN")
            elif row.paper_id in outgoing_nodes:
                border_colors.append(CYAN)
                border_widths.append(2.4)
                labels.append("OUT")
            else:
                border_colors.append(NAVY)
                border_widths.append(0.7)
                labels.append(str(row.pagerank_rank) if row.pagerank_rank <= 10 else "")
        fig.add_trace(
            go.Scatter(
                x=subset["x"],
                y=subset["y"],
                mode="markers+text",
                name=topic,
                customdata=subset[
                    ["paper_id", "title", "year", "citation_count", "pagerank", "pagerank_rank"]
                ],
                text=labels,
                textposition="middle center",
                textfont=dict(size=9, color=NAVY),
                marker=dict(
                    size=9 + 24 * np.sqrt(subset["pagerank"] / maximum),
                    symbol=TOPIC_SYMBOLS.get(topic, "circle"),
                    color=TOPIC_COLORS.get(topic, CYAN),
                    line=dict(color=border_colors, width=border_widths),
                    opacity=0.92,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> · %{customdata[1]}<br>Year: %{customdata[2]}"
                    "<br>Incoming citations: %{customdata[3]}<br>PageRank: %{customdata[4]:.6f}"
                    "<br>PageRank rank: %{customdata[5]}<extra></extra>"
                ),
            )
        )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(dragmode="select", selectdirection="any")
    return _style(fig, height=650)


def year_topic_figure(papers: pd.DataFrame, selected_paper: str) -> go.Figure:
    """Show visible publication counts by year and topic with selected-year context."""

    counts = papers.groupby(["year", "topic"], sort=True).size().rename("papers").reset_index()
    fig = go.Figure()
    for topic, subset in counts.groupby("topic", sort=True):
        fig.add_trace(
            go.Bar(
                x=subset["year"],
                y=subset["papers"],
                name=topic,
                marker=dict(
                    color=TOPIC_COLORS.get(topic, CYAN),
                    pattern_shape={
                        "Machine Learning": "",
                        "Climate Informatics": "/",
                        "Computational Biology": ".",
                        "Digital Humanities": "x",
                        "Quantum Computing": "+",
                    }.get(topic, ""),
                ),
                customdata=subset[["topic"]],
                hovertemplate="%{x}<br>%{customdata[0]}<br>%{y} papers<extra></extra>",
            )
        )
    selected = papers[papers["paper_id"] == selected_paper]
    if not selected.empty:
        year = int(selected.iloc[0]["year"])
        fig.add_vline(x=year, line_dash="dash", line_color=WHITE, line_width=1.5)
        fig.add_annotation(
            x=year,
            y=1.04,
            yref="paper",
            text=f"Selected · {year}",
            showarrow=False,
            font=dict(color=WHITE),
            xanchor="left",
        )
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Publication year", dtick=1, tickangle=-35)
    fig.update_yaxes(title="Visible papers", rangemode="tozero")
    return _style(fig, height=390)


def convergence_figure(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=history["iteration"],
            y=history["l1_delta"],
            mode="lines+markers",
            line=dict(color=CYAN, width=2),
            marker=dict(size=5),
            hovertemplate="Iteration %{x}<br>L1 change %{y:.2e}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Power iteration")
    fig.update_yaxes(title="L1 probability change", type="log")
    return _style(fig, height=330)


def rank_shift_figure(comparison: pd.DataFrame) -> go.Figure:
    common = comparison.dropna(subset=["pagerank_rank_shift"]).copy()
    common["absolute_shift"] = common["pagerank_rank_shift"].abs()
    improved = common[common["pagerank_rank_shift"] > 0].nlargest(7, "pagerank_rank_shift")
    declined = common[common["pagerank_rank_shift"] < 0].nsmallest(7, "pagerank_rank_shift")
    subset = pd.concat([declined, improved]).drop_duplicates("paper_id")
    if subset.empty:
        subset = common.nlargest(min(14, len(common)), "absolute_shift")
    subset = subset.sort_values("pagerank_rank_shift")
    colors = [CYAN if value >= 0 else AMBER for value in subset["pagerank_rank_shift"]]
    fig = go.Figure(
        go.Bar(
            x=subset["pagerank_rank_shift"],
            y=subset["paper_id"],
            orientation="h",
            marker_color=colors,
            customdata=subset[["title", "citation_count_a", "citation_count_b"]],
            hovertemplate=(
                "%{y} · %{customdata[0]}<br>Rank shift: %{x:+.0f}"
                "<br>Citations A/B: %{customdata[1]} / %{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title="PageRank rank shift · positive = improved at cutoff B")
    fig.update_yaxes(title="Paper")
    return _style(fig, height=460)
