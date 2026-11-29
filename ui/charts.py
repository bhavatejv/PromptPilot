"""
Plotly chart builders. Every function receives REAL data (DataFrames computed from
stored runs) and returns a figure; callers show an empty state when there is no data.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config.settings import TECHNIQUE_LABELS, METRICS, METRIC_LABELS

PALETTE = ["#6C5CE7", "#00B4D8", "#2BB673", "#F4A261", "#E76F51", "#8E7DBE", "#3A86FF", "#FFBE0B", "#FB5607", "#8D99AE"]
TECH_COLORS: Dict[str, str] = {label: PALETTE[i % len(PALETTE)] for i, label in enumerate(TECHNIQUE_LABELS.values())}


def _layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16)), height=height,
                      margin=dict(l=10, r=10, t=55, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


def technique_bar(ts: pd.DataFrame) -> go.Figure:
    """1. Mean overall score per technique with 95% CI error bars."""
    d = ts.sort_values("mean")
    err_plus = (d["ci_high"] - d["mean"]).fillna(0)
    err_minus = (d["mean"] - d["ci_low"]).fillna(0)
    fig = go.Figure(go.Bar(
        x=d["mean"], y=d["label"], orientation="h",
        marker_color=[TECH_COLORS.get(l, PALETTE[0]) for l in d["label"]],
        error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, thickness=1.2),
        text=[f"{v:.1f}" for v in d["mean"]], textposition="inside",
        hovertemplate="%{y}<br>Mean %{x:.2f}<extra></extra>"))
    fig.update_xaxes(title="Mean overall score (0–100)", range=[0, 100])
    return _layout(fig, "Prompting techniques — mean overall score (95% CI)")


def metric_radar(metric_df: pd.DataFrame, techniques: List[str] | None = None) -> go.Figure:
    """2. Radar of the seven metrics. metric_df: index = technique label, columns = metric labels."""
    fig = go.Figure()
    rows = metric_df.loc[[t for t in (techniques or metric_df.index) if t in metric_df.index]]
    cats = list(metric_df.columns)
    for label, row in rows.iterrows():
        vals = [float(row[c]) for c in cats]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=cats + cats[:1], name=str(label), fill="toself",
                                      opacity=0.55, line=dict(color=TECH_COLORS.get(label))))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], visible=True)))
    return _layout(fig, "Evaluation metrics by technique", 480)


def iteration_line(df: pd.DataFrame, x: str = "iteration", y: str = "response_score", group: str = "prompt_id",
                   title: str = "Optimization iterations — response score") -> go.Figure:
    """3. Score after each refinement iteration (one line per prompt)."""
    d = df.copy()
    d[group] = d[group].astype(str)
    fig = px.line(d, x=x, y=y, color=group, markers=True, hover_data=[c for c in ["prompt_quality"] if c in d])
    if "prompt_quality" in d and group == "prompt_id" and d[group].nunique() == 1:
        fig.add_scatter(x=d[x], y=d["prompt_quality"], mode="lines+markers", name="Prompt quality (analyzer)",
                        line=dict(dash="dot"))
    fig.update_xaxes(dtick=1, title="Iteration (0 = starting prompt)")
    fig.update_yaxes(title="Score", range=[0, 100])
    return _layout(fig, title)


def heatmap(matrix: pd.DataFrame) -> go.Figure:
    """4. Techniques × task categories (mean overall score)."""
    fig = go.Figure(go.Heatmap(z=matrix.values, x=list(matrix.columns), y=list(matrix.index), colorscale="Viridis",
                               zmin=0, zmax=100, text=[[("" if pd.isna(v) else f"{v:.0f}") for v in r] for r in matrix.values],
                               texttemplate="%{text}", hovertemplate="%{y} · %{x}<br>%{z:.2f}<extra></extra>",
                               colorbar=dict(title="Score")))
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, "Technique × category heatmap (mean overall score)", 460)


def usage_pie(counts: pd.Series) -> go.Figure:
    """5. How often each technique was run."""
    fig = go.Figure(go.Pie(labels=list(counts.index), values=list(counts.values), hole=0.45,
                           marker=dict(colors=[TECH_COLORS.get(l, PALETTE[0]) for l in counts.index])))
    return _layout(fig, "Technique usage (number of runs)")


def time_vs_quality(df: pd.DataFrame) -> go.Figure:
    """6. Response time versus quality."""
    fig = px.scatter(df, x="execution_time", y="overall_score", color="technique_label",
                     color_discrete_map=TECH_COLORS, hover_data=[c for c in ["task_id", "category", "model"] if c in df],
                     opacity=0.75)
    fig.update_xaxes(title="Execution time (s)")
    fig.update_yaxes(title="Overall score", range=[0, 100])
    return _layout(fig, "Response time vs quality")


def category_bars(df: pd.DataFrame) -> go.Figure:
    """7. Category-wise score comparison (grouped bars)."""
    g = df.groupby(["category", "technique_label"])["overall_score"].mean().reset_index()
    fig = px.bar(g, x="category", y="overall_score", color="technique_label", barmode="group",
                 color_discrete_map=TECH_COLORS)
    fig.update_yaxes(title="Mean overall score", range=[0, 100])
    fig.update_xaxes(title="")
    return _layout(fig, "Category-wise score comparison", 460)


# ---- charts for a single optimizer session --------------------------------
def candidates_bar(cands: List[dict]) -> go.Figure:
    valid = [c for c in cands if c.get("overall") is not None]
    best = max(valid, key=lambda c: c["overall"])["technique"] if valid else None
    fig = go.Figure(go.Bar(
        x=[c["label"] for c in valid], y=[c["overall"] for c in valid],
        marker_color=["#2BB673" if c["technique"] == best else TECH_COLORS.get(c["label"], PALETTE[0]) for c in valid],
        text=[f"{c['overall']:.1f}" for c in valid], textposition="outside"))
    fig.update_yaxes(range=[0, 105], title="Overall score")
    fig.update_xaxes(tickangle=-25)
    return _layout(fig, "Overall score per prompt (best highlighted in green)", 400)


def session_radar(cands: List[dict]) -> go.Figure:
    df = pd.DataFrame([{METRIC_LABELS[m]: c["scores"][m] for m in METRICS} for c in cands],
                      index=[c["label"] for c in cands])
    return metric_radar(df)
