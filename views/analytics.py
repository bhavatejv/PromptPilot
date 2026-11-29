"""Analytics dashboard + research report."""
from __future__ import annotations

import streamlit as st

from config.settings import AppConfig, BASELINE
from core import analytics as A
from core.report_generator import generate_report, AWAITING
from database.db import Database, RUN_EXPORT_COLUMNS
from ui import charts
from ui.components import hero, card, show_chart, show_df, empty_state, estimate_note
from utils.export import df_to_csv_bytes, runs_to_json_bytes


def render(db: Database, cfg: AppConfig) -> None:
    hero("Analytics", "Charts and statistics computed from stored experiment runs — no sample or fabricated data.")
    all_runs = db.get_runs()
    if all_runs.empty:
        empty_state("📊", AWAITING, "Run the Prompt Optimizer or an Experiment; charts appear here automatically.")
        return

    exps = db.list_experiments()
    with st.container(border=True):
        f = st.columns([2.2, 1, 1])
        options = exps["id"].tolist()
        default = [i for i in st.session_state.pop("analytics_exp", []) if i in options]
        sel = f[0].multiselect("Experiments (empty = all)", options, default=default,
                               format_func=lambda i: f"#{i} · {exps.set_index('id').loc[i, 'name']}")
        has_real = bool((all_runs["is_demo"] == 0).any())
        include_demo = f[1].toggle("Include demo runs", value=not has_real,
                                   help="Demo responses are simulated; exclude them for research conclusions.")
        only_research = f[2].toggle("Research experiments only", value=False,
                                    help="Exclude single-prompt optimizer sessions.")
    runs = db.get_runs(experiment_ids=sel or None, include_demo=include_demo, source="experiment" if only_research else None)
    if runs.empty:
        empty_state("🔎", "No runs match the filters", "Adjust the filters above.")
        return
    d = A.prepare(runs)
    if d["is_demo"].any():
        st.warning(f"{int(d['is_demo'].sum())} of {len(d)} runs are DEMO simulations — use them to explore the dashboard only, "
                   "not as research evidence.")

    k = A.kpis(d)
    c = st.columns(6)
    with c[0]:
        card("Prompts tested", str(k["prompts_tested"]))
    with c[1]:
        card("Experiments", str(k["experiments"]), f"{k['runs']} runs")
    with c[2]:
        card("Avg quality", f"{k['avg_score']:.1f}", "estimated")
    with c[3]:
        card("Best technique", k["best_technique"] or "–", f"{k['best_technique_score']:.1f}" if k["best_technique_score"] else "", best=True)
    with c[4]:
        g = k["avg_improvement_points"]
        card("Avg gain vs baseline", f"{g:+.1f}" if g is not None else "–", "points (paired)")
    with c[5]:
        card("Most used", k["most_used_technique"] or "–", "technique")
    estimate_note()

    t1, t2, t3, t4 = st.tabs(["📈 Charts", "🧮 Statistics", "🧪 Hypotheses", "📝 Research report"])
    with t1:
        ts = A.technique_summary(d)
        a, b = st.columns(2)
        with a:
            show_chart(charts.technique_bar(ts))                         # 1
        with b:
            mbt = A.metric_by_technique(d)
            show_chart(charts.metric_radar(mbt))                         # 2
        a, b = st.columns(2)
        with a:
            mat = A.category_technique_matrix(d)
            if not mat.empty:
                show_chart(charts.heatmap(mat))                          # 4
        with b:
            show_chart(charts.usage_pie(d["technique_label"].value_counts()))  # 5
        a, b = st.columns(2)
        with a:
            show_chart(charts.time_vs_quality(d))                        # 6
        with b:
            show_chart(charts.category_bars(d))                          # 7
        hist = db.get_iteration_history()                                # 3
        if hist.empty:
            st.info("Iteration chart: run **Iterative optimization** on the Prompt Optimizer page to record iteration data.")
        else:
            show_chart(charts.iteration_line(hist.tail(60)))

    with t2:
        st.markdown("#### Technique ranking")
        show_df(A.technique_summary(d)[["rank", "label", "runs", "mean", "median", "std", "ci_low", "ci_high",
                                         "mean_time_s", "mean_tokens"]].round(2))
        st.markdown("#### Baseline vs optimized (paired, trial-averaged, Holm-corrected)")
        pt = A.paired_tests(d)
        if pt.empty:
            st.info("Needs runs that include the original prompt as baseline.")
        else:
            show_df(pt[["label", "n", "mean_baseline", "mean_technique", "mean_diff", "ci_low", "ci_high", "t_p", "t_p_holm",
                        "wilcoxon_p", "cohens_dz", "significant", "note"]].round(4))
            st.caption(f"Tests require ≥ {A.MIN_N} paired prompts. p < {A.ALPHA} after Holm correction = significant.")
        st.markdown("#### Category-wise ranking")
        show_df(A.category_ranking(d).round(2))
        st.markdown("#### Descriptive statistics")
        st.dataframe(A.descriptive_stats(d).round(2))
        st.download_button("⬇️ Export filtered runs (CSV)", df_to_csv_bytes(runs[[c for c in RUN_EXPORT_COLUMNS if c in runs]]),
                           file_name="promptpilot_filtered_runs.csv", mime="text/csv")
        st.download_button("⬇️ Export filtered runs (JSON)", runs_to_json_bytes(runs[[c for c in RUN_EXPORT_COLUMNS if c in runs]], exps),
                           file_name="promptpilot_filtered_runs.json", mime="application/json")

    with t3:
        st.caption("Hypotheses are tested only on the stored data shown. A verdict is never assumed in advance.")
        for h in A.hypothesis_tests(d):
            icon = "✅" if h["verdict"].startswith("Supported") else ("🟡" if "Partially" in h["verdict"] else
                                                                    ("⏳" if "Insufficient" in h["verdict"] else "❌"))
            with st.container(border=True):
                st.markdown(f"**{h['id']}** — {h['statement']}")
                st.markdown(f"{icon} **{h['verdict']}**")
                st.caption(h["evidence"])

    with t4:
        if st.button("📝 Generate research report", type="primary"):
            st.session_state["report_md"] = generate_report(runs, exps)
        rep = st.session_state.get("report_md")
        if rep:
            st.download_button("⬇️ Download report (.md)", rep.encode("utf-8"), file_name="promptpilot_report.md", mime="text/markdown")
            with st.container(border=True):
                st.markdown(rep)
