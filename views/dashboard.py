"""Home Dashboard."""
from __future__ import annotations

import streamlit as st

from config.settings import AppConfig
from core import analytics as A
from database.db import Database
from ui import charts
from ui.components import hero, card, demo_banner, empty_state, show_chart, show_df, navigate, estimate_note


def render(db: Database, cfg: AppConfig) -> None:
    hero("PromptPilot", "Analyze, optimize, test and compare prompts for Large Language Models — with real, stored experiment data.")
    demo_banner(cfg)

    counts = db.summary_counts()
    runs = db.get_runs()
    k = A.kpis(runs) if not runs.empty else {}

    c = st.columns(5)
    with c[0]:
        card("Prompts tested", str(k.get("prompts_tested", 0)), f"{counts['prompts']} stored")
    with c[1]:
        card("Experiments", str(counts["experiments"]), f"{counts['runs']} evaluated runs")
    with c[2]:
        card("Avg quality", f"{k['avg_score']:.1f}" if k else "–", "estimated, 0–100")
    with c[3]:
        card("Best technique", k.get("best_technique") or "–",
             f"mean {k['best_technique_score']:.1f}" if k.get("best_technique_score") else "no data yet", best=bool(k))
    with c[4]:
        g = k.get("avg_improvement_points")
        card("Gain vs baseline", f"{g:+.1f} pts" if g is not None else "–", "optimized − original (paired)")
    if k and k.get("demo_runs"):
        st.caption(f"⚠️ {k['demo_runs']} of {k['runs']} runs are demo-mode simulations. Filter them out on the Analytics page.")

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.subheader("Quick start")
        st.markdown(
            "1. **Prompt Optimizer** → enter a prompt, analyze it, generate optimized versions and get a recommendation.\n"
            "2. **Prompt Comparison** → compare any two prompts and responses side by side.\n"
            "3. **Experiments** → run the 36-prompt research dataset across techniques with repeated trials.\n"
            "4. **Analytics** → charts, statistics, hypothesis tests and an exportable research report.")
        b1, b2, b3 = st.columns(3)
        if b1.button("✨ Optimize a prompt", type="primary"):
            navigate("✨ Prompt Optimizer")
        if b2.button("🧪 Run an experiment"):
            navigate("🧪 Experiments")
        if b3.button("⚙️ Configure LLM"):
            navigate("⚙️ Settings")
    with right:
        st.subheader("Technique leaderboard")
        if runs.empty:
            empty_state("📭", "No experiments yet", "Run the optimizer or an experiment to populate this leaderboard.")
        else:
            ts = A.technique_summary(runs)
            show_chart(charts.technique_bar(ts))
            estimate_note()

    st.subheader("Recent experiments")
    exps = db.list_experiments()
    if exps.empty:
        st.info("No experiments recorded yet.")
    else:
        view = exps.head(8)[["id", "name", "source", "provider", "model", "is_demo", "status", "num_runs", "created_at"]]
        show_df(view.rename(columns={"is_demo": "demo"}))
