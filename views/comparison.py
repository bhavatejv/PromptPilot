"""Prompt Comparison page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import AppConfig, METRICS, METRIC_LABELS, TECHNIQUE_LABELS, BASELINE
from core.recommendation_engine import recommend, compare_two, improvement_over_baseline
from database.db import Database
from ui import charts
from ui.components import hero, card, show_chart, show_df, empty_state, estimate_note
from utils.helpers import truncate


def _cands_from_runs(df: pd.DataFrame) -> list[dict]:
    out = []
    for _, r in df.iterrows():
        out.append({"technique": r["technique"], "label": TECHNIQUE_LABELS.get(r["technique"], r["technique"]),
                    "prompt": r["optimized_prompt"], "original_prompt": r["original_prompt"],
                    "response": r["generated_response"] or "", "overall": r["overall_score"],
                    "scores": {m: r[f"{m}_score"] for m in METRICS}, "latency": r["execution_time"],
                    "total_tokens": None if pd.isna(r["token_usage"]) else int(r["token_usage"]),
                    "error": r["error"], "rationale": "", "is_demo": bool(r["is_demo"]), "eval_method": r["eval_method"]})
    return out


def render(db: Database, cfg: AppConfig) -> None:
    hero("Prompt Comparison", "Original vs optimized prompts side by side, with scores, timing and an explanation of the winner.")

    sources = {}
    session = st.session_state.get("opt_session")
    if session and session.get("recommendation"):
        sources["Current optimizer session"] = ("session", None)
    exps = db.list_experiments(source="optimizer")
    for _, e in exps.iterrows():
        sources[f"#{e['id']} · {truncate(e['name'], 60)} · {e['model']}{' (demo)' if e['is_demo'] else ''}"] = ("db", int(e["id"]))
    if not sources:
        empty_state("⚖️", "Nothing to compare yet", "Run the Prompt Optimizer first — its results appear here automatically.")
        return

    choice = st.selectbox("Optimizer run to compare", list(sources.keys()))
    kind, exp_id = sources[choice]
    if kind == "session":
        cands = [c for c in session["candidates"] if not c["error"]]
        is_demo = session["is_demo"]
    else:
        runs = db.get_runs(experiment_ids=[exp_id])
        cands = _cands_from_runs(runs)
        is_demo = bool(cands and cands[0]["is_demo"])
    if not cands:
        empty_state("⚠️", "No successful runs in this session", "All LLM calls failed for this run.")
        return
    if is_demo:
        st.caption("🧪 Demo-mode data: simulated responses, rule-based scores.")

    rec = recommend(cands)
    best, base = rec["best"], rec["baseline"]
    original_text = session["spec"]["prompt"] if kind == "session" else cands[0].get("original_prompt", "")

    # Score cards
    cols = st.columns(min(len(cands), 5))
    for i, c in enumerate(sorted(cands, key=lambda x: -x["overall"])[:5]):
        imp = improvement_over_baseline(c, base)
        with cols[i]:
            card(c["label"], f"{c['overall']:.1f}",
                 (f"{imp:+.1f}% vs original · " if imp is not None and c["technique"] != BASELINE else "") + f"{c['latency'] or 0:.2f}s",
                 best=c is best)

    st.subheader("Comparison table")
    rows = []
    for c in sorted(cands, key=lambda x: -x["overall"]):
        imp = improvement_over_baseline(c, base)
        rows.append({"Technique": c["label"] + (" ⭐ best" if c is best else ""),
                     "Original Prompt": truncate(original_text, 60), "Optimized Prompt": truncate(c["prompt"], 90),
                     "Generated Response": truncate(c["response"], 110), "Evaluation Score": round(c["overall"], 2),
                     "Improvement %": None if imp is None or c["technique"] == BASELINE else round(imp, 1),
                     "Time (s)": c["latency"], "Tokens": c["total_tokens"]})
    show_df(pd.DataFrame(rows))
    estimate_note()
    show_chart(charts.candidates_bar(cands))
    st.markdown("#### Why the recommended prompt performed better")
    st.markdown(rec["explanation"])

    # Head-to-head
    st.subheader("Head-to-head comparison")
    labels = [c["label"] for c in cands]
    c1, c2 = st.columns(2)
    default_a = labels.index(best["label"])
    default_b = labels.index(base["label"]) if base and base["label"] in labels and base is not best else (1 if len(labels) > 1 else 0)
    la = c1.selectbox("Prompt A", labels, index=default_a, key="cmp_a")
    lb = c2.selectbox("Prompt B", labels, index=default_b, key="cmp_b")
    a = cands[labels.index(la)]
    b = cands[labels.index(lb)]
    if a is b:
        st.info("Select two different prompts.")
        return
    cmp = compare_two(a, b)
    st.markdown(cmp["summary"])
    show_chart(charts.session_radar([a, b]))
    d = pd.DataFrame([{"Metric": METRIC_LABELS[m], la: a["scores"][m], lb: b["scores"][m], "Difference (A − B)": cmp["deltas"][m]}
                      for m in METRICS])
    show_df(d)
    pa, pb = st.columns(2)
    for col, c, name in ((pa, a, "A"), (pb, b, "B")):
        with col:
            st.markdown(f"**{name}: {c['label']}** — {c['overall']:.1f} · {c['latency'] or 0:.2f}s"
                        + (f" · {c['total_tokens']} tokens" if c.get("total_tokens") else ""))
            with st.expander("Prompt", expanded=False):
                st.code(c["prompt"], language="markdown")
            st.markdown("**Response**")
            st.markdown(c["response"])
