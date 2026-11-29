"""Research Experiment module."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from config.settings import (AppConfig, TECHNIQUES, TECHNIQUE_LABELS, TASK_CATEGORIES, OUTPUT_FORMATS, AUDIENCES, TONES)
from core import analytics as A
from core.experiment_engine import ExperimentConfig, run_experiment, select_items, estimate_calls
from core.llm_service import LLMError
from database.db import Database, RUN_EXPORT_COLUMNS
from ui.components import hero, demo_banner, show_df, empty_state, estimate_note, navigate
from utils.export import df_to_csv_bytes, runs_to_json_bytes
from utils.helpers import now_iso


def render(db: Database, cfg: AppConfig) -> None:
    hero("Research Experiments", "Systematically test prompting techniques across a dataset, with repeated trials and stored results.")
    demo_banner(cfg)
    tab_new, tab_past = st.tabs(["▶️ New experiment", "🗃️ Past experiments & export"])
    with tab_new:
        _new_experiment(db, cfg)
    with tab_past:
        _past_experiments(db)


def _new_experiment(db: Database, cfg: AppConfig) -> None:
    ds = db.list_datasets()
    if ds.empty:
        empty_state("🗂️", "No datasets", "Add or upload a dataset on the Dataset Management page.")
        return
    names = {f"{r.dataset_name} ({r.num_items} prompts)": int(r.id) for r in ds.itertuples()}
    ds_label = st.selectbox("Dataset", list(names.keys()))
    ds_id = names[ds_label]
    items = db.get_dataset_items(ds_id)
    cats_available = sorted(items["category"].unique())

    c = st.columns([2, 1, 1])
    name = c[0].text_input("Experiment name", value=f"Experiment {now_iso()[:16].replace('T', ' ')}")
    trials = c[1].number_input("Trials per prompt", 1, 5, 1, help="Repeated runs measure consistency (≥2 enables cross-trial consistency).")
    max_prompts = c[2].number_input("Max prompts (0 = all)", 0, 500, 0)
    cats = st.multiselect("Categories (empty = all)", cats_available)
    techs = st.multiselect("Techniques (the original prompt is always included as baseline)", list(TECHNIQUES.keys()),
                           default=["zero_shot", "role_based", "few_shot", "structured", "chain_of_thought",
                                    "context_enriched", "constraint_based"],
                           format_func=lambda t: TECHNIQUE_LABELS[t])
    with st.expander("Task preferences applied to every prompt"):
        p = st.columns(4)
        fmt = p[0].selectbox("Output format", OUTPUT_FORMATS, key="exp_fmt")
        aud = p[1].selectbox("Audience", AUDIENCES, key="exp_aud")
        tone = p[2].selectbox("Tone", TONES, key="exp_tone")
        maxlen = p[3].number_input("Max length (words)", 0, 3000, 300, 50, key="exp_len")
        llm_refine = st.checkbox("Use LLM rewriting inside Automatic Refinement", value=False, disabled=cfg.is_demo)

    exp = ExperimentConfig(name=name, techniques=techs, trials=int(trials), categories=cats, max_prompts=int(max_prompts),
                           output_format=fmt, audience=aud, tone=tone, max_length=int(maxlen), use_llm_refine=llm_refine,
                           dataset_id=ds_id, dataset_name=ds_label)
    selected = select_items(items, exp)
    judge = cfg.evaluator_mode in ("hybrid", "llm") and not cfg.is_demo
    calls = estimate_calls(len(selected), exp, judge)
    st.info(f"**{len(selected)} prompts × {len(techs) + 1} prompts each × {int(trials)} trial(s)** = "
            f"{len(selected) * (len(techs) + 1) * int(trials)} generations"
            + (f" + the same number of judge calls (≈ {calls} API calls in total)." if judge else ".")
            + f" Provider: **{cfg.provider} / {cfg.model}**, evaluator: **{cfg.evaluator_mode}**.")
    if cfg.request_delay and not cfg.is_demo:
        st.caption(f"⏱️ With a {cfg.request_delay:g}s delay between calls this takes at least ~{calls * cfg.request_delay / 60:.0f} minutes. "
                   "Keep this tab open; completed runs are saved as they finish.")
    if calls > 300 and not cfg.is_demo:
        st.warning("This is a large run. Free API tiers have rate limits; consider fewer prompts or trials first.")
    with st.expander("Preview selected prompts"):
        show_df(selected)

    if st.button("🧪 Run experiment", type="primary", disabled=not techs or selected.empty):
        if not cfg.has_api_key():
            st.error("No API key for the selected provider. Configure it in Settings or use Demo mode.")
            return
        bar = st.progress(0.0, text="Starting…")
        st.caption("You can press **Stop** (top-right) at any time; completed runs are kept.")
        try:
            res = run_experiment(items, exp, cfg, db,
                                 progress=lambda d, t, m: bar.progress(min(d / max(t, 1), 1.0), text=f"{d}/{t} · {m}"))
        except (ValueError, LLMError) as e:
            bar.empty()
            st.error(getattr(e, "user_message", str(e)))
            return
        bar.empty()
        if res["status"] == "completed":
            st.success(f"Experiment #{res['experiment_id']} completed: {res['runs']} runs, {res['errors']} error(s).")
        else:
            st.warning(f"Experiment #{res['experiment_id']} {res['status']}: {res['runs']}/{res['planned']} runs. {res['message'] or ''}")
        st.session_state["last_experiment"] = res["experiment_id"]

    last = st.session_state.get("last_experiment")
    if last:
        runs = db.get_runs(experiment_ids=[last])
        if not runs.empty:
            st.markdown(f"#### Results of experiment #{last}")
            ts = A.technique_summary(runs)
            show_df(ts[["rank", "label", "runs", "mean", "median", "std", "ci_low", "ci_high", "mean_time_s"]].round(2))
            estimate_note()
            if st.button("📊 Open in Analytics"):
                st.session_state["analytics_exp"] = [last]
                navigate("📊 Analytics")


def _past_experiments(db: Database) -> None:
    exps = db.list_experiments()
    if exps.empty:
        empty_state("🗃️", "No experiments yet", "Completed experiments and optimizer sessions are listed here.")
        return
    show_df(exps[["id", "name", "source", "dataset_name", "provider", "model", "is_demo", "evaluator_mode", "status",
                  "num_runs", "created_at"]])
    ids = exps["id"].tolist()
    sel = st.multiselect("Select experiments", ids, default=ids[:1],
                         format_func=lambda i: f"#{i} · {exps.set_index('id').loc[i, 'name']}")
    if not sel:
        return
    runs = db.get_runs(experiment_ids=sel, include_errors=True)
    st.caption(f"{len(runs)} stored runs in the selection.")
    export = runs[[c for c in RUN_EXPORT_COLUMNS if c in runs.columns]]
    c = st.columns(4)
    c[0].download_button("⬇️ Export CSV", df_to_csv_bytes(export), file_name="promptpilot_runs.csv", mime="text/csv")
    c[1].download_button("⬇️ Export JSON", runs_to_json_bytes(export, exps[exps["id"].isin(sel)]),
                         file_name="promptpilot_runs.json", mime="application/json")
    with c[2].popover("🗑️ Delete selected"):
        st.write(f"Permanently delete {len(sel)} experiment(s) and their runs?")
        if st.button("Yes, delete", type="primary"):
            for i in sel:
                db.delete_experiment(int(i))
            st.success("Deleted.")
            st.rerun()
    with st.expander("Reproducibility snapshot (configuration, no API keys)"):
        for i in sel:
            cfg = json.loads(exps.set_index("id").loc[i, "config_json"])
            st.markdown(f"**Experiment #{i}**")
            st.json(cfg)
    with st.expander("Browse runs"):
        show_df(export.drop(columns=["original_prompt"], errors="ignore").head(500))
