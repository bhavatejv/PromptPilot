"""Prompt Optimizer page: Enter → Analyze → Optimize → Generate → Evaluate → Compare → Recommend → Save."""
from __future__ import annotations

import difflib

import pandas as pd
import streamlit as st

from config.settings import (AppConfig, TASK_CATEGORIES, OUTPUT_FORMATS, AUDIENCES, COMPLEXITY_LEVELS, TONES,
                             TECHNIQUES, TECHNIQUE_LABELS, METRICS, METRIC_LABELS, BASELINE)
from core.evaluation_engine import metric_table
from core.experiment_engine import run_optimization_session, rerun_prompt, iterative_optimize
from core.prompt_analyzer import analyze_prompt
from core.prompt_optimizer import PromptSpec, generate_optimized_prompts
from database.db import Database, DatabaseError
from ui import charts
from ui.components import (hero, card, badge, score_kind, demo_banner, show_chart, show_df, workflow_steps,
                           estimate_note, empty_state, navigate)

EXAMPLES = {
    "— choose an example —": None,
    "Explain recursion (Education)": ("Explain recursion", "Education"),
    "Prime number function (Coding)": ("Write a Python function to check if a number is prime", "Coding"),
    "Summarize remote work text (Summarization)": ("Summarize: Remote work has grown rapidly since 2020. Companies report lower office costs and access to a wider talent pool, while employees value flexibility. However, managers worry about collaboration and onboarding. Many firms now adopt hybrid models.", "Summarization"),
    "Story about a robot (Creative Writing)": ("Write a story about a robot", "Creative Writing"),
    "Capital of Australia (Question Answering)": ("What is the capital of Australia?", "Question Answering"),
    "Bat and ball puzzle (Reasoning)": ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?", "Reasoning"),
    "Sales trend (Data Analysis)": ("Monthly sales were 120, 135, 150, 90, 160. What does this tell us?", "Data Analysis"),
    "Leave request email (Professional Writing)": ("write email to manager for leave", "Professional Writing"),
    "Tips for productivity (General)": ("give me some tips to be more productive", "General"),
}

FORM_KEYS = {"opt_prompt": "", "opt_category": "General", "opt_format": "Auto", "opt_audience": "General audience",
             "opt_complexity": "Intermediate", "opt_tone": "Neutral", "opt_maxlen": 300, "opt_constraints": ""}


def _init_state() -> None:
    for k, v in FORM_KEYS.items():
        st.session_state.setdefault(k, v)
    reuse = st.session_state.pop("reuse_prompt", None)  # from the Prompt Library
    if reuse:
        st.session_state["opt_prompt"] = reuse["prompt"]
        if reuse.get("category") in TASK_CATEGORIES:
            st.session_state["opt_category"] = reuse["category"]
        _reset_results()


def _reset_results() -> None:
    for k in ("opt_analysis", "opt_session", "opt_rerun", "opt_iter", "opt_preview"):
        st.session_state.pop(k, None)


def _load_example() -> None:
    ex = EXAMPLES.get(st.session_state.get("opt_example"))
    if ex:
        st.session_state["opt_prompt"], st.session_state["opt_category"] = ex
        _reset_results()


def _spec() -> PromptSpec:
    s = st.session_state
    return PromptSpec(prompt=s["opt_prompt"].strip(), category=s["opt_category"], output_format=s["opt_format"],
                      audience=s["opt_audience"], complexity=s["opt_complexity"], tone=s["opt_tone"],
                      max_length=int(s["opt_maxlen"]), constraints=s["opt_constraints"].strip())


def _diff(a: str, b: str) -> str:
    return "\n".join(difflib.unified_diff(a.splitlines(), b.splitlines(), "previous", "new", lineterm="", n=1)) or "(no change)"


def render(db: Database, cfg: AppConfig) -> None:
    _init_state()
    hero("Prompt Optimizer", "Analyze your prompt, generate optimized versions with 8 techniques, run them on the LLM and get a recommendation.")
    demo_banner(cfg)
    step = 0 + bool(st.session_state.get("opt_analysis")) + 5 * bool(st.session_state.get("opt_session"))
    workflow_steps(min(step, 6))

    # ------------------------------------------------------------- 1. Input
    st.subheader("1 · Your prompt")
    st.selectbox("Load an example prompt", list(EXAMPLES.keys()), key="opt_example", on_change=_load_example)
    st.text_area("Original prompt", key="opt_prompt", height=120, placeholder="e.g. Explain recursion")
    c = st.columns(4)
    c[0].selectbox("Task category", TASK_CATEGORIES, key="opt_category")
    c[1].selectbox("Desired output format", OUTPUT_FORMATS, key="opt_format")
    c[2].selectbox("Target audience", AUDIENCES, key="opt_audience")
    c[3].selectbox("Complexity", COMPLEXITY_LEVELS, key="opt_complexity")
    c = st.columns([1, 1, 2])
    c[0].selectbox("Tone", TONES, key="opt_tone")
    c[1].number_input("Max response length (words, 0 = no limit)", min_value=0, max_value=3000, step=50, key="opt_maxlen")
    c[2].text_input("Optional constraints (separate with ;)", key="opt_constraints",
                    placeholder="e.g. include an example; avoid jargon")

    if st.button("🔍 Analyze prompt", type="primary"):
        try:
            spec = _spec()
            spec.validate()
            st.session_state["opt_analysis"] = analyze_prompt(spec.prompt, spec.category)
            st.session_state.pop("opt_session", None)
        except ValueError as e:
            st.warning(str(e))

    analysis = st.session_state.get("opt_analysis")
    if not analysis:
        st.info("Enter a prompt and click **Analyze prompt** to start.")
        return

    # ------------------------------------------------------------- 2. Analysis
    st.subheader("2 · Prompt analysis")
    c = st.columns(4)
    with c[0]:
        card("Prompt quality", f"{analysis.quality_score:.0f}/100", analysis.quality_band)
    with c[1]:
        card("Ambiguity", f"{analysis.ambiguity_score:.0f}/100", "lower is better")
    with c[2]:
        card("Specificity", f"{analysis.specificity_score:.0f}/100", "higher is better")
    with c[3]:
        card("Detected task", analysis.detected_category, f"{analysis.word_count} words")
    a, b = st.columns([1.2, 1])
    with a:
        st.markdown("**Explainable scoring breakdown**")
        show_df(pd.DataFrame([{"Check": ch.name, "Points": f"{ch.points:g}/{ch.max_points:g}", "Explanation": ch.explanation}
                              for ch in analysis.checks]))
    with b:
        st.markdown(f"**Intent:** {analysis.intent}")
        st.markdown(f"**Expected output:** {analysis.expected_output}")
        st.markdown("**Clear instructions:** " + ("✅ yes" if analysis.has_clear_instruction else "❌ no"))
        st.markdown("**Audience:** " + (analysis.detected_audience or "not specified"))
        st.markdown("**Constraints:** " + (", ".join(analysis.detected_constraints) or "none"))
        if analysis.missing_context:
            st.markdown("**Weaknesses / missing context:**")
            for m in analysis.missing_context:
                st.markdown(f"- {m}")

    # ------------------------------------------------------------- 3. Optimize
    st.subheader("3 · Optimize & run")
    mode = st.radio("Techniques to generate", ["All techniques", f"Default only ({TECHNIQUE_LABELS[cfg.default_technique]})",
                                               "Choose…"], horizontal=True, key="opt_tech_mode")
    if mode == "All techniques":
        techs = list(TECHNIQUES.keys())
    elif mode.startswith("Default"):
        techs = [cfg.default_technique]
    else:
        techs = st.multiselect("Prompting techniques", list(TECHNIQUES.keys()), default=list(TECHNIQUES.keys()),
                               format_func=lambda t: TECHNIQUE_LABELS[t], key="opt_techs")
    use_llm_refine = st.checkbox("Use the LLM to rewrite prompts in Automatic Refinement (falls back to rules)",
                                 value=False, disabled=cfg.is_demo, key="opt_llm_refine")
    b1, b2, _ = st.columns([1, 1.3, 2])
    if b1.button("👁️ Preview optimized prompts"):
        try:
            st.session_state["opt_preview"] = generate_optimized_prompts(_spec(), techs or None, cfg.max_iterations)
        except ValueError as e:
            st.warning(str(e))
    run = b2.button(f"🚀 Optimize, generate & evaluate ({len(techs) + 1} LLM runs)", type="primary", disabled=not techs)

    if st.session_state.get("opt_preview") and not st.session_state.get("opt_session"):
        for t, o in st.session_state["opt_preview"].items():
            with st.expander(f"{TECHNIQUE_LABELS[t]} — prompt quality {o.prompt_quality:.0f}"):
                st.caption(o.rationale)
                st.code(o.prompt, language="markdown")

    if run:
        if not cfg.has_api_key():
            st.error("No API key configured for the selected provider. Add one in Settings or switch to Demo mode.")
        else:
            bar = st.progress(0.0, text="Starting…")
            try:
                session = run_optimization_session(
                    _spec(), techs, cfg, db, progress=lambda d, t, m: bar.progress(min(d / max(t, 1), 1.0), text=m),
                    use_llm_refine=use_llm_refine)
                st.session_state["opt_session"] = session
                st.session_state.pop("opt_rerun", None)
                st.session_state.pop("opt_iter", None)
            except ValueError as e:
                st.warning(str(e))
            bar.empty()

    session = st.session_state.get("opt_session")
    if not session:
        return
    _render_results(db, cfg, session)


def _render_results(db: Database, cfg: AppConfig, session: dict) -> None:
    cands = session["candidates"]
    errors = [c for c in cands if c["error"]]
    if session.get("storage_error"):
        st.warning(f"Results could not be saved to the database: {session['storage_error']}")
    if errors:
        st.error(f"{len(errors)} run(s) failed: {errors[0]['error']}")
    rec = session["recommendation"]
    if not rec:
        empty_state("⚠️", "No successful runs", "Check the error above and your Settings, then try again.")
        return

    # ------------------------------------------------------------- 4. Results
    st.subheader("4 · Results & recommendation")
    if session["is_demo"]:
        st.caption("🧪 Demo-mode results: simulated responses scored by the rule-based evaluator.")
    best = rec["best"]
    c = st.columns(4)
    with c[0]:
        card("Recommended", best["label"], f"score {best['overall']:.1f}", best=True)
    with c[1]:
        base = rec["baseline"]
        card("Original prompt", f"{base['overall']:.1f}" if base else "–", "baseline score")
    with c[2]:
        imp = rec["improvement_pct"]
        card("Improvement", f"{imp:+.1f}%" if imp is not None else "–", "vs original")
    with c[3]:
        card("Evaluator", (best.get("eval_method") or "").split(" (")[0], cfg.model if not cfg.is_demo else "demo")
    show_chart(charts.candidates_bar(cands))
    st.markdown(rec["explanation"])

    judge_errs = {c["evaluation"].judge_error for c in cands if c.get("evaluation") and c["evaluation"].judge_error}
    if judge_errs:
        st.info(next(iter(judge_errs)))

    rows = []
    for c in cands:
        rows.append({"Technique": c["label"] + (" ⭐" if c is best else ""), "Overall": c["overall"],
                     **{METRIC_LABELS[m]: (c["scores"] or {}).get(m) for m in METRICS},
                     "Time (s)": c["latency"], "Tokens": c["total_tokens"], "Error": c["error"] or ""})
    show_df(pd.DataFrame(rows))
    estimate_note()

    st.markdown("**Prompts and responses**")
    for c in sorted([x for x in cands if not x["error"]], key=lambda x: -x["overall"]):
        mark = "⭐ " if c is best else ""
        with st.expander(f"{mark}{c['label']} — {c['overall']:.1f}"):
            p, r = st.columns(2)
            p.markdown("**Prompt**")
            p.code(c["prompt"], language="markdown")
            r.markdown("**Response**")
            r.markdown(c["response"])
            ev = c["evaluation"]
            st.markdown(badge(ev.method, "info") + badge(f"overall {ev.overall:.1f}", score_kind(ev.overall)), unsafe_allow_html=True)
            show_df(pd.DataFrame(metric_table(ev)))
            if ev.checks:
                st.caption("Instruction checks: " + " · ".join(("✅ " if ch["passed"] else "❌ ") + ch["check"] for ch in ev.checks))
    if st.button("⚖️ Open detailed comparison"):
        navigate("⚖️ Prompt Comparison")

    # ------------------------------------------------------------- 5. Edit & re-run
    st.subheader("5 · Edit the recommended prompt and re-run")
    spec = PromptSpec(**session["spec"])
    edited = st.text_area("Recommended prompt (editable)", value=best["prompt"], height=220, key=f"opt_edit_{session['created_at']}")
    if st.button("🔁 Re-run edited prompt"):
        if not edited.strip():
            st.warning("The prompt is empty.")
        else:
            with st.spinner("Running edited prompt…"):
                st.session_state["opt_rerun"] = rerun_prompt(edited, spec, cfg, db, session)
    rr = st.session_state.get("opt_rerun")
    if rr:
        if rr["error"]:
            st.error(rr["error"])
        else:
            delta = rr["overall"] - best["overall"]
            st.markdown(f"Edited prompt score: **{rr['overall']:.1f}** ({delta:+.1f} vs recommended {best['overall']:.1f})")
            with st.expander("Edited prompt response", expanded=True):
                st.markdown(rr["response"])
                show_df(pd.DataFrame(metric_table(rr["evaluation"])))

    # ------------------------------------------------------------- 6. Iterative optimisation
    st.subheader(f"6 · Iterative optimization (max {cfg.max_iterations} iterations)")
    st.caption("Each iteration runs the prompt, evaluates the response, then refines the prompt to fix the two weakest metrics.")
    start_from = st.radio("Start from", ["Original prompt", "Recommended prompt"], horizontal=True, key="opt_iter_start")
    if st.button("🔄 Run iterative optimization"):
        start = spec.prompt if start_from == "Original prompt" else best["prompt"]
        bar = st.progress(0.0, text="Iterating…")
        st.session_state["opt_iter"] = iterative_optimize(
            spec, cfg, start_prompt=start, db=db, progress=lambda d, t, m: bar.progress(min(d / max(t, 1), 1.0), text=m),
            use_llm_refine=not cfg.is_demo)
        bar.empty()
    it = st.session_state.get("opt_iter")
    if it:
        hist = [h for h in it["history"] if not h["error"]]
        if any(h["error"] for h in it["history"]):
            st.error(next(h["error"] for h in it["history"] if h["error"]))
        if hist:
            df = pd.DataFrame([{"prompt_id": "this prompt", "iteration": h["iteration"], "response_score": h["overall"],
                                "prompt_quality": h["prompt_quality"]} for h in hist])
            show_chart(charts.iteration_line(df, title="Response score per iteration"))
            prev = None
            for h in hist:
                with st.expander(f"Iteration {h['iteration']} — score {h['overall']:.1f}" + (" (best)" if h is it["best"] else "")):
                    if prev is not None:
                        st.markdown("**Changes from previous iteration**")
                        st.code(_diff(prev["prompt"], h["prompt"]), language="diff")
                    else:
                        st.code(h["prompt"], language="markdown")
                    if h.get("next_changes"):
                        st.caption("Next step targets: " + "; ".join(h["next_changes"]))
                    st.markdown("**Response**")
                    st.markdown(h["response"])
                prev = h

    # ------------------------------------------------------------- 7. Save
    st.subheader("7 · Save to Prompt Library")
    options = {f"Recommended ({best['label']})": (best["prompt"], best["technique"], best["overall"])}
    if rr and not rr["error"]:
        options["Edited prompt"] = (edited, "edited", rr["overall"])
    if it and it.get("best"):
        options[f"Best iterative prompt (iteration {it['best']['iteration']})"] = (it["best"]["prompt"], "auto_refine", it["best"]["overall"])
    choice = st.selectbox("Prompt to save", list(options.keys()), key="opt_save_choice")
    title = st.text_input("Title", value=spec.prompt[:60], key="opt_save_title")
    if st.button("💾 Save prompt"):
        text, tech, score = options[choice]
        try:
            db.save_prompt(title, text, tech, spec.category, score=None if session["is_demo"] else score,
                           notes=("Demo-mode score not stored. " if session["is_demo"] else f"Estimated score {score:.1f} ({cfg.model}). ")
                                 + f"Original prompt: {spec.prompt[:200]}")
            st.success("Saved to the Prompt Library.")
        except DatabaseError as e:
            st.error(str(e))
