"""Settings page. Changes apply to this browser session; persistent defaults belong in the .env file."""
from __future__ import annotations

from dataclasses import replace

import streamlit as st

from config.settings import (AppConfig, PROVIDERS, PROVIDER_LABELS, SUGGESTED_MODELS, EVALUATOR_MODES, METRICS,
                             METRIC_LABELS, DEFAULT_WEIGHTS, TECHNIQUES, TECHNIQUE_LABELS, normalize_weights, mask_secret,
                             MAX_ITERATIONS_LIMIT)
from core.llm_service import LLMService, LLMError
from database.db import Database
from ui.components import hero, show_df

CUSTOM = "Custom…"


def render(db: Database, cfg: AppConfig) -> None:
    hero("Settings", "Configure the AI provider, model, generation parameters and evaluation weights.")

    st.subheader("AI provider")
    provider = st.selectbox("Provider", PROVIDERS, index=PROVIDERS.index(cfg.provider), format_func=PROVIDER_LABELS.get,
                            key="set_provider")
    models = list(SUGGESTED_MODELS[provider]) + st.session_state.get(f"fetched_models_{provider}", [])
    models = list(dict.fromkeys(models)) + [CUSTOM]
    current = cfg.model if provider == cfg.provider else models[0]
    idx = models.index(current) if current in models else len(models) - 1
    m1, m2 = st.columns([2, 1])
    model_choice = m1.selectbox("Model", models, index=idx, key=f"set_model_{provider}")
    custom_model = m1.text_input("Custom model name", value=current if model_choice == CUSTOM else "",
                                 disabled=model_choice != CUSTOM, key=f"set_custom_{provider}")
    model = custom_model.strip() if model_choice == CUSTOM else model_choice

    key_input = ""
    if provider in ("gemini", "openai"):
        env_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        probe = replace(cfg, provider=provider, api_key=cfg.api_key if provider == cfg.provider else "")
        source = "session" if probe.api_key else ("environment (.env)" if probe.resolved_api_key() else "not set")
        st.caption(f"API key source: **{source}** — {mask_secret(probe.resolved_api_key())}. "
                   f"Keys are kept in memory for this session only and are never stored in the database, logs or exports.")
        key_input = st.text_input(f"API key (leave blank to use {env_name} from .env)", type="password", key=f"set_key_{provider}")
        clear_key = st.checkbox("Forget the session API key", value=False, key="set_clear_key")
    else:
        clear_key = False
        if provider == "ollama":
            st.caption(f"Ollama URL: `{cfg.ollama_url}` (change OLLAMA_BASE_URL in .env). Install a model with `ollama pull llama3.2`.")
        else:
            st.caption("Demo mode needs no key. Responses are simulated and clearly labelled — never real LLM output.")

    st.subheader("Generation")
    g = st.columns(3)
    temperature = g[0].slider("Temperature", 0.0, 1.5, float(cfg.temperature), 0.05,
                              help="Higher = more random. Some newer models ignore/reject temperature; PromptPilot retries without it.")
    max_tokens = g[1].number_input("Max output tokens", 64, 16384, int(cfg.max_tokens), 64)
    max_iter = g[2].slider("Max optimization iterations", 1, MAX_ITERATIONS_LIMIT, int(cfg.max_iterations))
    delay = st.slider("Delay between API calls (seconds)", 0.0, 15.0, float(cfg.request_delay), 0.5,
                      help="Free Gemini tiers allow only a few requests per minute. 6-7 s keeps you at about 10 calls/min "
                           "or fewer. Use 0 for paid tiers or Ollama.")
    default_tech = st.selectbox("Default prompting technique", list(TECHNIQUES.keys()),
                                index=list(TECHNIQUES.keys()).index(cfg.default_technique), format_func=TECHNIQUE_LABELS.get)

    st.subheader("Evaluation")
    e = st.columns(3)
    modes = list(EVALUATOR_MODES.keys())
    ev_mode = e[0].selectbox("Evaluator", modes, index=modes.index(cfg.evaluator_mode), format_func=EVALUATOR_MODES.get)
    blend = e[1].slider("LLM-judge share in hybrid mode", 0.0, 1.0, float(cfg.llm_judge_blend), 0.05)
    judge_model = e[2].text_input("Judge model (blank = same as generator)", value=cfg.judge_model,
                                  help="Using a different model as judge reduces self-preference bias.")
    st.markdown("**Metric weights** (automatically normalised to 100%)")
    wcols = st.columns(len(METRICS))
    raw = {m: wcols[i].number_input(METRIC_LABELS[m], 0.0, 1.0, float(cfg.weights.get(m, DEFAULT_WEIGHTS[m])), 0.05,
                                    key=f"w_{m}") for i, m in enumerate(METRICS)}
    norm = normalize_weights(raw)
    st.caption("Normalised: " + " · ".join(f"{METRIC_LABELS[m]} {v:.0%}" for m, v in norm.items()))

    b = st.columns([1, 1, 1, 2])
    new_cfg = replace(cfg, provider=provider, model=model or SUGGESTED_MODELS[provider][0],
                      api_key="" if clear_key else (key_input.strip() or (cfg.api_key if provider == cfg.provider else "")),
                      temperature=float(temperature), max_tokens=int(max_tokens), request_delay=float(delay), max_iterations=int(max_iter),
                      default_technique=default_tech, evaluator_mode=ev_mode, llm_judge_blend=float(blend),
                      judge_model=judge_model.strip(), weights=norm)
    if b[0].button("💾 Apply settings", type="primary"):
        if provider != "demo" and not model:
            st.error("Enter a model name.")
        else:
            st.session_state["config"] = new_cfg
            st.success("Settings applied for this session.")
            st.rerun()
    if b[1].button("🔌 Test connection"):
        with st.spinner("Contacting provider…"):
            ok, msg = LLMService(new_cfg).test_connection()
        (st.success if ok else st.error)(msg)
    if b[2].button("📃 Fetch my models", disabled=provider == "demo"):
        try:
            with st.spinner("Listing models…"):
                found = LLMService(new_cfg).list_models()
            st.session_state[f"fetched_models_{provider}"] = found[:100]
            st.success(f"Found {len(found)} model(s). They are now in the Model list.")
            st.rerun()
        except LLMError as ex:
            st.error(ex.user_message)
    if b[3].button("↩️ Reset weights to defaults"):
        st.session_state["config"] = replace(cfg, weights=dict(DEFAULT_WEIGHTS))
        for m in METRICS:
            st.session_state.pop(f"w_{m}", None)
        st.rerun()

    st.divider()
    st.subheader("Current session configuration")
    show_df(_cfg_rows(cfg))
    with st.expander("Persistent configuration with .env"):
        st.markdown("Copy `.env.example` to `.env` in the project folder and fill in your values:")
        st.code("GEMINI_API_KEY=your-key-here\nGEMINI_MODEL=gemini-3.5-flash\nPROMPTPILOT_PROVIDER=gemini\n"
                "PROMPTPILOT_TEMPERATURE=0.7\nPROMPTPILOT_MAX_TOKENS=2048", language="bash")
        st.markdown("Theme: open the **⋮** menu (top-right) → **Settings** → choose **Light**, **Dark** or **System**.")


def _cfg_rows(cfg: AppConfig):
    import pandas as pd
    d = cfg.public_dict()
    d["weights"] = ", ".join(f"{k}={v:.2f}" for k, v in d["weights"].items())
    return pd.DataFrame([{"Setting": k, "Value": str(v)} for k, v in d.items()])
