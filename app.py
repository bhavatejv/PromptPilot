"""
PromptPilot — An Intelligent Prompt Engineering and Optimization System Using LLMs.

Run with:   streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="PromptPilot", page_icon="🧭", layout="wide", initial_sidebar_state="expanded")

from config.settings import AppConfig, DEFAULT_DB_PATH  # noqa: E402
from core.dataset_loader import load_sample_dataset, to_items  # noqa: E402
from database.db import Database, DatabaseError  # noqa: E402
from ui.styles import CSS  # noqa: E402
from ui.components import provider_chip  # noqa: E402
from views import dashboard, optimizer, comparison, experiments, datasets, analytics, library, settings, about  # noqa: E402

PAGES = {
    "🏠 Home Dashboard": dashboard,
    "✨ Prompt Optimizer": optimizer,
    "⚖️ Prompt Comparison": comparison,
    "🧪 Experiments": experiments,
    "🗂️ Dataset Management": datasets,
    "📊 Analytics": analytics,
    "📚 Prompt Library": library,
    "⚙️ Settings": settings,
    "ℹ️ About Project": about,
}


@st.cache_resource(show_spinner=False)
def get_db(path: str) -> Database:
    db = Database(path)
    try:
        db.seed_samples(to_items(load_sample_dataset()))
    except Exception as e:  # seeding is optional
        st.session_state["seed_error"] = str(e)
    return db


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if "config" not in st.session_state:
        st.session_state["config"] = AppConfig()
    cfg: AppConfig = st.session_state["config"]

    try:
        db = get_db(str(DEFAULT_DB_PATH))
    except DatabaseError as e:
        st.error(f"Database error: {e}")
        st.stop()

    # Programmatic navigation requested by a page on the previous run
    if "nav_target" in st.session_state:
        st.session_state["nav"] = st.session_state.pop("nav_target")

    with st.sidebar:
        st.markdown('<div class="pp-brand">🧭 Prompt<span>Pilot</span></div>', unsafe_allow_html=True)
        st.caption("Intelligent prompt engineering & optimization")
        page = st.radio("Navigation", list(PAGES.keys()), key="nav", label_visibility="collapsed")
        st.divider()
        st.markdown(provider_chip(cfg), unsafe_allow_html=True)
        st.caption(f"Evaluator: {cfg.evaluator_mode} · Temp {cfg.temperature} · Max tokens {cfg.max_tokens}")
        st.caption("Theme: use ⋮ menu → Settings → Light/Dark.")

    try:
        PAGES[page].render(db, cfg)
    except DatabaseError as e:
        st.error(f"Database error: {e}")
    except Exception as e:  # last-resort guard so one page never crashes the app
        st.error("Something went wrong on this page. The error has been logged.")
        with st.expander("Technical details"):
            st.exception(e)


if __name__ == "__main__":  # Streamlit executes the script as __main__
    main()
