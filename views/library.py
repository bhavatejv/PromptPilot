"""Prompt Library page: save, edit, delete, search, filter, sort, copy and reuse prompts."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import AppConfig, TASK_CATEGORIES, TECHNIQUE_LABELS
from database.db import Database, DatabaseError
from ui.components import hero, empty_state, navigate, badge, score_kind

SORTS = {"Newest": "newest", "Oldest": "oldest", "Score (high → low)": "score_desc", "Score (low → high)": "score_asc", "Title": "title"}


def render(db: Database, cfg: AppConfig) -> None:
    hero("Prompt Library", "Your saved prompts. Click the copy icon on any prompt, or reuse it in the optimizer.")

    with st.expander("➕ Add a prompt"):
        with st.form("lib_add", clear_on_submit=True):
            title = st.text_input("Title")
            prompt = st.text_area("Prompt", height=140)
            c = st.columns(2)
            cat = c[0].selectbox("Category", TASK_CATEGORIES)
            tech = c[1].selectbox("Technique", list(TECHNIQUE_LABELS.keys()), format_func=TECHNIQUE_LABELS.get)
            notes = st.text_input("Notes")
            if st.form_submit_button("Save"):
                try:
                    db.save_prompt(title, prompt, tech, cat, None, notes)
                    st.success("Saved.")
                except DatabaseError as e:
                    st.error(str(e))

    f = st.columns([2, 1, 1, 1])
    search = f[0].text_input("🔎 Search", placeholder="title, prompt text or notes")
    cat = f[1].selectbox("Category", ["All"] + TASK_CATEGORIES)
    tech = f[2].selectbox("Technique", ["All"] + list(TECHNIQUE_LABELS.keys()),
                          format_func=lambda t: "All" if t == "All" else TECHNIQUE_LABELS[t])
    sort = f[3].selectbox("Sort by", list(SORTS.keys()))
    items = db.list_saved_prompts(search, None if cat == "All" else cat, None if tech == "All" else tech, SORTS[sort])
    st.caption(f"{len(items)} prompt(s)")
    if items.empty:
        empty_state("📚", "No prompts found", "Save prompts from the optimizer or add one above.")
        return

    for r in items.itertuples():
        score = None if pd.isna(r.score) else float(r.score)
        head = f"{r.title}  ·  {TECHNIQUE_LABELS.get(r.technique, r.technique)}  ·  {r.category}" + (f"  ·  {score:.1f}" if score is not None else "")
        with st.expander(head):
            st.markdown(badge(r.category, "info") + badge(TECHNIQUE_LABELS.get(r.technique, r.technique), "info")
                        + badge(f"score {score:.1f}" if score is not None else "not evaluated", score_kind(score)),
                        unsafe_allow_html=True)
            st.code(r.prompt, language="markdown")  # st.code has a built-in copy button
            if r.notes:
                st.caption(r.notes)
            c = st.columns([1, 1, 1, 3])
            if c[0].button("♻️ Reuse", key=f"reuse_{r.id}"):
                st.session_state["reuse_prompt"] = {"prompt": r.prompt, "category": r.category}
                navigate("✨ Prompt Optimizer")
            if c[1].button("✏️ Edit", key=f"edit_{r.id}"):
                st.session_state["lib_editing"] = r.id
            with c[2].popover("🗑️ Delete"):
                if st.button("Confirm delete", key=f"del_{r.id}", type="primary"):
                    db.delete_saved_prompt(r.id)
                    st.rerun()
            if st.session_state.get("lib_editing") == r.id:
                with st.form(f"edit_form_{r.id}"):
                    nt = st.text_input("Title", r.title)
                    np_ = st.text_area("Prompt", r.prompt, height=160)
                    e = st.columns(2)
                    nc = e[0].selectbox("Category", TASK_CATEGORIES, index=TASK_CATEGORIES.index(r.category) if r.category in TASK_CATEGORIES else 0)
                    keys = list(TECHNIQUE_LABELS.keys())
                    ntech = e[1].selectbox("Technique", keys, index=keys.index(r.technique) if r.technique in keys else 0,
                                           format_func=TECHNIQUE_LABELS.get)
                    nn = st.text_input("Notes", r.notes or "")
                    s1, s2 = st.columns(2)
                    if s1.form_submit_button("Save changes"):
                        try:
                            # Editing the text invalidates the stored score
                            fields = dict(title=nt, prompt=np_, category=nc, technique=ntech, notes=nn)
                            if np_.strip() != r.prompt.strip():
                                fields["score"] = None
                            db.update_saved_prompt(r.id, **fields)
                            st.session_state.pop("lib_editing", None)
                            st.rerun()
                        except DatabaseError as ex:
                            st.error(str(ex))
                    if s2.form_submit_button("Cancel"):
                        st.session_state.pop("lib_editing", None)
                        st.rerun()
