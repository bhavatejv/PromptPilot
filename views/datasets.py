"""Dataset Management page."""
from __future__ import annotations

import streamlit as st

from config.settings import AppConfig, MAX_UPLOAD_ROWS
from core.dataset_loader import load_csv, to_items, template_csv, DatasetError, REQUIRED_COLUMNS
from database.db import Database, DatabaseError
from ui.components import hero, show_df, empty_state
from utils.export import df_to_csv_bytes


def render(db: Database, cfg: AppConfig) -> None:
    hero("Dataset Management", "Manage the prompt datasets used in research experiments. Upload your own CSV or use the built-in set.")
    tab_view, tab_upload = st.tabs(["📋 Datasets", "⬆️ Upload CSV"])

    with tab_view:
        ds = db.list_datasets()
        if ds.empty:
            empty_state("🗂️", "No datasets", "Upload a CSV in the next tab.")
        else:
            show_df(ds)
            names = {f"#{r.id} · {r.dataset_name}": int(r.id) for r in ds.itertuples()}
            label = st.selectbox("Inspect dataset", list(names.keys()))
            ds_id = names[label]
            items = db.get_dataset_items(ds_id)
            c = st.columns(3)
            c[0].metric("Prompts", len(items))
            c[1].metric("Categories", items["category"].nunique())
            c[2].metric("With reference answer", int(items["expected_output_or_reference"].notna().sum()))
            st.bar_chart(items["category"].value_counts())
            show_df(items)
            b = st.columns(3)
            b[0].download_button("⬇️ Download CSV", df_to_csv_bytes(items), file_name=f"dataset_{ds_id}.csv", mime="text/csv")
            with b[1].popover("🗑️ Delete dataset"):
                st.write("Delete this dataset? Experiments that used it are kept.")
                if st.button("Yes, delete dataset", type="primary"):
                    db.delete_dataset(ds_id)
                    st.rerun()

    with tab_upload:
        st.markdown(f"Required columns: `{', '.join(REQUIRED_COLUMNS)}` · optional: `expected_output_or_reference` · "
                    f"max {MAX_UPLOAD_ROWS} rows, 2 MB.")
        st.download_button("⬇️ Download CSV template", template_csv(), file_name="promptpilot_template.csv", mime="text/csv")
        up = st.file_uploader("CSV file", type=["csv"])
        if up is not None:
            try:
                df, warnings = load_csv(up.getvalue())
            except DatasetError as e:
                st.error(f"Could not load the file: {e}")
                return
            for w in warnings:
                st.warning(w)
            st.success(f"Valid dataset: {len(df)} rows, {df['category'].nunique()} categories.")
            show_df(df.head(50))
            name = st.text_input("Dataset name", value=up.name.rsplit(".", 1)[0])
            if st.button("💾 Save dataset", type="primary"):
                try:
                    new_id = db.create_dataset(name.strip() or up.name, "upload", to_items(df))
                    st.success(f"Saved as dataset #{new_id}. You can now use it on the Experiments page.")
                except DatabaseError as e:
                    st.error(str(e))
