"""
Dataset loading and validation for the Research Experiment module.

Required CSV columns: task_id, category, original_prompt
Optional column:      expected_output_or_reference
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import List, Tuple, Union

import pandas as pd

from config.settings import TASK_CATEGORIES, MAX_UPLOAD_ROWS, MAX_UPLOAD_BYTES, MAX_PROMPT_CHARS, SAMPLE_DATASET_PATH

REQUIRED_COLUMNS = ["task_id", "category", "original_prompt"]
OPTIONAL_COLUMNS = ["expected_output_or_reference"]


class DatasetError(Exception):
    """Raised when a dataset cannot be used; message is user-facing."""


def normalize_category(value: str) -> str:
    v = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    aliases = {"qa": "Question Answering", "question answering": "Question Answering", "creative": "Creative Writing",
               "summary": "Summarization", "summarisation": "Summarization", "code": "Coding",
               "programming": "Coding", "math": "Reasoning", "writing": "Professional Writing"}
    for c in TASK_CATEGORIES:
        if v == c.lower():
            return c
    return aliases.get(v, "General")


def validate_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Clean and validate. Returns (clean_df, warnings). Raises DatasetError if unusable."""
    warnings: List[str] = []
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(f"Missing required column(s): {', '.join(missing)}. Required: {', '.join(REQUIRED_COLUMNS)}.")
    if "expected_output_or_reference" not in df.columns:
        df["expected_output_or_reference"] = None
    df = df[REQUIRED_COLUMNS + OPTIONAL_COLUMNS]

    before = len(df)
    df["original_prompt"] = df["original_prompt"].astype("string").str.strip()
    df = df[df["original_prompt"].notna() & (df["original_prompt"] != "")]
    if len(df) < before:
        warnings.append(f"Removed {before - len(df)} row(s) with an empty prompt.")
    if df.empty:
        raise DatasetError("The dataset has no usable rows.")
    if len(df) > MAX_UPLOAD_ROWS:
        raise DatasetError(f"Too many rows ({len(df)}). The maximum is {MAX_UPLOAD_ROWS}.")

    too_long = df["original_prompt"].str.len() > MAX_PROMPT_CHARS
    if too_long.any():
        warnings.append(f"Truncated {int(too_long.sum())} prompt(s) longer than {MAX_PROMPT_CHARS} characters.")
        df.loc[too_long, "original_prompt"] = df.loc[too_long, "original_prompt"].str[:MAX_PROMPT_CHARS]

    df["task_id"] = df["task_id"].astype("string").fillna("").str.strip()
    blank_ids = df["task_id"] == ""
    if blank_ids.any():
        df.loc[blank_ids, "task_id"] = [f"auto_{i}" for i in range(int(blank_ids.sum()))]
        warnings.append(f"Generated IDs for {int(blank_ids.sum())} row(s) without task_id.")
    dups = df["task_id"].duplicated(keep=False)
    if dups.any():
        df["task_id"] = df["task_id"] + df.groupby("task_id").cumcount().map(lambda n: "" if n == 0 else f"_{n}")
        warnings.append("Duplicate task_id values were made unique by adding a suffix.")

    raw_cats = df["category"].astype("string").fillna("")
    df["category"] = raw_cats.map(normalize_category)
    unknown = sorted(set(raw_cats[(df["category"] == "General") & (raw_cats.str.lower() != "general")]))
    if unknown:
        warnings.append(f"Unknown categories mapped to 'General': {', '.join(map(str, unknown[:8]))}.")

    df = df.astype(object)
    df["expected_output_or_reference"] = [
        v.strip() if isinstance(v, str) and v.strip() else None for v in df["expected_output_or_reference"]]
    return df.reset_index(drop=True), warnings


def load_csv(source: Union[str, Path, bytes, io.BytesIO]) -> Tuple[pd.DataFrame, List[str]]:
    """Load a CSV from a path or uploaded bytes, with size/encoding/parse checks."""
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise DatasetError(f"File not found: {path}")
            raw = path.read_bytes()
        elif isinstance(source, bytes):
            raw = source
        else:
            raw = source.read()
    except OSError as e:
        raise DatasetError(f"Could not read file: {e}") from e
    if not raw:
        raise DatasetError("The file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise DatasetError(f"File too large ({len(raw) / 1e6:.1f} MB). Maximum is {MAX_UPLOAD_BYTES / 1e6:.0f} MB.")
    for enc in ("utf-8-sig", "cp1252", "latin-1"):  # Excel on Windows often saves cp1252
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover
        raise DatasetError("Could not decode the file. Save it as UTF-8 CSV.")
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""])
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise DatasetError(f"CSV parsing failed: {e}") from e
    return validate_dataframe(df)


def load_sample_dataset() -> pd.DataFrame:
    df, _ = load_csv(SAMPLE_DATASET_PATH)
    return df


def to_items(df: pd.DataFrame) -> List[dict]:
    return df.to_dict(orient="records")


def template_csv() -> str:
    return ("task_id,category,original_prompt,expected_output_or_reference\n"
            "T001,Education,Explain photosynthesis,\"Plants convert light, water and CO2 into glucose and oxygen.\"\n"
            "T002,Coding,Write a function to reverse a string,\n")
