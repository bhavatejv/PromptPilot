"""Export helpers (CSV / JSON / Markdown tables). API keys are never part of exported data."""
from __future__ import annotations

import json
import math
from typing import Iterable, Optional

import pandas as pd

from utils.helpers import now_iso, redact


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    # utf-8-sig so the file opens correctly in Excel on Windows
    return df.to_csv(index=False).encode("utf-8-sig")


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def runs_to_json_bytes(df: pd.DataFrame, experiments: Optional[pd.DataFrame] = None) -> bytes:
    payload = {
        "exported_at": now_iso(),
        "generator": "PromptPilot",
        "note": "Scores are automated estimates (rule-based and/or LLM judge), not ground truth. "
                "Rows with is_demo=1 are simulated demo responses and are not valid research evidence.",
        "experiments": [],
        "runs": [{k: _clean(v) for k, v in r.items()} for r in df.to_dict(orient="records")],
    }
    if experiments is not None and not experiments.empty:
        for r in experiments.to_dict(orient="records"):
            r = {k: _clean(v) for k, v in r.items()}
            try:
                r["config"] = json.loads(r.pop("config_json", "{}") or "{}")
            except ValueError:
                r["config"] = {}
            payload["experiments"].append(r)
    text = json.dumps(payload, indent=2, default=str, ensure_ascii=False)
    return redact(text).encode("utf-8")


def markdown_table(df: pd.DataFrame, float_fmt: str = "{:.2f}", max_rows: int = 50) -> str:
    """Render a DataFrame as a GitHub Markdown table without extra dependencies."""
    if df is None or df.empty:
        return "_No data._"
    d = df.head(max_rows)

    def fmt(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "–"
        if isinstance(v, float):
            return float_fmt.format(v)
        return str(v).replace("|", "\\|").replace("\n", " ")

    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in row.values) + " |")
    return "\n".join(lines)


def bullet_list(items: Iterable[str]) -> str:
    return "\n".join(f"- {i}" for i in items)
