"""
Database access layer (SQLite).

A new short-lived connection is opened per operation, which is the safest pattern
with Streamlit's re-run model and works the same on Windows and Linux.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from config.settings import DEFAULT_DB_PATH, METRICS
from database.models import SCHEMA_SQL, SCHEMA_VERSION, SAMPLE_SAVED_PROMPTS, RUN_SCORE_COLUMNS
from utils.helpers import now_iso, get_logger

log = get_logger("promptpilot.db")


class DatabaseError(Exception):
    """Raised for any database failure, with a user-friendly message."""


class Database:
    def __init__(self, path: Path | str = DEFAULT_DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    # -- connection helpers -------------------------------------------------
    @contextmanager
    def connect(self):
        try:
            conn = sqlite3.connect(self.path, timeout=15)
        except sqlite3.Error as e:
            raise DatabaseError(f"Could not open database at {self.path}: {e}") from e
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as e:
            conn.rollback()
            log.error("Database error: %s", e)
            raise DatabaseError(f"Database operation failed: {e}") from e
        finally:
            conn.close()

    def _query_df(self, sql: str, params: Iterable = ()) -> pd.DataFrame:
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=list(params))

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)
            conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def get_meta(self, key: str) -> Optional[str]:
        with self.connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as conn:
            conn.execute("INSERT INTO meta(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                         (key, value))

    def seed_samples(self, sample_items: Optional[List[dict]] = None) -> None:
        """Insert sample library prompts and the built-in dataset once."""
        if self.get_meta("seeded") == "1":
            return
        for title, prompt, technique, category in SAMPLE_SAVED_PROMPTS:
            self.save_prompt(title, prompt, technique, category, score=None, notes="Sample prompt (not yet evaluated).")
        if sample_items:
            try:
                self.create_dataset("Built-in sample dataset", "builtin", sample_items)
            except DatabaseError:
                pass
        self.set_meta("seeded", "1")

    # -- prompts ------------------------------------------------------------
    def add_prompt(self, original_prompt: str, category: str, source: str = "optimizer", task_id: Optional[str] = None) -> int:
        with self.connect() as conn:
            cur = conn.execute("INSERT INTO prompts(original_prompt, task_category, task_id, source, created_at) VALUES (?,?,?,?,?)",
                               (original_prompt, category, task_id, source, now_iso()))
            return int(cur.lastrowid)

    def add_optimized_prompt(self, prompt_id: int, technique: str, optimized_prompt: str, iteration: int = 0,
                             prompt_quality: Optional[float] = None, response_score: Optional[float] = None) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO optimized_prompts(original_prompt_id, technique, optimized_prompt, iteration, prompt_quality, response_score, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (prompt_id, technique, optimized_prompt, iteration, prompt_quality, response_score, now_iso()))
            return int(cur.lastrowid)

    def get_iteration_history(self) -> pd.DataFrame:
        """Rows of the iterative optimiser (technique auto_refine, with response scores)."""
        return self._query_df(
            "SELECT o.original_prompt_id AS prompt_id, p.original_prompt, p.task_category, o.iteration, "
            "o.prompt_quality, o.response_score, o.optimized_prompt, o.created_at "
            "FROM optimized_prompts o JOIN prompts p ON p.id = o.original_prompt_id "
            "WHERE o.technique = 'auto_refine' AND o.response_score IS NOT NULL ORDER BY o.original_prompt_id, o.iteration")

    def count_prompts(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0])

    # -- datasets -----------------------------------------------------------
    def create_dataset(self, name: str, source: str, items: List[dict]) -> int:
        if not items:
            raise DatabaseError("Dataset has no rows.")
        with self.connect() as conn:
            if conn.execute("SELECT 1 FROM experiment_datasets WHERE dataset_name=?", (name,)).fetchone():
                raise DatabaseError(f"A dataset named '{name}' already exists. Choose another name.")
            cur = conn.execute("INSERT INTO experiment_datasets(dataset_name, source, num_items, created_at) VALUES (?,?,?,?)",
                               (name, source, len(items), now_iso()))
            ds_id = int(cur.lastrowid)
            conn.executemany(
                "INSERT INTO dataset_items(dataset_id, task_id, category, original_prompt, reference) VALUES (?,?,?,?,?)",
                [(ds_id, str(i["task_id"]), i["category"], i["original_prompt"], i.get("expected_output_or_reference") or None)
                 for i in items])
            return ds_id

    def list_datasets(self) -> pd.DataFrame:
        return self._query_df("SELECT id, dataset_name, source, num_items, created_at FROM experiment_datasets ORDER BY id")

    def get_dataset_items(self, dataset_id: int) -> pd.DataFrame:
        return self._query_df("SELECT task_id, category, original_prompt, reference AS expected_output_or_reference "
                              "FROM dataset_items WHERE dataset_id=? ORDER BY id", (dataset_id,))

    def delete_dataset(self, dataset_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM experiment_datasets WHERE id=?", (dataset_id,))

    # -- experiments --------------------------------------------------------
    def create_experiment(self, name: str, provider: str, model: str, is_demo: bool, evaluator_mode: str,
                          config: dict, dataset_id: Optional[int] = None, source: str = "experiment") -> int:
        if "api_key" in config:
            raise DatabaseError("Refusing to store a configuration containing an API key.")
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO experiments(name, source, dataset_id, provider, model, is_demo, evaluator_mode, config_json, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (name, source, dataset_id, provider, model, int(is_demo), evaluator_mode, json.dumps(config, default=str), now_iso()))
            return int(cur.lastrowid)

    def finish_experiment(self, exp_id: int, status: str = "completed") -> None:
        with self.connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM experiment_runs WHERE experiment_id=?", (exp_id,)).fetchone()[0]
            conn.execute("UPDATE experiments SET status=?, num_runs=?, finished_at=? WHERE id=?", (status, n, now_iso(), exp_id))

    def list_experiments(self, source: Optional[str] = None) -> pd.DataFrame:
        sql = ("SELECT e.id, e.name, e.source, e.provider, e.model, e.is_demo, e.evaluator_mode, e.status, e.num_runs, "
               "e.created_at, e.finished_at, d.dataset_name, e.config_json FROM experiments e "
               "LEFT JOIN experiment_datasets d ON d.id = e.dataset_id")
        params: list = []
        if source:
            sql += " WHERE e.source=?"
            params.append(source)
        return self._query_df(sql + " ORDER BY e.id DESC", params)

    def delete_experiment(self, exp_id: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM experiments WHERE id=?", (exp_id,))

    # -- runs ---------------------------------------------------------------
    def add_run(self, run: dict) -> int:
        scores: Dict[str, float] = run.get("scores") or {}
        row = {
            "experiment_id": run.get("experiment_id"), "prompt_id": run.get("prompt_id"), "task_id": run.get("task_id"),
            "category": run.get("category"), "technique": run["technique"], "trial": run.get("trial", 1),
            "original_prompt": run["original_prompt"], "optimized_prompt": run["optimized_prompt"],
            "provider": run["provider"], "model": run["model"], "is_demo": int(bool(run.get("is_demo"))),
            "generated_response": run.get("response"),
            **{f"{m}_score": scores.get(m) for m in METRICS},
            "overall_score": run.get("overall"), "eval_method": run.get("eval_method"),
            "execution_time": run.get("latency"), "optimization_time": run.get("optimization_time"),
            "prompt_tokens": run.get("prompt_tokens"), "completion_tokens": run.get("completion_tokens"),
            "token_usage": run.get("total_tokens"), "error": run.get("error"), "created_at": now_iso(),
        }
        cols = ", ".join(row.keys())
        qs = ", ".join("?" for _ in row)
        with self.connect() as conn:
            cur = conn.execute(f"INSERT INTO experiment_runs({cols}) VALUES ({qs})", list(row.values()))
            return int(cur.lastrowid)

    def update_run_scores(self, run_id: int, scores: Dict[str, float], overall: float) -> None:
        sets = ", ".join(f"{m}_score=?" for m in METRICS)
        with self.connect() as conn:
            conn.execute(f"UPDATE experiment_runs SET {sets}, overall_score=? WHERE id=?",
                         [scores.get(m) for m in METRICS] + [overall, run_id])

    def get_runs(self, experiment_ids: Optional[List[int]] = None, include_demo: bool = True,
                 include_errors: bool = False, source: Optional[str] = None) -> pd.DataFrame:
        sql = ("SELECT r.*, e.name AS experiment_name, e.source AS experiment_source, e.evaluator_mode "
               "FROM experiment_runs r LEFT JOIN experiments e ON e.id = r.experiment_id WHERE 1=1")
        params: list = []
        if experiment_ids:
            sql += f" AND r.experiment_id IN ({','.join('?' for _ in experiment_ids)})"
            params += [int(i) for i in experiment_ids]
        if not include_demo:
            sql += " AND r.is_demo = 0"
        if not include_errors:
            sql += " AND r.error IS NULL AND r.overall_score IS NOT NULL"
        if source:
            sql += " AND e.source = ?"
            params.append(source)
        return self._query_df(sql + " ORDER BY r.id", params)

    def count_runs(self) -> int:
        with self.connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM experiment_runs WHERE error IS NULL").fetchone()[0])

    # -- prompt library -------------------------------------------------------
    def save_prompt(self, title: str, prompt: str, technique: str = "original", category: str = "General",
                    score: Optional[float] = None, notes: str = "") -> int:
        if not title.strip() or not prompt.strip():
            raise DatabaseError("Title and prompt cannot be empty.")
        with self.connect() as conn:
            cur = conn.execute("INSERT INTO saved_prompts(title, prompt, technique, category, score, notes, created_at) VALUES (?,?,?,?,?,?,?)",
                               (title.strip(), prompt.strip(), technique, category, score, notes, now_iso()))
            return int(cur.lastrowid)

    def update_saved_prompt(self, pid: int, **fields) -> None:
        allowed = {"title", "prompt", "technique", "category", "score", "notes"}
        fields = {k: v for k, v in fields.items() if k in allowed}
        if not fields:
            return
        if ("title" in fields and not str(fields["title"]).strip()) or ("prompt" in fields and not str(fields["prompt"]).strip()):
            raise DatabaseError("Title and prompt cannot be empty.")
        sets = ", ".join(f"{k}=?" for k in fields) + ", updated_at=?"
        with self.connect() as conn:
            conn.execute(f"UPDATE saved_prompts SET {sets} WHERE id=?", list(fields.values()) + [now_iso(), pid])

    def delete_saved_prompt(self, pid: int) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM saved_prompts WHERE id=?", (pid,))

    def list_saved_prompts(self, search: str = "", category: Optional[str] = None, technique: Optional[str] = None,
                           sort: str = "newest") -> pd.DataFrame:
        sql = "SELECT * FROM saved_prompts WHERE 1=1"
        params: list = []
        if search:
            sql += " AND (title LIKE ? OR prompt LIKE ? OR notes LIKE ?)"
            params += [f"%{search}%"] * 3
        if category:
            sql += " AND category=?"
            params.append(category)
        if technique:
            sql += " AND technique=?"
            params.append(technique)
        order = {"newest": "created_at DESC, id DESC", "oldest": "created_at ASC, id ASC",
                 "score_desc": "score IS NULL, score DESC", "score_asc": "score IS NULL, score ASC",
                 "title": "title COLLATE NOCASE ASC"}.get(sort, "id DESC")
        return self._query_df(f"{sql} ORDER BY {order}", params)

    def summary_counts(self) -> dict:
        with self.connect() as conn:
            q = lambda s: int(conn.execute(s).fetchone()[0])
            return {
                "prompts": q("SELECT COUNT(*) FROM prompts"),
                "experiments": q("SELECT COUNT(*) FROM experiments"),
                "runs": q("SELECT COUNT(*) FROM experiment_runs WHERE error IS NULL"),
                "real_runs": q("SELECT COUNT(*) FROM experiment_runs WHERE error IS NULL AND is_demo=0"),
                "datasets": q("SELECT COUNT(*) FROM experiment_datasets"),
                "saved_prompts": q("SELECT COUNT(*) FROM saved_prompts"),
            }


RUN_EXPORT_COLUMNS = ["id", "experiment_id", "experiment_name", "task_id", "category", "technique", "trial",
                      "original_prompt", "optimized_prompt", "provider", "model", "is_demo", "generated_response",
                      *RUN_SCORE_COLUMNS, "overall_score", "eval_method", "execution_time", "optimization_time",
                      "prompt_tokens", "completion_tokens", "token_usage", "created_at"]
