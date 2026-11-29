"""Tests for dataset loading, experiment execution, analytics/statistics and the report."""
import json

import pandas as pd
import pytest

from config.settings import AppConfig, BASELINE
from core import analytics as A
from core.dataset_loader import load_csv, load_sample_dataset, DatasetError, normalize_category
from core.experiment_engine import (ExperimentConfig, run_experiment, run_optimization_session, select_items,
                                    iterative_optimize, estimate_calls)
from core.llm_service import MissingAPIKeyError
from core.prompt_optimizer import PromptSpec
from core.report_generator import generate_report, AWAITING


# ---------------- datasets -----------------
def test_sample_dataset_has_30_plus_prompts_in_six_categories():
    df = load_sample_dataset()
    assert len(df) >= 30
    assert {"Coding", "Education", "Reasoning", "Summarization", "Creative Writing", "Question Answering"} <= set(df["category"])
    assert df["task_id"].is_unique


def test_csv_validation():
    df, warns = load_csv(b"task_id,category,original_prompt\n1,qa,Who?\n1,coding,Code it\n2,unknown,Hi\n3,coding,\n")
    assert len(df) == 3 and df["task_id"].is_unique
    assert set(df["category"]) == {"Question Answering", "Coding", "General"}
    assert any("empty prompt" in w for w in warns) and any("Duplicate" in w for w in warns)
    assert df["expected_output_or_reference"].isna().all()


@pytest.mark.parametrize("content,msg", [
    (b"", "empty"),
    (b"a,b\n1,2\n", "Missing required column"),
    (b"task_id,category,original_prompt\n1,Coding,\n", "no usable rows"),
])
def test_csv_errors(content, msg):
    with pytest.raises(DatasetError, match=msg):
        load_csv(content)


def test_csv_windows_encoding_and_size(monkeypatch):
    df, _ = load_csv("task_id,category,original_prompt\n1,Education,Explain café culture\n".encode("cp1252"))
    assert "café" in df.loc[0, "original_prompt"]
    import core.dataset_loader as dl
    monkeypatch.setattr(dl, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(DatasetError, match="too large"):
        load_csv(b"task_id,category,original_prompt\n1,Coding,x\n")


def test_normalize_category():
    assert normalize_category("creative writing") == "Creative Writing"
    assert normalize_category("QA") == "Question Answering"
    assert normalize_category("???") == "General"


# ---------------- experiments -----------------
def _items(n_per_cat=3):
    df = load_sample_dataset()
    return df.groupby("category").head(n_per_cat).reset_index(drop=True)


def test_run_experiment_demo_stores_all_runs(db, demo_cfg):
    items = _items(1)
    exp = ExperimentConfig("t", ["zero_shot", "structured"], trials=2)
    res = run_experiment(items, exp, demo_cfg, db)
    assert res["status"] == "completed" and res["errors"] == 0
    assert res["runs"] == len(items) * 3 * 2
    runs = db.get_runs(experiment_ids=[res["experiment_id"]])
    assert len(runs) == res["runs"]
    assert set(runs["technique"]) == {BASELINE, "zero_shot", "structured"}
    assert runs["is_demo"].all() and runs["overall_score"].between(0, 100).all()
    assert (runs["generated_response"].str.startswith("[DEMO RESPONSE")).all()
    # cross-trial consistency was applied: both trials share the same consistency score
    g = runs.groupby(["prompt_id", "technique"])["consistency_score"].nunique()
    assert (g == 1).all()
    exps = db.list_experiments()
    assert exps.loc[0, "status"] == "completed"
    cfg_json = json.loads(exps.loc[0, "config_json"])
    assert "api_key" not in cfg_json and cfg_json["api_key_source"] == "not required"


def test_experiment_category_filter_and_limit():
    items = load_sample_dataset()
    exp = ExperimentConfig("t", ["zero_shot"], categories=["Coding", "Reasoning"], max_prompts=4)
    sel = select_items(items, exp)
    assert len(sel) == 4 and set(sel["category"]) == {"Coding", "Reasoning"}
    assert estimate_calls(4, exp, judge=True) == 4 * 2 * 1 * 2


def test_experiment_validation():
    with pytest.raises(ValueError):
        ExperimentConfig("t", []).validate()
    with pytest.raises(ValueError):
        ExperimentConfig("t", ["zero_shot"], trials=9).validate()


def test_experiment_without_api_key_fails_cleanly(db):
    cfg = AppConfig(provider="gemini", model="gemini-3.5-flash")
    with pytest.raises(MissingAPIKeyError):
        run_experiment(_items(1), ExperimentConfig("t", ["zero_shot"]), cfg, db)


def test_experiment_stops_on_fatal_provider_error(db, monkeypatch):
    """A rejected API key must stop the experiment immediately instead of failing every run."""
    from core import llm_service

    def boom(self, *a, **k):
        raise llm_service.AuthenticationError("401")
    monkeypatch.setattr(llm_service.LLMService, "_gemini", boom)
    cfg = AppConfig(provider="gemini", api_key="bad", evaluator_mode="rule")
    res = run_experiment(_items(1), ExperimentConfig("t", ["zero_shot"]), cfg, db)
    assert res["status"] == "failed" and res["runs"] == 1 and "rejected" in res["message"]


def test_optimizer_session_and_iterations(db, demo_cfg, spec):
    s = run_optimization_session(spec, ["zero_shot", "structured", "auto_refine"], demo_cfg, db)
    assert len(s["candidates"]) == 4 and s["recommendation"]["best"]["overall"] > 0
    assert s["experiment_id"] and len(db.get_runs(experiment_ids=[s["experiment_id"]])) == 4
    it = iterative_optimize(spec, demo_cfg, db=db)
    assert 1 <= len(it["history"]) <= demo_cfg.max_iterations + 1
    assert [h["iteration"] for h in it["history"]] == list(range(len(it["history"])))
    assert not db.get_iteration_history().empty


# ---------------- analytics & statistics -----------------
def _synthetic_runs(gain=10.0, n=12):
    """Deterministic test fixture (only for unit-testing the statistics code)."""
    rows = []
    for i in range(n):
        for tech, shift in ((BASELINE, 0.0), ("structured", gain)):
            base = 60 + (i % 5)
            row = {"experiment_id": 1, "prompt_id": i, "task_id": f"t{i}", "category": "Coding" if i % 2 else "Education",
                   "technique": tech, "trial": 1, "model": "m", "provider": "p", "is_demo": 0, "eval_method": "rule",
                   "overall_score": base + shift + ((i % 4) * 0.8 if shift else (i % 3) * 0.5), "execution_time": 1.0 + ((0.5 + (i % 3) * 0.1) if shift else 0) + i * 0.01,
                   "token_usage": 100}
            for m in ("relevance", "clarity", "completeness", "instruction_following", "specificity", "structure", "consistency"):
                row[f"{m}_score"] = base + shift + ((i % 3) * 0.6 if shift else 0)
            rows.append(row)
    return pd.DataFrame(rows)


def test_paired_test_detects_real_difference():
    pt = A.paired_tests(_synthetic_runs(10))
    r = pt.iloc[0]
    assert r["n"] == 12 and r["mean_diff"] == pytest.approx(10.0, abs=1.5)
    assert r["t_p_holm"] < 0.001 and r["ci_low"] > 0 and bool(r["significant"])


def test_paired_test_insufficient_data():
    pt = A.paired_tests(_synthetic_runs(10, n=3))
    assert "Insufficient" in pt.iloc[0]["note"]


def test_holm_correction():
    adj = A.holm([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert adj[3] != adj[3]  # NaN preserved


def test_summary_stats_and_hypotheses():
    d = _synthetic_runs(10)
    ts = A.technique_summary(d)
    assert ts.iloc[0]["technique"] == "structured" and ts.iloc[0]["rank"] == 1
    assert ts.iloc[0]["ci_low"] < ts.iloc[0]["mean"] < ts.iloc[0]["ci_high"]
    hyp = {h["id"]: h["verdict"] for h in A.hypothesis_tests(d)}
    assert hyp["H1"].startswith("Supported") and hyp["H3"].startswith("Supported")
    assert hyp["H4"].startswith("Supported")
    k = A.kpis(d)
    assert k["best_technique"] == "Structured" and k["avg_improvement_points"] == pytest.approx(10.0, abs=1.5)


def test_no_difference_not_supported():
    hyp = {h["id"]: h["verdict"] for h in A.hypothesis_tests(_synthetic_runs(0.0))}
    assert not hyp["H1"].startswith("Supported")


def test_report_awaiting_and_with_data(db, demo_cfg):
    assert AWAITING in generate_report(pd.DataFrame())
    run_experiment(_items(1), ExperimentConfig("t", ["structured"]), demo_cfg, db)
    rep = generate_report(db.get_runs(), db.list_experiments())
    for section in ("Experiment setup", "Dataset description", "Technique ranking", "Hypothesis evaluation",
                    "Limitations", "Conclusion", "DEMO MODE"):
        assert section in rep


def test_experiment_pauses_on_rate_limit_then_continues(db, monkeypatch):
    from core import experiment_engine as X, llm_service
    calls = {"n": 0}

    def flaky(self, *a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise llm_service.RateLimitError("429")
        return llm_service.LLMResponse("Recursion is a function calling itself. For example, factorial(3) = 6.",
                                       "gemini", "m", 0.0)
    monkeypatch.setattr(llm_service.LLMService, "_gemini", flaky)
    monkeypatch.setattr(X.time, "sleep", lambda s: None)
    cfg = AppConfig(provider="gemini", api_key="k", evaluator_mode="rule")
    res = run_experiment(_items(1).head(1), ExperimentConfig("t", ["zero_shot"]), cfg, db)
    assert res["status"] == "completed" and res["errors"] == 0 and res["runs"] == 2
