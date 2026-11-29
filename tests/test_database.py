"""Tests for SQLite persistence."""
import pytest

from config.settings import METRICS
from database.db import Database, DatabaseError


def test_schema_and_seed(db):
    db.seed_samples([{"task_id": "1", "category": "Coding", "original_prompt": "Write code"}])
    c = db.summary_counts()
    assert c["saved_prompts"] == 5 and c["datasets"] == 1
    db.seed_samples([{"task_id": "1", "category": "Coding", "original_prompt": "Write code"}])  # idempotent
    assert db.summary_counts()["saved_prompts"] == 5


def test_persistence_across_instances(tmp_path):
    p = tmp_path / "persist.db"
    Database(p).save_prompt("t", "prompt text")
    assert len(Database(p).list_saved_prompts()) == 1


def test_saved_prompt_crud_search_filter_sort(db):
    a = db.save_prompt("Alpha", "Explain gravity", "structured", "Education", 80.0)
    db.save_prompt("Beta", "Write a sort function", "role_based", "Coding", 95.0)
    db.save_prompt("Gamma", "Write a poem", "original", "Creative Writing", None)
    assert len(db.list_saved_prompts(search="sort")) == 1
    assert len(db.list_saved_prompts(category="Coding")) == 1
    assert len(db.list_saved_prompts(technique="structured")) == 1
    assert db.list_saved_prompts(sort="score_desc")["title"].tolist()[:2] == ["Beta", "Alpha"]
    db.update_saved_prompt(a, title="Alpha 2", score=None)
    assert "Alpha 2" in db.list_saved_prompts()["title"].tolist()
    db.delete_saved_prompt(a)
    assert len(db.list_saved_prompts()) == 2
    with pytest.raises(DatabaseError):
        db.save_prompt("", "x")
    with pytest.raises(DatabaseError):
        db.update_saved_prompt(a, prompt="  ")


def test_datasets(db):
    items = [{"task_id": "T1", "category": "Coding", "original_prompt": "p1", "expected_output_or_reference": "ref"},
             {"task_id": "T2", "category": "Education", "original_prompt": "p2"}]
    ds = db.create_dataset("mine", "upload", items)
    got = db.get_dataset_items(ds)
    assert len(got) == 2 and got.loc[0, "expected_output_or_reference"] == "ref"
    with pytest.raises(DatabaseError):
        db.create_dataset("mine", "upload", items)
    with pytest.raises(DatabaseError):
        db.create_dataset("empty", "upload", [])
    db.delete_dataset(ds)
    assert db.list_datasets().empty and db.get_dataset_items(ds).empty   # cascade


def _run(exp_id, tech="original", demo=False, overall=70.0, error=None):
    return {"experiment_id": exp_id, "technique": tech, "original_prompt": "p", "optimized_prompt": "op",
            "provider": "gemini", "model": "m", "is_demo": demo, "response": "r",
            "scores": {m: 70.0 for m in METRICS}, "overall": None if error else overall,
            "latency": 1.2, "total_tokens": 30, "error": error}


def test_experiments_and_runs(db):
    e = db.create_experiment("e1", "gemini", "m", False, "rule", {"temperature": 0.7})
    db.add_run(_run(e))
    rid = db.add_run(_run(e, "structured", overall=80))
    db.add_run(_run(e, "structured", demo=True))
    db.add_run(_run(e, "few_shot", error="Rate limit"))
    db.finish_experiment(e)
    assert db.list_experiments().loc[0, "num_runs"] == 4
    assert len(db.get_runs()) == 3                       # errors excluded by default
    assert len(db.get_runs(include_errors=True)) == 4
    assert len(db.get_runs(include_demo=False)) == 2
    db.update_run_scores(rid, {m: 10.0 for m in METRICS}, 10.0)
    r = db.get_runs(experiment_ids=[e])
    assert r.loc[r["id"] == rid, "overall_score"].iloc[0] == 10.0
    db.delete_experiment(e)
    assert db.get_runs(include_errors=True).empty


def test_api_key_never_stored(db):
    with pytest.raises(DatabaseError):
        db.create_experiment("e", "gemini", "m", False, "rule", {"api_key": "secret"})


def test_public_config_has_no_key():
    from config.settings import AppConfig
    d = AppConfig(provider="gemini", api_key="AIzaSySECRETSECRETSECRETSECRET").public_dict()
    assert "api_key" not in d and "SECRET" not in str(d)


def test_iteration_history(db):
    pid = db.add_prompt("p", "General")
    for i, s in enumerate([60, 70, 75]):
        db.add_optimized_prompt(pid, "auto_refine", f"v{i}", i, 50 + i, s)
    h = db.get_iteration_history()
    assert h["response_score"].tolist() == [60, 70, 75]
