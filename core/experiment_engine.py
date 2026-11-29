"""
Experiment Engine: runs the full pipeline

    prompt -> analyse -> optimise (techniques) -> LLM generation -> evaluation -> store

Used by both the interactive Prompt Optimizer (one prompt) and the Research
Experiment module (a dataset × techniques × trials). Every run is stored in
SQLite so analytics are always computed from real stored results.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

import pandas as pd

from config.settings import AppConfig, BASELINE, TECHNIQUES, TECHNIQUE_LABELS, TASK_CATEGORIES
from core.dataset_loader import normalize_category
from core.evaluation_engine import Evaluator, EvaluationResult
from core.llm_service import LLMService, LLMError, MissingAPIKeyError, AuthenticationError, InvalidModelError
from core.prompt_analyzer import analyze_prompt
from core.prompt_optimizer import PromptSpec, generate_optimized_prompts, refine_with_feedback, OptimizedPrompt
from core.recommendation_engine import recommend
from database.db import Database
from utils.helpers import get_logger, now_iso, short_hash

log = get_logger("promptpilot.experiments")

FATAL_ERRORS = (MissingAPIKeyError, AuthenticationError, InvalidModelError)
FATAL_ERROR_NAMES = {e.__name__ for e in FATAL_ERRORS} | {"DailyQuotaError"}
RATE_LIMIT_PAUSES = 3        # how many times an experiment pauses and retries a rate-limited run
RATE_LIMIT_PAUSE_S = 60      # seconds per pause (free-tier limits reset every minute)
ProgressCB = Callable[[int, int, str], None]


def build_components(cfg: AppConfig) -> tuple[LLMService, Evaluator]:
    llm = LLMService(cfg)
    ev = Evaluator(llm, mode=cfg.evaluator_mode, weights=cfg.weights, blend=cfg.llm_judge_blend, judge_model=cfg.judge_model)
    return llm, ev


def _execute(llm: LLMService, evaluator: Evaluator, technique: str, prompt_text: str, spec: PromptSpec,
             reference: Optional[str] = None, seed: Optional[int] = None, rationale: str = "") -> dict:
    """Run one prompt through the LLM and evaluator. Never raises for LLM failures."""
    resp = llm.safe_generate(prompt_text, seed=seed)
    cand = {"technique": technique, "label": TECHNIQUE_LABELS.get(technique, technique), "prompt": prompt_text,
            "rationale": rationale, "response": resp.text, "latency": resp.latency, "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens, "total_tokens": resp.total_tokens, "is_demo": resp.is_demo,
            "provider": resp.provider, "model": resp.model, "error": resp.error, "error_type": resp.error_type,
            "scores": None, "overall": None, "eval_method": None, "evaluation": None}
    if resp.ok:
        ev: EvaluationResult = evaluator.evaluate(spec.prompt, resp.text, spec, reference, resp.finish_reason)
        cand.update(scores=ev.scores, overall=ev.overall, eval_method=ev.method, evaluation=ev)
    return cand


# ---------------------------------------------------------------------------
# Interactive optimiser (one prompt)
# ---------------------------------------------------------------------------
def run_optimization_session(spec: PromptSpec, techniques: List[str], cfg: AppConfig, db: Optional[Database] = None,
                             progress: Optional[ProgressCB] = None, use_llm_refine: bool = False) -> dict:
    """Optimise one prompt with the chosen techniques, run all prompts, evaluate, recommend and store."""
    spec.validate()
    llm, evaluator = build_components(cfg)
    analysis = analyze_prompt(spec.prompt, spec.category)

    t0 = time.perf_counter()
    refine_llm = llm.as_callable() if (use_llm_refine and not llm.is_demo) else None
    optimized = generate_optimized_prompts(spec, techniques, max_iterations=cfg.max_iterations, llm=refine_llm)
    opt_time = round(time.perf_counter() - t0, 3)

    jobs = [(BASELINE, spec.prompt, "Original prompt as written by the user.")] + \
           [(t, o.prompt, o.rationale) for t, o in optimized.items()]
    candidates: List[dict] = []
    for i, (tech, text, why) in enumerate(jobs, 1):
        if progress:
            progress(i - 1, len(jobs), f"Running {TECHNIQUE_LABELS.get(tech, tech)}…")
        cand = _execute(llm, evaluator, tech, text, spec, rationale=why)
        cand["optimization_time"] = 0.0 if tech == BASELINE else opt_time / max(1, len(optimized))
        candidates.append(cand)
        if cand["error"] and i == 1:
            # The baseline failed: most likely a config problem; stop early instead of failing N more times.
            break
    if progress:
        progress(len(jobs), len(jobs), "Done")

    rec = recommend(candidates)
    session = {"spec": asdict(spec), "analysis": analysis, "optimized": optimized, "candidates": candidates,
               "recommendation": rec, "provider": cfg.provider, "model": cfg.model, "is_demo": cfg.is_demo,
               "evaluator_mode": cfg.evaluator_mode, "created_at": now_iso(), "experiment_id": None, "prompt_id": None}
    if db is not None:
        try:
            _store_session(db, session, cfg)
        except Exception as e:  # storage failure must not lose the results on screen
            log.error("Could not store session: %s", e)
            session["storage_error"] = str(e)
    return session


def _store_session(db: Database, session: dict, cfg: AppConfig) -> None:
    spec = session["spec"]
    pid = db.add_prompt(spec["prompt"], spec["category"], source="optimizer")
    exp_id = db.create_experiment(f"Optimizer: {spec['prompt'][:40]}", cfg.provider, cfg.model, cfg.is_demo,
                                  cfg.evaluator_mode, {**cfg.public_dict(), "spec": spec}, source="optimizer")
    for t, o in session["optimized"].items():
        db.add_optimized_prompt(pid, t, o.prompt, o.iteration, o.prompt_quality)
    for c in session["candidates"]:
        c["run_id"] = db.add_run({**c, "experiment_id": exp_id, "prompt_id": pid, "category": spec["category"],
                                  "task_id": f"opt_{pid}", "original_prompt": spec["prompt"],
                                  "optimized_prompt": c["prompt"]})
    db.finish_experiment(exp_id, "completed")
    session["experiment_id"], session["prompt_id"] = exp_id, pid


def rerun_prompt(prompt_text: str, spec: PromptSpec, cfg: AppConfig, db: Optional[Database] = None,
                 session: Optional[dict] = None, label: str = "edited") -> dict:
    """Step 9-10 of the algorithm: run a manually edited prompt and evaluate it."""
    llm, evaluator = build_components(cfg)
    cand = _execute(llm, evaluator, "edited", prompt_text, spec, rationale="Manually edited prompt.")
    cand["label"] = "Edited prompt"
    if db is not None and session and session.get("experiment_id"):
        try:
            cand["run_id"] = db.add_run({**cand, "experiment_id": session["experiment_id"],
                                         "prompt_id": session["prompt_id"], "category": spec.category,
                                         "task_id": f"opt_{session['prompt_id']}", "original_prompt": spec.prompt,
                                         "optimized_prompt": prompt_text})
        except Exception as e:
            log.error("Could not store re-run: %s", e)
    return cand


def iterative_optimize(spec: PromptSpec, cfg: AppConfig, start_prompt: Optional[str] = None,
                       db: Optional[Database] = None, progress: Optional[ProgressCB] = None,
                       use_llm_refine: bool = True) -> dict:
    """
    Feedback-driven loop (max cfg.max_iterations, hard limit 3):
        run prompt -> evaluate -> refine using the weakest metrics -> repeat
    Keeps the best prompt seen. Returns the iteration history for the line chart.
    """
    llm, evaluator = build_components(cfg)
    refine_llm = llm.as_callable() if (use_llm_refine and not llm.is_demo) else None
    current = start_prompt or spec.prompt
    history: List[dict] = []
    n = cfg.max_iterations
    for it in range(0, n + 1):
        if progress:
            progress(it, n + 1, f"Iteration {it}…")
        cand = _execute(llm, evaluator, "auto_refine", current, spec, rationale=f"Iteration {it}")
        cand["iteration"] = it
        cand["prompt_quality"] = analyze_prompt(current, spec.category).quality_score
        history.append(cand)
        if cand["error"] or it == n:
            break
        step: OptimizedPrompt = refine_with_feedback(current, spec, cand["scores"], llm=refine_llm, iteration=it + 1)
        cand["next_changes"] = step.changes
        if step.prompt.strip() == current.strip():
            break
        current = step.prompt
    if progress:
        progress(n + 1, n + 1, "Done")
    valid = [h for h in history if not h["error"]]
    best = max(valid, key=lambda h: h["overall"]) if valid else None
    result = {"history": history, "best": best, "spec": asdict(spec)}
    if db is not None and valid:
        try:
            pid = db.add_prompt(spec.prompt, spec.category, source="optimizer")
            for h in valid:
                db.add_optimized_prompt(pid, "auto_refine", h["prompt"], h["iteration"], h["prompt_quality"], h["overall"])
            result["prompt_id"] = pid
        except Exception as e:
            log.error("Could not store iteration history: %s", e)
    return result


# ---------------------------------------------------------------------------
# Research experiments (dataset × techniques × trials)
# ---------------------------------------------------------------------------
@dataclass
class ExperimentConfig:
    name: str
    techniques: List[str]
    trials: int = 1
    categories: List[str] = field(default_factory=list)   # empty = all
    max_prompts: int = 0                                   # 0 = all
    output_format: str = "Auto"
    audience: str = "General audience"
    complexity: str = "Intermediate"
    tone: str = "Neutral"
    max_length: int = 300
    use_llm_refine: bool = False
    dataset_id: Optional[int] = None
    dataset_name: str = ""

    def validate(self) -> None:
        if not self.name.strip():
            raise ValueError("Experiment name is required.")
        if not self.techniques:
            raise ValueError("Select at least one prompting technique.")
        bad = [t for t in self.techniques if t not in TECHNIQUES]
        if bad:
            raise ValueError(f"Unknown technique(s): {bad}")
        if not 1 <= self.trials <= 5:
            raise ValueError("Trials must be between 1 and 5.")


def select_items(items: pd.DataFrame, exp: ExperimentConfig) -> pd.DataFrame:
    df = items.copy()
    df["category"] = df["category"].map(normalize_category)
    if exp.categories:
        df = df[df["category"].isin(exp.categories)]
    if exp.max_prompts and len(df) > exp.max_prompts:
        # stratified-ish deterministic sample: take rows in round-robin order across categories
        df = (df.assign(_r=df.groupby("category").cumcount()).sort_values(["_r", "category"])
                .head(exp.max_prompts).drop(columns="_r"))
    return df.reset_index(drop=True)


def estimate_calls(n_prompts: int, exp: ExperimentConfig, judge: bool) -> int:
    gen = n_prompts * (len(exp.techniques) + 1) * exp.trials
    return gen * (2 if judge else 1)


def run_experiment(items: pd.DataFrame, exp: ExperimentConfig, cfg: AppConfig, db: Database,
                   progress: Optional[ProgressCB] = None, should_stop: Optional[Callable[[], bool]] = None) -> dict:
    """Run a full experiment and store every run. Returns a summary dict."""
    exp.validate()
    items = select_items(items, exp)
    if items.empty:
        raise ValueError("No prompts match the selected categories.")
    llm, evaluator = build_components(cfg)
    if not cfg.has_api_key():
        raise MissingAPIKeyError("missing key")

    snapshot = {**cfg.public_dict(), "experiment": asdict(exp), "n_prompts": len(items),
                "dataset_hash": short_hash(items.to_csv(index=False)), "app": "PromptPilot"}
    exp_id = db.create_experiment(exp.name, cfg.provider, cfg.model, cfg.is_demo, cfg.evaluator_mode, snapshot,
                                  dataset_id=exp.dataset_id, source="experiment")
    techniques = [BASELINE] + [t for t in exp.techniques if t != BASELINE]
    total = len(items) * len(techniques) * exp.trials
    done, errors, consecutive_errors, status, fatal = 0, 0, 0, "completed", None
    refine_llm = llm.as_callable() if (exp.use_llm_refine and not llm.is_demo) else None

    try:
        for _, row in items.iterrows():
            spec = PromptSpec(prompt=str(row["original_prompt"]), category=row["category"], output_format=exp.output_format,
                              audience=exp.audience, complexity=exp.complexity, tone=exp.tone, max_length=exp.max_length)
            ref = row.get("expected_output_or_reference")
            reference = ref.strip() if isinstance(ref, str) and ref.strip() else None
            pid = db.add_prompt(spec.prompt, spec.category, source="experiment", task_id=str(row["task_id"]))
            t0 = time.perf_counter()
            optimized = generate_optimized_prompts(spec, [t for t in techniques if t != BASELINE],
                                                   max_iterations=cfg.max_iterations, llm=refine_llm)
            opt_time = (time.perf_counter() - t0) / max(1, len(optimized))
            for t, o in optimized.items():
                db.add_optimized_prompt(pid, t, o.prompt, o.iteration, o.prompt_quality)

            for tech in techniques:
                text = spec.prompt if tech == BASELINE else optimized[tech].prompt
                trial_runs: List[tuple[int, dict]] = []
                for trial in range(1, exp.trials + 1):
                    if should_stop and should_stop():
                        status = "stopped"
                        raise StopIteration
                    if progress:
                        progress(done, total, f"{row['task_id']} · {TECHNIQUE_LABELS[tech]} · trial {trial}")
                    cand = _execute(llm, evaluator, tech, text, spec, reference, seed=trial)
                    for wait_round in range(RATE_LIMIT_PAUSES):
                        if cand.get("error_type") != "RateLimitError":
                            break
                        if progress:
                            progress(done, total, f"Rate limit reached - pausing {RATE_LIMIT_PAUSE_S}s "
                                                  f"(attempt {wait_round + 1}/{RATE_LIMIT_PAUSES})…")
                        time.sleep(RATE_LIMIT_PAUSE_S)
                        cand = _execute(llm, evaluator, tech, text, spec, reference, seed=trial)
                    run_id = db.add_run({**cand, "experiment_id": exp_id, "prompt_id": pid, "task_id": str(row["task_id"]),
                                         "category": spec.category, "trial": trial, "original_prompt": spec.prompt,
                                         "optimized_prompt": text,
                                         "optimization_time": 0.0 if tech == BASELINE else round(opt_time, 4)})
                    done += 1
                    if cand["error"]:
                        errors += 1
                        consecutive_errors += 1
                        if cand.get("error_type") in FATAL_ERROR_NAMES:
                            fatal, status = cand["error"], "failed"
                            raise StopIteration
                        if consecutive_errors >= 5:
                            fatal = f"Stopped after 5 consecutive errors. Last error: {cand['error']}"
                            status = "failed"
                            raise StopIteration
                    else:
                        consecutive_errors = 0
                        trial_runs.append((run_id, cand))
                if len(trial_runs) >= 2:
                    evs = evaluator.apply_trial_consistency([c["evaluation"] for _, c in trial_runs],
                                                            [c["response"] for _, c in trial_runs])
                    for (rid, _), ev in zip(trial_runs, evs):
                        db.update_run_scores(rid, ev.scores, ev.overall)
    except StopIteration:
        pass
    except FATAL_ERRORS as e:  # pragma: no cover - raised before loop normally
        status, fatal = "failed", e.user_message
    finally:
        db.finish_experiment(exp_id, status)
    if progress:
        progress(total, total, "Finished")
    return {"experiment_id": exp_id, "status": status, "runs": done, "errors": errors, "planned": total,
            "message": fatal, "n_prompts": len(items)}
