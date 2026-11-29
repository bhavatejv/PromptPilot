"""
Recommendation Engine.

Selects the best-performing prompt and explains *why* using the metric deltas
against the baseline (original prompt). Pure functions over plain dicts so they
work for both live optimizer runs and stored experiment rows.

A candidate dict needs: technique, prompt, response, overall, scores (dict),
latency, total_tokens (optional), error (optional).
"""
from __future__ import annotations

from typing import Dict, List, Optional

from config.settings import BASELINE, METRICS, METRIC_LABELS, TECHNIQUE_LABELS
from utils.helpers import pct_change


def rank_candidates(candidates: List[dict]) -> List[dict]:
    """Sort valid candidates: highest overall score first, then faster response."""
    valid = [c for c in candidates if not c.get("error") and c.get("overall") is not None]
    return sorted(valid, key=lambda c: (-c["overall"], c.get("latency") or 0.0))


def improvement_over_baseline(candidate: dict, baseline: Optional[dict]) -> Optional[float]:
    if not baseline or baseline.get("error"):
        return None
    return pct_change(candidate["overall"], baseline["overall"])


def recommend(candidates: List[dict]) -> Optional[dict]:
    """Return {'best': candidate, 'ranking': [...], 'explanation': str, 'improvement_pct': float|None}."""
    ranking = rank_candidates(candidates)
    if not ranking:
        return None
    baseline = next((c for c in candidates if c["technique"] == BASELINE and not c.get("error")), None)
    best = ranking[0]
    optimized = [c for c in ranking if c["technique"] != BASELINE]
    return {
        "best": best,
        "best_optimized": optimized[0] if optimized else None,
        "ranking": ranking,
        "baseline": baseline,
        "improvement_pct": improvement_over_baseline(best, baseline),
        "explanation": explain_choice(best, baseline, ranking),
    }


def metric_deltas(a: dict, b: dict) -> Dict[str, float]:
    return {m: round(a["scores"].get(m, 0) - b["scores"].get(m, 0), 2) for m in METRICS}


def explain_choice(best: dict, baseline: Optional[dict], ranking: List[dict]) -> str:
    name = TECHNIQUE_LABELS.get(best["technique"], best["technique"])
    lines = [f"**{name}** achieved the highest estimated overall score ({best['overall']:.1f}/100)."]
    if best["technique"] == BASELINE:
        lines.append("The original prompt already performed best, so optimization did not help for this task. "
                     "This can happen for simple, well-specified prompts — it is a valid finding, not an error.")
    elif baseline:
        d = metric_deltas(best, baseline)
        gains = sorted(((m, v) for m, v in d.items() if v > 0.5), key=lambda x: -x[1])[:3]
        losses = sorted(((m, v) for m, v in d.items() if v < -0.5), key=lambda x: x[1])[:2]
        imp = improvement_over_baseline(best, baseline)
        if imp is not None:
            lines.append(f"That is {imp:+.1f}% relative to the original prompt ({baseline['overall']:.1f}).")
        if gains:
            lines.append("Largest gains: " + ", ".join(f"{METRIC_LABELS[m]} (+{v:.0f})" for m, v in gains) + ".")
        if losses:
            lines.append("Trade-offs: " + ", ".join(f"{METRIC_LABELS[m]} ({v:.0f})" for m, v in losses) + ".")
        if best.get("latency") and baseline.get("latency"):
            lines.append(f"Response time: {best['latency']:.2f}s vs {baseline['latency']:.2f}s for the original.")
    if best.get("rationale"):
        lines.append(f"Why the technique helps: {best['rationale']}")
    if len(ranking) > 1:
        gap = best["overall"] - ranking[1]["overall"]
        runner = TECHNIQUE_LABELS.get(ranking[1]["technique"], ranking[1]["technique"])
        lines.append(f"Runner-up: {runner} ({ranking[1]['overall']:.1f}, gap {gap:.1f} points)."
                     + (" The gap is small, so the difference may not be meaningful for a single run." if gap < 3 else ""))
    lines.append("_Scores are automated estimates, not ground truth._")
    return "\n\n".join(lines)


def compare_two(a: dict, b: dict) -> dict:
    """Detailed head-to-head comparison used by the Comparison page."""
    d = metric_deltas(a, b)
    winner = a if a["overall"] >= b["overall"] else b
    na = TECHNIQUE_LABELS.get(a["technique"], a["technique"])
    nb = TECHNIQUE_LABELS.get(b["technique"], b["technique"])
    better_a = [METRIC_LABELS[m] for m, v in d.items() if v > 0.5]
    better_b = [METRIC_LABELS[m] for m, v in d.items() if v < -0.5]
    summary = (f"**{TECHNIQUE_LABELS.get(winner['technique'], winner['technique'])}** scores higher overall "
               f"({a['overall']:.1f} vs {b['overall']:.1f}). "
               + (f"{na} is stronger on {', '.join(better_a)}. " if better_a else "")
               + (f"{nb} is stronger on {', '.join(better_b)}. " if better_b else "")
               + f"Prompt lengths: {len(a['prompt'].split())} vs {len(b['prompt'].split())} words; "
               f"response lengths: {len(a['response'].split())} vs {len(b['response'].split())} words.")
    return {"deltas": d, "winner": winner["technique"], "summary": summary}
