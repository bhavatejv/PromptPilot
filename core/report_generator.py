"""
Research report generator (Section 14).

Builds a Markdown report from *stored* experiment runs only. If there is no data,
it says "Awaiting experimental data." — nothing is invented.
"""
from __future__ import annotations

import json
from typing import Optional

import pandas as pd

from config.settings import BASELINE, METRIC_LABELS, TECHNIQUE_LABELS, DEFAULT_WEIGHTS
from core import analytics as A
from utils.export import markdown_table
from utils.helpers import now_iso

AWAITING = "Awaiting experimental data."


def generate_report(runs: pd.DataFrame, experiments: Optional[pd.DataFrame] = None, title: str = "PromptPilot Research Report") -> str:
    d = A.prepare(runs)
    out = [f"# {title}", f"_Generated {now_iso()} from stored experiment data._", ""]
    if d.empty:
        out += ["## Results", AWAITING,
                "Run an experiment on the **Experiments** page, then regenerate this report."]
        return "\n".join(out)

    demo_share = d["is_demo"].mean()
    if demo_share > 0:
        out += [f"> ⚠️ **{demo_share:.0%} of the runs in this report come from DEMO MODE.** Demo responses are simulated "
                "placeholders, not LLM outputs, so these numbers demonstrate the pipeline only and must not be "
                "reported as research findings.", ""]

    # 1. Setup
    exp_ids = sorted(d["experiment_id"].dropna().unique().tolist())
    out += ["## 1. Experiment setup",
            f"- Experiments included: {len(exp_ids)} (IDs: {', '.join(str(int(i)) for i in exp_ids)})",
            f"- Total evaluated runs: {len(d)}",
            f"- Unique prompts: {d[['experiment_id', 'prompt_id']].drop_duplicates().shape[0]}",
            f"- Trials per prompt/technique: {', '.join(str(int(t)) for t in sorted(d.groupby(['experiment_id', 'prompt_id', 'technique'])['trial'].count().unique()))}",
            f"- Models: {', '.join(sorted(d['model'].dropna().unique()))}",
            f"- Providers: {', '.join(sorted(d['provider'].dropna().unique()))}",
            f"- Evaluation method(s): {', '.join(sorted(d['eval_method'].dropna().unique()))}", ""]
    if experiments is not None and not experiments.empty:
        sel = experiments[experiments["id"].isin(exp_ids)]
        rows = []
        for _, e in sel.iterrows():
            try:
                cfg = json.loads(e["config_json"])
            except (TypeError, ValueError):
                cfg = {}
            rows.append({"ID": e["id"], "Name": e["name"], "Model": e["model"], "Temperature": cfg.get("temperature"),
                         "Max tokens": cfg.get("max_tokens"), "Evaluator": e["evaluator_mode"], "Status": e["status"],
                         "Dataset": e.get("dataset_name") or "–"})
        out += [markdown_table(pd.DataFrame(rows)), ""]

    # 2. Dataset
    cat = d[["experiment_id", "prompt_id", "category"]].drop_duplicates()["category"].value_counts().rename_axis("Category").reset_index(name="Prompts")
    out += ["## 2. Dataset description", markdown_table(cat), ""]

    # 3. Techniques
    techs = sorted(d["technique"].unique())
    out += ["## 3. Prompting techniques",
            "\n".join(f"- {TECHNIQUE_LABELS.get(t, t)}" for t in techs), "",
            "The **Original** prompt is the baseline: every technique is compared with it on the same prompt and model.", ""]

    # 4. Evaluation methodology
    out += ["## 4. Evaluation methodology",
            "Each response was scored 0–100 on seven metrics, and a weighted overall score was computed "
            "(default weights: " + ", ".join(f"{METRIC_LABELS[m]} {w:.0%}" for m, w in DEFAULT_WEIGHTS.items()) + ").",
            "Scores come from rule-based NLP heuristics (TF-IDF similarity, keyword coverage, ROUGE-L against references "
            "where available, Flesch readability, format checks) and, when enabled, an LLM judge with a fixed rubric. "
            "**All scores are automated estimates, not ground truth.** Responses are always evaluated against the user's "
            "original request so that all techniques are judged on the same task.", ""]

    # 5. Results
    ts = A.technique_summary(d)
    show = ts[["rank", "label", "runs", "mean", "median", "std", "ci_low", "ci_high", "mean_time_s"]].rename(columns={
        "rank": "Rank", "label": "Technique", "runs": "Runs", "mean": "Mean", "median": "Median", "std": "Std",
        "ci_low": "95% CI low", "ci_high": "95% CI high", "mean_time_s": "Mean time (s)"})
    out += ["## 5. Results", "### 5.1 Technique ranking (overall score)", markdown_table(show), ""]

    mbt = A.metric_by_technique(d).reset_index().rename(columns={"technique_label": "Technique"})
    out += ["### 5.2 Mean score per metric", markdown_table(mbt), ""]

    cr = A.category_ranking(d)
    if not cr.empty:
        out += ["### 5.3 Category-wise ranking", markdown_table(cr.rename(columns={
            "category": "Category", "best_technique": "Best technique", "best_score": "Best score",
            "worst_technique": "Worst technique", "worst_score": "Worst score", "baseline_score": "Baseline",
            "gain_vs_baseline": "Best − baseline"})), ""]

    pt = A.paired_tests(d)
    if not pt.empty:
        out += ["### 5.4 Baseline vs optimized (paired comparison)",
                "Scores averaged over trials per prompt; paired t-test with Holm correction; Wilcoxon signed-rank as a non-parametric check.",
                markdown_table(pt[["label", "n", "mean_baseline", "mean_technique", "mean_diff", "ci_low", "ci_high",
                                   "t_p", "t_p_holm", "wilcoxon_p", "cohens_dz", "note"]].rename(columns={
                    "label": "Technique", "mean_baseline": "Baseline mean", "mean_technique": "Technique mean",
                    "mean_diff": "Mean diff", "ci_low": "CI low", "ci_high": "CI high", "t_p": "t-test p",
                    "t_p_holm": "Holm p", "wilcoxon_p": "Wilcoxon p", "cohens_dz": "d_z", "note": "Note"}), float_fmt="{:.3f}"), ""]

    ds = A.descriptive_stats(d).reset_index().rename(columns={"index": "Measure"})
    out += ["### 5.5 Descriptive statistics", markdown_table(ds), "",
            "_Interactive charts (bar, radar, heatmap, scatter, etc.) are available on the Analytics page._", ""]

    # 6. Hypotheses & findings
    hyp = A.hypothesis_tests(d)
    out += ["## 6. Hypothesis evaluation"]
    for h in hyp:
        out += [f"- **{h['id']}** — {h['statement']}  \n  Verdict: **{h['verdict']}**. {h['evidence']}"]
    out += ["", "## 7. Findings"]
    findings = []
    if not ts.empty:
        top = ts.iloc[0]
        findings.append(f"The highest mean overall score was obtained by **{top['label']}** ({top['mean']:.1f}).")
        if (ts["technique"] == BASELINE).any():
            b = ts[ts["technique"] == BASELINE].iloc[0]
            findings.append(f"The original prompts averaged {b['mean']:.1f} (rank {int(b['rank'])} of {len(ts)}).")
    if not pt.empty:
        sig = pt[pt["significant"] == True]  # noqa: E712
        findings.append(f"{len(sig)} of {len(pt)} techniques differed significantly from the baseline after Holm correction."
                        if pt["n"].max() >= A.MIN_N else "Too few paired prompts for significance testing; collect more data.")
    if not cr.empty:
        findings.append("Best technique per category: " + "; ".join(f"{r.category}: {r.best_technique}" for r in cr.itertuples()) + ".")
    out += [f"- {f}" for f in findings] + [""]

    # 8. Limitations & conclusion
    out += ["## 8. Limitations",
            "- Automated metrics and LLM judges are imperfect proxies for human judgement; LLM judges can show position, "
            "verbosity and self-preference biases (Zheng et al., 2023; Liu et al., 2023).",
            "- When the same model generates and judges, self-preference bias is possible. Use a different judge model for stronger evidence.",
            "- Results are specific to the models, temperature, prompts and dataset used; they may not generalise.",
            "- Sample size limits statistical power; non-significant results do not prove the absence of an effect.",
            "- Rule-based metrics reward surface features (format, keyword overlap) that correlate only partly with quality.", "",
            "## 9. Conclusion",
            _conclusion(hyp, ts), ""]
    return "\n".join(out)


def _conclusion(hyp, ts) -> str:
    v = {h["id"]: h["verdict"] for h in hyp}
    if all("Insufficient" in x or "Awaiting" in x for x in v.values()):
        return ("The pipeline ran successfully, but there is not yet enough paired data to draw statistical conclusions. "
                "Run more prompts (≥ 5 per comparison, ideally ≥ 30) with a real LLM.")
    parts = [f"H1 was {v['H1'].lower()}", f"H2 was {v['H2'].lower()}", f"H3 was {v['H3'].lower()}", f"H4 was {v['H4'].lower()}"]
    best = ts.iloc[0]["label"] if not ts.empty else "n/a"
    return ("Based on the experiments recorded here, " + "; ".join(parts) + f". The top-ranked technique was {best}. "
            "These conclusions hold only for the tested configuration and should be confirmed with human evaluation.")
