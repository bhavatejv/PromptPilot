"""
Analytics and statistics over stored experiment runs.

Everything is computed from the `experiment_runs` table — no synthetic data.

Statistical approach (kept simple enough to explain in a viva):
  * Runs are first averaged over repeated trials, giving one score per
    (experiment, prompt, technique). This avoids treating trials as independent samples.
  * Baseline vs technique comparisons are PAIRED (same prompt, same model):
      - mean difference with a 95% t-confidence interval
      - paired t-test and Wilcoxon signed-rank test (non-parametric check)
      - Cohen's d_z effect size
      - Holm correction for testing several techniques at once
  * Tests need at least MIN_N paired prompts; otherwise results say "insufficient data".
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import BASELINE, METRICS, METRIC_LABELS, TECHNIQUE_LABELS

try:
    from scipy import stats as sps
except ImportError:  # pragma: no cover
    sps = None

MIN_N = 5
ALPHA = 0.05
SCORE_COLS = [f"{m}_score" for m in METRICS]


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.copy()
    for c in SCORE_COLS + ["overall_score", "execution_time", "token_usage", "optimization_time"]:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
    d["technique_label"] = d["technique"].map(lambda t: TECHNIQUE_LABELS.get(t, t))
    d["is_demo"] = d["is_demo"].astype(int) if "is_demo" in d.columns else 0
    return d


def per_prompt(df: pd.DataFrame) -> pd.DataFrame:
    """Average over trials -> one row per (experiment, prompt, technique)."""
    keys = ["experiment_id", "prompt_id", "technique"]
    extra = [c for c in ["category", "task_id", "model"] if c in df.columns]
    agg = {c: "mean" for c in SCORE_COLS + ["overall_score", "execution_time"] if c in df.columns}
    agg.update({c: "first" for c in extra})
    return df.groupby(keys, dropna=False).agg(agg).reset_index()


def ci95(values: pd.Series) -> tuple[float, float]:
    v = pd.Series(values).dropna()
    n = len(v)
    if n < 2:
        return (math.nan, math.nan)
    m, se = v.mean(), v.std(ddof=1) / math.sqrt(n)
    t = sps.t.ppf(0.975, n - 1) if sps else 1.96
    return (m - t * se, m + t * se)


def kpis(df: pd.DataFrame) -> dict:
    d = prepare(df)
    if d.empty:
        return {}
    opt = d[d["technique"] != BASELINE]
    ts = technique_summary(d)
    best = ts[ts["technique"] != BASELINE].head(1)
    paired = paired_tests(d)
    overall_gain = None
    pp = per_prompt(d)
    base = pp[pp["technique"] == BASELINE].set_index(["experiment_id", "prompt_id"])["overall_score"]
    optm = pp[pp["technique"] != BASELINE].groupby(["experiment_id", "prompt_id"])["overall_score"].mean()
    joined = pd.concat([base.rename("b"), optm.rename("o")], axis=1).dropna()
    if not joined.empty:
        overall_gain = float((joined["o"] - joined["b"]).mean())
    usage = opt["technique_label"].value_counts()
    return {
        "prompts_tested": int(d[["experiment_id", "prompt_id"]].drop_duplicates().shape[0]),
        "experiments": int(d["experiment_id"].nunique()),
        "runs": int(len(d)),
        "avg_score": float(d["overall_score"].mean()),
        "baseline_avg": float(d.loc[d["technique"] == BASELINE, "overall_score"].mean()) if (d["technique"] == BASELINE).any() else None,
        "best_technique": best["label"].iloc[0] if not best.empty else None,
        "best_technique_score": float(best["mean"].iloc[0]) if not best.empty else None,
        "avg_improvement_points": overall_gain,
        "most_used_technique": usage.index[0] if not usage.empty else None,
        "demo_runs": int(d["is_demo"].sum()),
        "paired": paired,
    }


def technique_summary(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("technique")
    out = pd.DataFrame({
        "runs": g.size(),
        "mean": g["overall_score"].mean(),
        "median": g["overall_score"].median(),
        "std": g["overall_score"].std(ddof=1),
        "mean_time_s": g["execution_time"].mean(),
        "mean_tokens": g["token_usage"].mean() if "token_usage" in d else np.nan,
    })
    cis = g["overall_score"].apply(ci95)
    out["ci_low"] = [c[0] for c in cis]
    out["ci_high"] = [c[1] for c in cis]
    out = out.reset_index().sort_values("mean", ascending=False)
    out.insert(1, "label", out["technique"].map(lambda t: TECHNIQUE_LABELS.get(t, t)))
    out["rank"] = range(1, len(out) + 1)
    return out.reset_index(drop=True)


def metric_by_technique(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    if d.empty:
        return pd.DataFrame()
    m = d.groupby("technique_label")[SCORE_COLS].mean()
    m.columns = [METRIC_LABELS[c.replace("_score", "")] for c in m.columns]
    return m


def category_technique_matrix(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    if d.empty or "category" not in d:
        return pd.DataFrame()
    return d.pivot_table(index="category", columns="technique_label", values="overall_score", aggfunc="mean")


def category_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Best and worst technique per category (by mean overall score)."""
    mat = category_technique_matrix(df)
    if mat.empty:
        return pd.DataFrame()
    rows = []
    for cat, r in mat.iterrows():
        r = r.dropna()
        if r.empty:
            continue
        base = r.get(TECHNIQUE_LABELS[BASELINE])
        rows.append({"category": cat, "best_technique": r.idxmax(), "best_score": r.max(),
                     "worst_technique": r.idxmin(), "worst_score": r.min(),
                     "baseline_score": base, "gain_vs_baseline": (r.max() - base) if base is not None and not pd.isna(base) else None})
    return pd.DataFrame(rows)


def _paired_frame(df: pd.DataFrame, technique: str, column: str = "overall_score") -> pd.DataFrame:
    pp = per_prompt(prepare(df))
    if pp.empty or column not in pp:
        return pd.DataFrame()
    base = pp[pp["technique"] == BASELINE].set_index(["experiment_id", "prompt_id"])[column]
    tech = pp[pp["technique"] == technique].set_index(["experiment_id", "prompt_id"])[column]
    return pd.concat([base.rename("baseline"), tech.rename("technique")], axis=1).dropna()


def paired_test(baseline: pd.Series, treatment: pd.Series) -> dict:
    diff = (treatment - baseline).dropna()
    n = len(diff)
    res = {"n": n, "mean_baseline": baseline.mean() if n else math.nan, "mean_technique": treatment.mean() if n else math.nan,
           "mean_diff": diff.mean() if n else math.nan, "ci_low": math.nan, "ci_high": math.nan,
           "t_p": math.nan, "wilcoxon_p": math.nan, "cohens_dz": math.nan, "note": ""}
    if n < MIN_N or sps is None:
        res["note"] = f"Insufficient data (n={n}; need ≥ {MIN_N} paired prompts)."
        return res
    res["ci_low"], res["ci_high"] = ci95(diff)
    sd = diff.std(ddof=1)
    if sd == 0:
        res["note"] = "All differences identical; tests not applicable."
        res["cohens_dz"] = math.inf if diff.mean() != 0 else 0.0
        return res
    res["t_p"] = float(sps.ttest_rel(treatment.loc[diff.index], baseline.loc[diff.index]).pvalue)
    try:
        res["wilcoxon_p"] = float(sps.wilcoxon(diff).pvalue)
    except ValueError:
        pass
    res["cohens_dz"] = float(diff.mean() / sd)
    return res


def holm(pvalues: List[float]) -> List[float]:
    """Holm–Bonferroni adjusted p-values (NaNs are kept as NaN)."""
    idx = [i for i, p in enumerate(pvalues) if not (p is None or math.isnan(p))]
    m = len(idx)
    adj = [math.nan] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: pvalues[i])):
        val = min(1.0, (m - rank) * pvalues[i])
        running = max(running, val)
        adj[i] = running
    return adj


def paired_tests(df: pd.DataFrame, column: str = "overall_score") -> pd.DataFrame:
    """Baseline vs each technique (paired, Holm-corrected)."""
    d = prepare(df)
    if d.empty or not (d["technique"] == BASELINE).any():
        return pd.DataFrame()
    rows = []
    for tech in [t for t in d["technique"].unique() if t != BASELINE]:
        pf = _paired_frame(d, tech, column)
        r = paired_test(pf["baseline"], pf["technique"]) if not pf.empty else paired_test(pd.Series(dtype=float), pd.Series(dtype=float))
        rows.append({"technique": tech, "label": TECHNIQUE_LABELS.get(tech, tech), **r})
    out = pd.DataFrame(rows)
    out["t_p_holm"] = holm(out["t_p"].tolist())
    out["significant"] = out["t_p_holm"] < ALPHA
    return out.sort_values("mean_diff", ascending=False).reset_index(drop=True)


def _verdict(p: float, direction_ok: bool, n: int) -> str:
    if n < MIN_N:
        return "Insufficient data"
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "Not testable (zero variance in differences)"
    if p < ALPHA and direction_ok:
        return "Supported by this data"
    if p < ALPHA and not direction_ok:
        return "Contradicted by this data"
    return "Not supported (no significant difference)"


def hypothesis_tests(df: pd.DataFrame) -> List[dict]:
    """Evaluate H1–H4 with the tests described in docs/methodology.md."""
    d = prepare(df)
    out: List[dict] = []
    if d.empty or not (d["technique"] == BASELINE).any():
        return [{"id": h, "statement": s, "verdict": "Awaiting experimental data", "evidence": ""} for h, s in HYPOTHESES.items()]
    pp = per_prompt(d)
    key = ["experiment_id", "prompt_id"]

    # H1: mean of optimized techniques vs baseline (per prompt)
    base = pp[pp["technique"] == BASELINE].set_index(key)["overall_score"]
    optm = pp[pp["technique"].isin([t for t in pp["technique"].unique() if t not in (BASELINE, "edited")])] \
        .groupby(key)["overall_score"].mean()
    j = pd.concat([base.rename("b"), optm.rename("o")], axis=1).dropna()
    r1 = paired_test(j["b"], j["o"]) if not j.empty else paired_test(pd.Series(dtype=float), pd.Series(dtype=float))
    out.append({"id": "H1", "statement": HYPOTHESES["H1"], "verdict": _verdict(r1["t_p"], r1["mean_diff"] > 0, r1["n"]),
                "evidence": _fmt_paired(r1, "optimized (mean of techniques) − original")})

    # H2: technique effect differs by category -> Kruskal-Wallis on improvement across categories, per technique
    evid, pvals, labels = [], [], []
    techs = [t for t in pp["technique"].unique() if t not in (BASELINE, "edited")]
    for t in techs:
        pf = pp[pp["technique"] == t].set_index(key)[["overall_score", "category"]].join(base.rename("b"), how="inner")
        pf["gain"] = pf["overall_score"] - pf["b"]
        groups = [g["gain"].values for _, g in pf.groupby("category") if len(g) >= 2]
        if len(groups) >= 2 and sps is not None and pf["gain"].nunique() > 1:
            try:
                p = float(sps.kruskal(*groups).pvalue)
            except ValueError:
                p = math.nan
            pvals.append(p)
            labels.append(TECHNIQUE_LABELS.get(t, t))
    adj = holm(pvals)
    sig = [l for l, p in zip(labels, adj) if not math.isnan(p) and p < ALPHA]
    cr = category_ranking(d)
    best_set = set(cr["best_technique"]) if not cr.empty else set()
    if not pvals:
        v2 = "Insufficient data"
        evid.append("Need ≥ 2 categories with ≥ 2 prompts each.")
    else:
        v2 = "Supported by this data" if sig else "Not supported (no significant difference)"
        evid.append(f"Kruskal–Wallis on gain-over-baseline across categories (Holm-adjusted): "
                    + ", ".join(f"{l}: p={p:.3f}" for l, p in zip(labels, adj)) + ".")
    if best_set:
        evid.append(f"Best technique differs by category: {len(best_set)} distinct winner(s) across {len(cr)} categories.")
    out.append({"id": "H2", "statement": HYPOTHESES["H2"], "verdict": v2, "evidence": " ".join(evid)})

    # H3: structured vs baseline on instruction following and completeness
    if "structured" in pp["technique"].values:
        parts, verdicts = [], []
        for col in ["instruction_following_score", "completeness_score"]:
            pf = _paired_frame(d, "structured", col)
            r = paired_test(pf["baseline"], pf["technique"]) if not pf.empty else paired_test(pd.Series(dtype=float), pd.Series(dtype=float))
            verdicts.append(_verdict(r["t_p"], r["mean_diff"] > 0, r["n"]))
            parts.append(_fmt_paired(r, METRIC_LABELS[col.replace("_score", "")]))
        v3 = "Supported by this data" if all(v == "Supported by this data" for v in verdicts) else \
             ("Partially supported" if any(v == "Supported by this data" for v in verdicts) else verdicts[0])
        out.append({"id": "H3", "statement": HYPOTHESES["H3"], "verdict": v3, "evidence": " | ".join(parts)})
    else:
        out.append({"id": "H3", "statement": HYPOTHESES["H3"], "verdict": "Insufficient data",
                    "evidence": "Run experiments that include the Structured technique."})

    # H4: quality gain at cost of time
    tb = pp[pp["technique"] == BASELINE].set_index(key)["execution_time"]
    to = pp[pp["technique"].isin(techs)].groupby(key)["execution_time"].mean()
    jt = pd.concat([tb.rename("b"), to.rename("o")], axis=1).dropna()
    rt = paired_test(jt["b"], jt["o"]) if not jt.empty else paired_test(pd.Series(dtype=float), pd.Series(dtype=float))
    vq = _verdict(r1["t_p"], r1["mean_diff"] > 0, r1["n"])
    vt = _verdict(rt["t_p"], rt["mean_diff"] > 0, rt["n"])
    if "Insufficient" in vq or "Insufficient" in vt:
        v4 = "Insufficient data"
    elif "Not testable" in vq or "Not testable" in vt:
        v4 = "Not testable (zero variance in differences)"
    elif vq.startswith("Supported") and vt.startswith("Supported"):
        v4 = "Supported by this data"
    elif vq.startswith("Supported"):
        v4 = "Partially supported (quality ↑, no significant time cost)"
    else:
        v4 = "Not supported"
    if d["is_demo"].astype(bool).all():
        v4 += " — demo latencies are not meaningful"
    out.append({"id": "H4", "statement": HYPOTHESES["H4"], "verdict": v4,
                "evidence": _fmt_paired(rt, "response time (s), optimized − original")})
    return out


def _fmt_paired(r: dict, what: str) -> str:
    if r["n"] < MIN_N:
        return f"{what}: {r['note']}"
    p = r["t_p"]
    return (f"{what}: mean diff {r['mean_diff']:+.2f} (95% CI {r['ci_low']:+.2f} to {r['ci_high']:+.2f}), "
            f"n={r['n']}, paired t p={p:.4f}" + (f", Wilcoxon p={r['wilcoxon_p']:.4f}" if not math.isnan(r['wilcoxon_p']) else "")
            + (f", d_z={r['cohens_dz']:.2f}" if not math.isnan(r['cohens_dz']) else "") + ".")


HYPOTHESES: Dict[str, str] = {
    "H1": "Optimized prompts improve response quality compared to the original prompts.",
    "H2": "Different prompting strategies have different effectiveness across task categories.",
    "H3": "Structured prompts improve instruction-following and completeness.",
    "H4": "Prompt optimization may improve response quality at the cost of additional processing time.",
}


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    d = prepare(df)
    if d.empty:
        return pd.DataFrame()
    cols = SCORE_COLS + ["overall_score", "execution_time"]
    s = d[cols].agg(["count", "mean", "median", "std", "min", "max"]).T
    s.index = [METRIC_LABELS.get(c.replace("_score", ""), c.replace("_", " ").title()) for c in s.index]
    return s
