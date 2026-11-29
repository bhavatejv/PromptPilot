"""
Response Evaluation Engine (Module 5).

Each response is scored 0-100 on seven metrics:
    relevance, clarity, completeness, instruction_following, specificity, structure, consistency

Three evaluation methods:
  * rule  - deterministic heuristics + basic NLP metrics (TF-IDF, ROUGE-L, Flesch). Always available.
  * llm   - an LLM acting as judge with a fixed rubric (G-Eval / LLM-as-a-judge style).
  * hybrid- weighted blend of both (default: 60% judge, 40% rules).

If the judge fails (no key, rate limit, malformed JSON) the engine falls back to the
rule-based scores and records why. All scores are ESTIMATES, not ground truth.

IMPORTANT FAIRNESS RULE: every response is judged against the *user's original
request and requirements*, never against the optimized prompt, so all techniques
are measured on the same task.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, TYPE_CHECKING

from config.settings import METRICS, METRIC_LABELS, DEFAULT_WEIGHTS, normalize_weights
from utils import metrics as M
from utils.helpers import extract_json_object, word_count, get_logger

if TYPE_CHECKING:  # pragma: no cover
    from core.llm_service import LLMService
    from core.prompt_optimizer import PromptSpec

log = get_logger("promptpilot.eval")

VAGUE_PHRASES = ["various", "many things", "a lot of", "some things", "stuff", "etc", "and so on", "in general",
                 "it depends", "several aspects", "things like"]
EXAMPLE_MARKERS = ["for example", "e.g.", "for instance", "such as", "example:", "consider", "imagine"]


@dataclass
class EvaluationResult:
    scores: Dict[str, float]
    overall: float
    method: str
    rule_scores: Dict[str, float] = field(default_factory=dict)
    llm_scores: Dict[str, float] = field(default_factory=dict)
    explanations: Dict[str, str] = field(default_factory=dict)
    checks: List[dict] = field(default_factory=list)   # instruction-following checklist
    judge_error: Optional[str] = None
    is_estimate: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def weighted_overall(scores: Dict[str, float], weights: Optional[Dict[str, float]] = None) -> float:
    """Weighted mean of the metric scores (weights are normalised to sum to 1)."""
    w = normalize_weights(weights or DEFAULT_WEIGHTS)
    return round(sum(float(scores.get(m, 0.0)) * w[m] for m in METRICS), 2)


# ---------------------------------------------------------------------------
# Rule-based metrics
# ---------------------------------------------------------------------------
def _has_bullets(t: str) -> bool:
    return len(re.findall(r"^\s*[-*•]\s+\S", t, re.M)) >= 2


def _has_numbered(t: str) -> bool:
    return len(re.findall(r"^\s*\d+[.)]\s+\S", t, re.M)) >= 2


def _has_table(t: str) -> bool:
    return bool(re.search(r"^\s*\|.+\|\s*$\n^\s*\|[\s:\-|]+\|\s*$", t, re.M))


def _has_code(t: str) -> bool:
    return "```" in t or bool(re.search(r"^( {4}|\t)\S", t, re.M))


def _has_headings(t: str) -> bool:
    return bool(re.search(r"^\s*#{1,6}\s+\S", t, re.M)) or len(re.findall(r"^\s*\*\*[^*\n]{2,60}\*\*:?", t, re.M)) >= 2


def _is_json(t: str) -> bool:
    s = t.strip()
    s = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
    return extract_json_object(s) is not None or (s.startswith("[") and s.endswith("]"))


def _paragraphs(t: str) -> List[str]:
    return [p for p in re.split(r"\n\s*\n", t.strip()) if p.strip()]


def score_relevance(task: str, resp: str, reference: Optional[str]) -> tuple[float, str]:
    cov = M.keyword_coverage(task, resp)
    cos = M.tfidf_cosine(task, resp)
    score = 60 * cov + 40 * min(cos / 0.30, 1.0)
    expl = f"Covers {cov:.0%} of the request's key terms; TF-IDF similarity {cos:.2f}."
    if reference:
        rc = M.tfidf_cosine(reference, resp)
        score = 0.7 * score + 30 * min(rc / 0.4, 1.0)
        expl += f" Similarity to reference {rc:.2f}."
    return M.clamp(score), expl


def score_clarity(resp: str) -> tuple[float, str]:
    fre = M.flesch_reading_ease(resp)
    asl = M.avg_sentence_length(resp)
    fre_score = M.clamp(fre / 65.0 * 100)
    if 8 <= asl <= 22:
        asl_score = 100.0
    elif asl < 8:
        asl_score = M.clamp(100 - (8 - asl) * 8)
    else:
        asl_score = M.clamp(100 - (asl - 22) * 5)
    return M.clamp(0.65 * fre_score + 0.35 * asl_score), f"Flesch reading ease {fre:.0f}; average sentence length {asl:.1f} words."


def _length_target(spec: "PromptSpec") -> tuple[int, int]:
    if spec.output_format == "Short answer":
        return 5, 80
    if spec.max_length:
        return max(10, int(spec.max_length * 0.35)), spec.max_length
    return 120, 900


def score_completeness(task: str, resp: str, spec: "PromptSpec", reference: Optional[str],
                       finish_reason: Optional[str]) -> tuple[float, str]:
    wc = word_count(resp)
    lo, hi = _length_target(spec)
    len_score = 100.0 if wc >= lo else M.clamp(wc / lo * 100)
    cov = M.keyword_coverage(task, resp, top_n=20)
    parts = [f"{wc} words (target ≥ {lo})", f"key-term coverage {cov:.0%}"]
    if reference:
        rl = M.rouge_l_f1(resp, reference)
        score = 0.35 * len_score + 0.35 * cov * 100 + 30 * min(rl / 0.35, 1.0)
        parts.append(f"ROUGE-L vs reference {rl:.2f}")
    else:
        score = 0.5 * len_score + 0.5 * cov * 100
    ends_well = bool(re.search(r"[.!?)`|\]}]\s*$", resp.strip()))
    if (finish_reason or "").upper() in ("MAX_TOKENS", "LENGTH") or not ends_well:
        score -= 15
        parts.append("response appears cut off (−15)")
    return M.clamp(score), "; ".join(parts) + "."


def instruction_checks(resp: str, spec: "PromptSpec") -> List[dict]:
    """Checklist derived from the user's stated requirements (same for every technique)."""
    checks: List[dict] = []
    wc = word_count(resp)
    if spec.max_length:
        checks.append({"check": f"Within {spec.max_length} words (+10% tolerance)", "passed": wc <= spec.max_length * 1.1,
                       "detail": f"{wc} words"})
    fmt = spec.output_format
    fmt_tests = {
        "Bullet points": ("Uses bullet points", _has_bullets),
        "Numbered steps": ("Uses numbered steps", _has_numbered),
        "Table": ("Contains a Markdown table", _has_table),
        "Code": ("Contains a code block", _has_code),
        "JSON": ("Output is valid JSON", _is_json),
        "Email": ("Email form (greeting & sign-off)", lambda t: bool(re.search(r"^(hi|hello|dear)\b", t, re.I | re.M))
                  and bool(re.search(r"(regards|sincerely|thank you|thanks|best),?\s*$", t, re.I | re.M))),
        "Essay": ("Has multiple paragraphs", lambda t: len(_paragraphs(t)) >= 3),
        "Paragraphs": ("Written in paragraphs", lambda t: len(_paragraphs(t)) >= 2),
        "Short answer": ("Short answer (≤ 80 words)", lambda t: word_count(t) <= 80),
    }
    if fmt in fmt_tests:
        name, fn = fmt_tests[fmt]
        checks.append({"check": name, "passed": bool(fn(resp)), "detail": f"requested format: {fmt}"})
    elif fmt == "Auto":
        cat_tests = {
            "Coding": ("Coding task includes code", _has_code),
            "Reasoning": ("Shows steps or a final answer",
                          lambda t: _has_numbered(t) or bool(re.search(r"final answer|therefore|answer:", t, re.I))),
            "Summarization": ("Summary is concise or bulleted",
                              lambda t: _has_bullets(t) or word_count(t) <= 250),
        }
        if spec.category in cat_tests:
            name, fn = cat_tests[spec.category]
            checks.append({"check": name, "passed": bool(fn(resp)), "detail": f"category default ({spec.category})"})
    for c in _user_constraint_keywords(spec.constraints):
        checks.append(c(resp))
    checks.append({"check": "Not a refusal / not empty", "passed": wc >= 3 and not re.match(
        r"^\s*(i'?m sorry|i cannot|i can't|as an ai)", resp, re.I), "detail": ""})
    return checks


def _user_constraint_keywords(constraints: str):
    """Very small parser for common free-text constraints like 'avoid jargon', 'include an example'."""
    out = []
    low = (constraints or "").lower()
    if "example" in low and "no example" not in low:
        out.append(lambda t: {"check": "Includes an example (user constraint)",
                              "passed": any(m in t.lower() for m in EXAMPLE_MARKERS), "detail": ""})
    m = re.search(r"(\d+)\s*(bullet|points|steps|items|tips|ideas|questions)", low)
    if m:
        n = int(m.group(1))
        out.append(lambda t, n=n: {"check": f"Contains about {n} list items (user constraint)",
                                   "passed": abs(len(re.findall(r'^\s*(?:[-*•]|\d+[.)])\s+\S', t, re.M)) - n) <= 1,
                                   "detail": ""})
    if "no jargon" in low or "avoid jargon" in low or "simple language" in low:
        out.append(lambda t: {"check": "Plain language (Flesch ≥ 50)", "passed": M.flesch_reading_ease(t) >= 50, "detail": ""})
    return out


def score_instruction_following(resp: str, spec: "PromptSpec") -> tuple[float, str, List[dict]]:
    checks = instruction_checks(resp, spec)
    passed = sum(1 for c in checks if c["passed"])
    score = passed / len(checks) * 100 if checks else 100.0
    return score, f"Passed {passed}/{len(checks)} requirement checks.", checks


def score_specificity(resp: str) -> tuple[float, str]:
    low = resp.lower()
    nums = len(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", resp))
    has_ex = any(m in low for m in EXAMPLE_MARKERS) or "```" in resp
    caps = len(set(re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b", resp)))
    div = M.lexical_diversity(resp)
    vague = sum(low.count(v) for v in VAGUE_PHRASES)
    score = 25 * min(nums / 3, 1) + 25 * has_ex + 30 * min(div / 0.6, 1) + 20 * min(caps / 5, 1) - 6 * vague
    return M.clamp(score), (f"{nums} numbers, {'has' if has_ex else 'no'} examples, lexical diversity {div:.2f}, "
                            f"{caps} named terms, {vague} vague phrases.")


def score_structure(resp: str, spec: "PromptSpec") -> tuple[float, str]:
    if spec.output_format in ("Short answer", "JSON"):
        ok = word_count(resp) <= 80 if spec.output_format == "Short answer" else _is_json(resp)
        return (100.0 if ok else 40.0), "Compact format requested; structure judged by format compliance."
    paras = _paragraphs(resp)
    feats = {"paragraphs": len(paras) >= 2, "headings/labels": _has_headings(resp),
             "lists": _has_bullets(resp) or _has_numbered(resp), "table/code": _has_table(resp) or _has_code(resp)}
    score = 30 * feats["paragraphs"] + 25 * feats["headings/labels"] + 30 * feats["lists"] + 15 * feats["table/code"]
    if word_count(resp) < 60:  # short answers don't need much structure
        score = max(score, 70.0 if len(paras) >= 1 else 40.0)
    present = [k for k, v in feats.items() if v]
    return M.clamp(score), "Structural elements: " + (", ".join(present) if present else "none") + "."


def score_consistency_single(resp: str) -> tuple[float, str]:
    bullets = set(re.findall(r"^\s*([-*•])\s+", resp, re.M))
    heads = set(len(h) for h in re.findall(r"^\s*(#{1,6})\s", resp, re.M))
    sents = [s.lower() for s in M.sentences(resp)]
    dup = len(sents) - len(set(sents))
    paras = _paragraphs(resp)
    if len(paras) >= 2:
        sims = [M.tfidf_cosine(paras[i], paras[i + 1]) for i in range(len(paras) - 1)]
        coh = sum(sims) / len(sims)
        coh_score = 40 * min(coh / 0.12, 1)
    else:
        coh, coh_score = 1.0, 40
    score = (25 if len(bullets) <= 1 else 10) + (15 if len(heads) <= 2 else 5) + (20 if dup == 0 else max(0, 20 - 7 * dup)) + coh_score
    return M.clamp(score), (f"Single-response internal consistency: {len(bullets)} bullet style(s), {dup} repeated sentence(s), "
                            f"paragraph cohesion {coh:.2f}. (Run ≥2 trials for cross-trial consistency.)")


def consistency_from_trials(responses: List[str]) -> Optional[float]:
    """Cross-trial consistency: mean pairwise TF-IDF similarity of repeated responses → 0-100."""
    sim = M.mean_pairwise_similarity(responses)
    return None if sim is None else round(M.clamp(sim / 0.6 * 100), 2)


def rule_based_scores(task: str, resp: str, spec: "PromptSpec", reference: Optional[str] = None,
                      finish_reason: Optional[str] = None) -> tuple[Dict[str, float], Dict[str, str], List[dict]]:
    s, e = {}, {}
    s["relevance"], e["relevance"] = score_relevance(task, resp, reference)
    s["clarity"], e["clarity"] = score_clarity(resp)
    s["completeness"], e["completeness"] = score_completeness(task, resp, spec, reference, finish_reason)
    s["instruction_following"], e["instruction_following"], checks = score_instruction_following(resp, spec)
    s["specificity"], e["specificity"] = score_specificity(resp)
    s["structure"], e["structure"] = score_structure(resp, spec)
    s["consistency"], e["consistency"] = score_consistency_single(resp)
    return {k: round(v, 2) for k, v in s.items()}, e, checks


# ---------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are a strict, impartial evaluator of AI-generated answers.
Score the RESPONSE to the USER REQUEST on each criterion from 0 to 100 using this rubric:
- relevance: addresses exactly what was asked, no off-topic content
- clarity: easy to read and understand for the stated audience
- completeness: covers all parts of the request with adequate depth
- instruction_following: obeys the stated requirements (format, length, tone, constraints)
- specificity: concrete details, examples, figures rather than generic statements
- structure: logical organisation and appropriate formatting
- consistency: no internal contradictions; consistent terminology, style and level of detail
Scoring anchors: 90-100 excellent, 70-89 good, 50-69 adequate, 30-49 weak, 0-29 very poor.
Do not reward length for its own sake. Judge only the response, not how the request was phrased.

USER REQUEST:
\"\"\"{task}\"\"\"

USER REQUIREMENTS: category={category}; audience={audience}; complexity={complexity}; tone={tone}; format={fmt}; max length={length}; extra constraints={constraints}
{reference_block}
RESPONSE:
\"\"\"{response}\"\"\"

Return ONLY a JSON object of this exact form (integers 0-100, reasons under 20 words):
{{"relevance": 0, "clarity": 0, "completeness": 0, "instruction_following": 0, "specificity": 0, "structure": 0, "consistency": 0,
 "reasons": {{"relevance": "", "clarity": "", "completeness": "", "instruction_following": "", "specificity": "", "structure": "", "consistency": ""}}}}"""


class JudgeError(Exception):
    pass


def parse_judge_output(text: str) -> tuple[Dict[str, float], Dict[str, str]]:
    obj = extract_json_object(text)
    if not obj:
        raise JudgeError("Judge did not return JSON.")
    scores = {}
    for m in METRICS:
        v = obj.get(m)
        if isinstance(v, dict):
            v = v.get("score")
        try:
            scores[m] = float(M.clamp(float(v)))
        except (TypeError, ValueError):
            raise JudgeError(f"Judge output missing a numeric score for '{m}'.")
    reasons = obj.get("reasons") if isinstance(obj.get("reasons"), dict) else {}
    return scores, {k: str(v) for k, v in reasons.items()}


# ---------------------------------------------------------------------------
# Evaluator facade
# ---------------------------------------------------------------------------
class Evaluator:
    def __init__(self, llm: Optional["LLMService"] = None, mode: str = "hybrid",
                 weights: Optional[Dict[str, float]] = None, blend: float = 0.6, judge_model: str = ""):
        self.llm = llm
        self.mode = mode if mode in ("rule", "llm", "hybrid") else "hybrid"
        self.weights = normalize_weights(weights or DEFAULT_WEIGHTS)
        self.blend = max(0.0, min(1.0, blend))
        self.judge_model = judge_model or None

    @property
    def judge_available(self) -> bool:
        return self.llm is not None and not self.llm.is_demo and self.llm.config.has_api_key()

    def _judge(self, task, resp, spec, reference) -> tuple[Dict[str, float], Dict[str, str]]:
        prompt = JUDGE_PROMPT.format(
            task=task[:4000], category=spec.category, audience=spec.audience, complexity=spec.complexity,
            tone=spec.tone, fmt=spec.output_format, length=f"{spec.max_length} words" if spec.max_length else "none",
            constraints=spec.constraints or "none",
            reference_block=f"\nREFERENCE ANSWER (for comparison):\n\"\"\"{reference[:2000]}\"\"\"\n" if reference else "",
            response=resp[:6000])
        r = self.llm.generate(prompt, temperature=0.0, max_tokens=1024, model=self.judge_model)
        try:
            return parse_judge_output(r.text)
        except JudgeError:
            # one retry with a firmer reminder
            r = self.llm.generate(prompt + "\n\nReturn valid JSON only.", temperature=0.0, max_tokens=1024, model=self.judge_model)
            return parse_judge_output(r.text)

    def evaluate(self, task: str, response: str, spec: "PromptSpec", reference: Optional[str] = None,
                 finish_reason: Optional[str] = None) -> EvaluationResult:
        """Evaluate one response. `task` is the user's ORIGINAL prompt."""
        if not response or not response.strip():
            zero = {m: 0.0 for m in METRICS}
            return EvaluationResult(zero, 0.0, "rule-based", zero, {}, {m: "Empty response." for m in METRICS})

        rule, expl, checks = rule_based_scores(task, response, spec, reference, finish_reason)
        method, llm_scores, judge_error = "rule-based", {}, None

        if self.mode in ("llm", "hybrid"):
            if not self.judge_available:
                judge_error = "LLM judge unavailable in demo mode / without an API key — rule-based scores used."
            else:
                try:
                    llm_scores, reasons = self._judge(task, response, spec, reference)
                    for m in METRICS:
                        if reasons.get(m):
                            expl[m] = f"Judge: {reasons[m]} | Rules: {expl[m]}"
                except Exception as e:  # LLMError, JudgeError, anything else
                    judge_error = f"LLM judge failed ({getattr(e, 'user_message', str(e))}) — rule-based fallback used."
                    log.warning(judge_error)

        if llm_scores:
            if self.mode == "llm":
                final, method = llm_scores, "llm-judge"
            else:
                final = {m: round(self.blend * llm_scores[m] + (1 - self.blend) * rule[m], 2) for m in METRICS}
                method = f"hybrid ({self.blend:.0%} judge / {1 - self.blend:.0%} rules)"
        else:
            final = rule
            method = "rule-based" if self.mode == "rule" else "rule-based (fallback)"

        return EvaluationResult(scores=final, overall=weighted_overall(final, self.weights), method=method,
                                rule_scores=rule, llm_scores=llm_scores, explanations=expl, checks=checks,
                                judge_error=judge_error)

    def apply_trial_consistency(self, results: List[EvaluationResult], responses: List[str]) -> List[EvaluationResult]:
        """Replace the consistency metric with cross-trial agreement when ≥2 trials exist."""
        c = consistency_from_trials(responses)
        if c is None:
            return results
        for r in results:
            r.scores["consistency"] = c
            r.explanations["consistency"] = f"Cross-trial agreement across {len(responses)} trials (mean TF-IDF similarity → {c:.0f}/100)."
            r.overall = weighted_overall(r.scores, self.weights)
        return results


def metric_table(result: EvaluationResult) -> List[dict]:
    return [{"Metric": METRIC_LABELS[m], "Score": result.scores.get(m, 0.0),
             "Rule-based": result.rule_scores.get(m), "LLM judge": result.llm_scores.get(m),
             "Why": result.explanations.get(m, "")} for m in METRICS]
