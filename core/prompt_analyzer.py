"""
Prompt Analysis Engine (Module 2).

Analyses a prompt with transparent, rule-based checks so every point of the
score can be explained in a viva. No LLM is needed, which makes analysis fast,
free and deterministic.

Quality score (0-100) = sum of points from 7 checks:
    Clear task instruction (action verb) ....... 20
    Adequate length / detail .................... 15
    Context or background ...................... 15
    Output format specified .................... 15
    Target audience specified .................. 10
    Constraints specified ...................... 15
    Low use of vague words ..................... 10
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from config.settings import TASK_CATEGORIES
from core.prompt_templates import (
    ACTION_VERBS, AUDIENCE_KEYWORDS, CATEGORY_KEYWORDS, CONSTRAINT_KEYWORDS,
    FORMAT_KEYWORDS, VAGUE_TERMS, CATEGORY_DEFAULT_FORMAT,
)

WORD_RE = re.compile(r"[A-Za-z0-9+#']+")

# Weakness codes are used by the optimizer/refinement loop.
WEAKNESS_DESCRIPTIONS = {
    "poor_task_definition": "No clear instruction verb (e.g. explain, write, list) - the task is not well defined.",
    "too_short": "The prompt is very short, so the model has to guess details.",
    "missing_context": "No background or purpose is given.",
    "unclear_output_format": "The desired output format is not specified.",
    "no_audience": "The target audience is not specified.",
    "lack_of_constraints": "No constraints (length, scope, style, must/avoid rules) are given.",
    "ambiguity": "The prompt contains vague words or unclear references.",
}


@dataclass
class Check:
    name: str
    points: float
    max_points: float
    passed: bool
    explanation: str


@dataclass
class PromptAnalysis:
    prompt: str
    word_count: int
    sentence_count: int
    detected_category: str
    category_confidence: float
    intent: str
    action_verbs: List[str]
    has_clear_instruction: bool
    has_context: bool
    has_output_format: bool
    has_audience: bool
    has_constraints: bool
    vague_terms: List[str]
    detected_constraints: List[str]
    detected_audience: Optional[str]
    expected_output: str
    ambiguity_score: float
    specificity_score: float
    quality_score: float
    checks: List[Check] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    missing_context: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def quality_band(self) -> str:
        if self.quality_score >= 75:
            return "Strong"
        if self.quality_score >= 50:
            return "Moderate"
        return "Weak"


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text or "")]


def _contains_phrase(text_lower: str, phrase: str) -> bool:
    """Whole-word / whole-phrase match."""
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text_lower) is not None


def detect_category(prompt: str) -> tuple[str, float]:
    """Keyword voting. Returns (category, confidence 0-1)."""
    text = (prompt or "").lower()
    scores: Dict[str, int] = {}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        hits = sum(1 for k in keywords if _contains_phrase(text, k))
        if hits:
            scores[cat] = hits
    if not scores:
        return "General", 0.0
    best = max(scores, key=scores.get)
    confidence = scores[best] / sum(scores.values())
    return best, round(confidence, 2)


def _sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if p.strip()]


def analyze_prompt(prompt: str, category: Optional[str] = None) -> PromptAnalysis:
    """Analyse a prompt and return a fully explained PromptAnalysis."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Prompt is empty.")

    text = prompt.lower()
    words = tokenize(prompt)
    wc = len(words)
    sentences = _sentences(prompt)

    detected_cat, confidence = detect_category(prompt)
    if category and category in TASK_CATEGORIES and category != "General":
        final_cat = category
    else:
        final_cat = detected_cat

    verbs = [v for v in ACTION_VERBS if _contains_phrase(text, v)]
    is_question = prompt.rstrip().endswith("?") or (words[:1] and words[0] in
                  {"what", "why", "how", "who", "when", "where", "which", "can", "could", "is", "are", "does", "do"})
    has_instruction = bool(verbs) or bool(is_question)

    format_hits = [k for k in FORMAT_KEYWORDS if _contains_phrase(text, k)]
    audience_hits = [k for k in AUDIENCE_KEYWORDS if _contains_phrase(text, k)]
    constraint_hits = [k for k in CONSTRAINT_KEYWORDS if _contains_phrase(text, k)]
    numbers = re.findall(r"\b\d+\b", prompt)
    # Count only "standalone" vague words; very common words like "it" count only at the start.
    vague = [t for t in VAGUE_TERMS if t not in ("it", "this", "that", "about") and _contains_phrase(text, t)]
    if words and words[0] in ("it", "this", "that"):
        vague.append(words[0] + " (unclear reference)")

    context_markers = ["because", "so that", "context", "background", "i am", "i'm", "we are", "our",
                       "my ", "for my", "in order to", "the goal", "purpose", "given", "based on", ":"]
    has_context = wc >= 25 or any(m in text for m in context_markers)

    # ---------------------------- checks -----------------------------------
    checks: List[Check] = []
    checks.append(Check(
        "Clear task instruction", 20 if verbs else (12 if is_question else 0), 20, has_instruction,
        f"Instruction verbs found: {', '.join(verbs[:5])}." if verbs else
        ("Phrased as a question, but no explicit instruction verb." if is_question else
         "No action verb such as 'explain', 'write' or 'list' was found."),
    ))
    length_pts = 15 if wc >= 20 else (10 if wc >= 12 else (5 if wc >= 6 else 0))
    checks.append(Check("Adequate detail", length_pts, 15, wc >= 12,
                        f"{wc} words. 20+ words earns full points; under 6 earns none."))
    checks.append(Check("Context / purpose", 15 if has_context else 0, 15, has_context,
                        "Background or purpose is present." if has_context else
                        "No background or purpose (e.g. 'for my exam', 'because…', 'given…')."))
    checks.append(Check("Output format", 15 if format_hits else 0, 15, bool(format_hits),
                        f"Format cues: {', '.join(format_hits[:4])}." if format_hits else
                        "No format requested (e.g. bullet points, table, 200 words)."))
    checks.append(Check("Target audience", 10 if audience_hits else 0, 10, bool(audience_hits),
                        f"Audience cues: {', '.join(audience_hits[:3])}." if audience_hits else
                        "No audience mentioned (e.g. 'for beginners')."))
    cons_pts = 15 if (len(constraint_hits) >= 2 or (constraint_hits and numbers)) else (8 if (constraint_hits or numbers) else 0)
    checks.append(Check("Constraints", cons_pts, 15, cons_pts > 0,
                        f"Constraint cues: {', '.join((constraint_hits + numbers)[:5])}." if cons_pts else
                        "No constraints such as length limits, must/avoid rules or scope."))
    vague_pts = max(0, 10 - 4 * len(vague))
    checks.append(Check("Low vagueness", vague_pts, 10, len(vague) == 0,
                        f"Vague terms: {', '.join(vague)} (−4 each)." if vague else "No vague terms detected."))

    quality = round(sum(c.points for c in checks), 1)

    # Specificity: how precisely the request is described (0-100).
    specificity = (
        min(wc / 30.0, 1.0) * 30
        + (15 if format_hits else 0)
        + (15 if audience_hits else 0)
        + min(len(constraint_hits), 3) * 8
        + (10 if numbers else 0)
        - min(len(vague) * 6, 24)
    )
    specificity = round(max(0.0, min(100.0, specificity)), 1)

    # Ambiguity: how much the model must guess (0 = unambiguous, 100 = very ambiguous).
    ambiguity = 100.0
    ambiguity -= 25 if verbs else (12 if is_question else 0)
    ambiguity -= 15 if format_hits else 0
    ambiguity -= 10 if audience_hits else 0
    ambiguity -= 15 if constraint_hits or numbers else 0
    ambiguity -= 15 if has_context else 0
    ambiguity -= 10 if wc >= 12 else 0
    ambiguity += min(len(vague) * 6, 24)
    ambiguity = round(max(0.0, min(100.0, ambiguity)), 1)

    # ---------------------------- weaknesses --------------------------------
    weaknesses: List[str] = []
    if not verbs:
        weaknesses.append("poor_task_definition")
    if wc < 12:
        weaknesses.append("too_short")
    if not has_context:
        weaknesses.append("missing_context")
    if not format_hits:
        weaknesses.append("unclear_output_format")
    if not audience_hits:
        weaknesses.append("no_audience")
    if cons_pts == 0:
        weaknesses.append("lack_of_constraints")
    if vague:
        weaknesses.append("ambiguity")
    missing = [WEAKNESS_DESCRIPTIONS[w] for w in weaknesses]

    main_verb = verbs[0] if verbs else ("answer" if is_question else "respond to")
    topic = " ".join(prompt.split()[:12])
    intent = f"The user wants the model to {main_verb} ({final_cat.lower()} task): \"{topic}{'…' if len(prompt.split()) > 12 else ''}\""

    if format_hits:
        expected = f"Output shaped by the requested format ({', '.join(format_hits[:3])})."
    else:
        expected = f"Not specified. Suggested: {CATEGORY_DEFAULT_FORMAT.get(final_cat, CATEGORY_DEFAULT_FORMAT['General'])}"

    return PromptAnalysis(
        prompt=prompt,
        word_count=wc,
        sentence_count=len(sentences),
        detected_category=final_cat,
        category_confidence=confidence if final_cat == detected_cat else 1.0,
        intent=intent,
        action_verbs=verbs,
        has_clear_instruction=has_instruction,
        has_context=has_context,
        has_output_format=bool(format_hits),
        has_audience=bool(audience_hits),
        has_constraints=cons_pts > 0,
        vague_terms=vague,
        detected_constraints=constraint_hits + numbers,
        detected_audience=audience_hits[0] if audience_hits else None,
        expected_output=expected,
        ambiguity_score=ambiguity,
        specificity_score=specificity,
        quality_score=quality,
        checks=checks,
        weaknesses=weaknesses,
        missing_context=missing,
    )
