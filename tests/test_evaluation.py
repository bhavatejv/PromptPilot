"""Tests for evaluation metrics, weighted scoring, LLM judge parsing and fallback."""
import json

import pytest

from config.settings import AppConfig, METRICS, DEFAULT_WEIGHTS, normalize_weights
from core.evaluation_engine import (Evaluator, weighted_overall, parse_judge_output, JudgeError, instruction_checks,
                                    consistency_from_trials, rule_based_scores)
from core.llm_service import LLMResponse, RateLimitError
from core.prompt_optimizer import PromptSpec
from utils import metrics as M

GOOD = """## Recursion explained

Recursion is when a function calls itself to solve a smaller version of the same problem.

- **Base case:** the condition that stops the recursion, for example n == 0.
- **Recursive case:** the function calls itself with a smaller input such as n - 1.

For example, factorial(5) = 5 × factorial(4), and so on until factorial(0) = 1.

In summary, recursion splits a problem into smaller copies of itself."""


def test_default_weights_sum_to_one():
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


def test_weighted_overall_math():
    scores = {m: 100.0 for m in METRICS}
    assert weighted_overall(scores) == pytest.approx(100.0)
    scores = {m: 0.0 for m in METRICS}
    scores["relevance"] = 100.0
    assert weighted_overall(scores) == pytest.approx(20.0)          # relevance weight 20 %
    custom = {m: 0 for m in METRICS}
    custom["clarity"] = 3
    custom["relevance"] = 1
    s = {m: 0.0 for m in METRICS}
    s["clarity"] = 80.0
    assert weighted_overall(s, custom) == pytest.approx(60.0)       # 3/4 of 80


def test_normalize_weights_handles_zero_and_negative():
    assert normalize_weights({m: 0 for m in METRICS}) == DEFAULT_WEIGHTS
    w = normalize_weights({"relevance": -5, "clarity": 1})
    assert w["relevance"] == 0 and w["clarity"] == pytest.approx(1.0)


def test_nlp_metrics_basic_properties():
    assert M.tfidf_cosine("the cat sat on the mat", "the cat sat on the mat") == pytest.approx(1.0, abs=1e-6)
    assert M.tfidf_cosine("", "anything") == 0.0
    assert M.rouge_l_f1("a b c d", "a b c d") == pytest.approx(1.0)
    assert M.rouge_l_f1("a b", "c d") == 0.0
    assert M.flesch_reading_ease("The cat sat. The dog ran.") > M.flesch_reading_ease(
        "Notwithstanding considerable epistemological uncertainty, institutional arrangements necessitate deliberation.")
    assert M.keyword_coverage("explain recursion", "recursion explained simply") == pytest.approx(1.0)
    assert M.mean_pairwise_similarity(["only one"]) is None


def test_rule_scores_in_range_and_good_beats_bad():
    spec = PromptSpec("Explain recursion", "Education", max_length=200)
    good, _, _ = rule_based_scores(spec.prompt, GOOD, spec)
    bad, _, _ = rule_based_scores(spec.prompt, "Stuff happens in various ways etc", spec)
    for s in (good, bad):
        assert all(0 <= v <= 100 for v in s.values())
    assert weighted_overall(good) > weighted_overall(bad) + 15


def test_instruction_checks_format_and_length():
    spec = PromptSpec("List tips", output_format="Bullet points", max_length=20)
    checks = {c["check"]: c["passed"] for c in instruction_checks("- one\n- two\n- three", spec)}
    assert checks["Uses bullet points"] and checks["Within 20 words (+10% tolerance)"]
    long_text = " ".join(["word"] * 50)
    checks = {c["check"]: c["passed"] for c in instruction_checks(long_text, spec)}
    assert not checks["Uses bullet points"] and not checks["Within 20 words (+10% tolerance)"]


def test_json_format_check():
    spec = PromptSpec("give json", output_format="JSON", max_length=0)
    ok = {c["check"]: c["passed"] for c in instruction_checks('```json\n{"a": 1}\n```', spec)}
    assert ok["Output is valid JSON"]


def test_parse_judge_output_valid_and_invalid():
    payload = {m: 80 for m in METRICS}
    payload["relevance"] = 150                      # clamped to 100
    payload["reasons"] = {"relevance": "on topic"}
    scores, reasons = parse_judge_output("Here you go:\n```json\n" + json.dumps(payload) + "\n```")
    assert scores["relevance"] == 100 and scores["clarity"] == 80 and reasons["relevance"] == "on topic"
    with pytest.raises(JudgeError):
        parse_judge_output("I think it's good.")
    with pytest.raises(JudgeError):
        parse_judge_output(json.dumps({"relevance": 50}))


class FakeLLM:
    """Minimal stand-in for LLMService used by the evaluator."""
    def __init__(self, text=None, exc=None):
        self.config = AppConfig(provider="gemini", api_key="test-key")
        self.is_demo = False
        self.text, self.exc, self.calls = text, exc, 0

    def generate(self, prompt, **kw):
        self.calls += 1
        if self.exc:
            raise self.exc
        return LLMResponse(self.text, "gemini", "fake", 0.1)


def test_hybrid_blend_math():
    spec = PromptSpec("Explain recursion", "Education", max_length=200)
    llm = FakeLLM(json.dumps({m: 50 for m in METRICS}))
    ev = Evaluator(llm, mode="hybrid", blend=0.5).evaluate(spec.prompt, GOOD, spec)
    for m in METRICS:
        assert ev.scores[m] == pytest.approx(0.5 * 50 + 0.5 * ev.rule_scores[m], abs=0.01)
    assert ev.method.startswith("hybrid") and ev.is_estimate


def test_judge_failure_falls_back_to_rules():
    spec = PromptSpec("Explain recursion", "Education")
    ev = Evaluator(FakeLLM(exc=RateLimitError("429")), mode="llm").evaluate(spec.prompt, GOOD, spec)
    assert ev.method == "rule-based (fallback)"
    assert ev.scores == ev.rule_scores and "Rate limit" in ev.judge_error


def test_malformed_judge_retried_once_then_fallback():
    llm = FakeLLM("not json at all")
    spec = PromptSpec("Explain recursion")
    ev = Evaluator(llm, mode="hybrid").evaluate(spec.prompt, GOOD, spec)
    assert llm.calls == 2 and ev.method == "rule-based (fallback)"


def test_demo_mode_never_uses_judge():
    from core.llm_service import LLMService
    llm = LLMService(AppConfig(provider="demo"))
    ev = Evaluator(llm, mode="hybrid").evaluate("Explain recursion", GOOD, PromptSpec("Explain recursion"))
    assert ev.llm_scores == {} and "demo" in ev.judge_error


def test_empty_response_scores_zero():
    ev = Evaluator(None, mode="rule").evaluate("x", "", PromptSpec("x"))
    assert ev.overall == 0


def test_cross_trial_consistency():
    same = consistency_from_trials([GOOD, GOOD, GOOD])
    diff = consistency_from_trials([GOOD, "Bananas are yellow fruit grown in the tropics."])
    assert same == pytest.approx(100.0) and diff < 30
    assert consistency_from_trials([GOOD]) is None
