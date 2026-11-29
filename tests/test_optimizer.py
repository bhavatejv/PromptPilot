"""Tests for prompt analysis and prompt optimization."""
import pytest

from config.settings import TECHNIQUES
from core.prompt_analyzer import analyze_prompt, detect_category
from core.prompt_optimizer import (PromptSpec, generate_optimized_prompts, auto_refine, refine_with_feedback,
                                   structured, few_shot, role_based, constraint_based)


# ---------------- analysis -----------------
def test_vague_prompt_scores_low_and_lists_weaknesses():
    a = analyze_prompt("tell me something about stuff")
    assert a.quality_score < 40
    assert a.ambiguity_score > 60
    assert "ambiguity" in a.weaknesses and "unclear_output_format" in a.weaknesses
    assert a.missing_context


def test_detailed_prompt_scores_high():
    p = ("Explain recursion to beginner programming students for my exam revision. Use one everyday analogy and "
         "one short Python example, format the answer as bullet points and keep it under 200 words.")
    a = analyze_prompt(p)
    assert a.quality_score >= 80
    assert a.has_output_format and a.has_audience and a.has_constraints and a.has_context
    assert a.ambiguity_score < 30


def test_quality_score_is_sum_of_explained_checks():
    a = analyze_prompt("Write a poem about rain")
    assert a.quality_score == pytest.approx(sum(c.points for c in a.checks))
    assert all(c.explanation for c in a.checks)
    assert sum(c.max_points for c in a.checks) == 100


@pytest.mark.parametrize("prompt,cat", [
    ("Write a Python function to sort a list", "Coding"),
    ("Summarize this article in three key points", "Summarization"),
    ("Write a short story about a dragon", "Creative Writing"),
])
def test_category_detection(prompt, cat):
    assert detect_category(prompt)[0] == cat


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        analyze_prompt("   ")
    with pytest.raises(ValueError):
        PromptSpec(prompt="").validate()


# ---------------- optimization -----------------
def test_all_techniques_generated_and_keep_original_task(spec):
    res = generate_optimized_prompts(spec)
    assert set(res) == set(TECHNIQUES)
    for t, op in res.items():
        assert op.technique == t
        assert "recursion" in op.prompt.lower()
        assert op.rationale
        assert op.prompt_quality is not None


def test_optimized_prompts_score_higher_than_original(spec):
    base = analyze_prompt(spec.prompt).quality_score
    res = generate_optimized_prompts(spec)
    assert all(op.prompt_quality >= base for op in res.values())


def test_structured_has_all_sections(spec):
    text = structured(spec).prompt
    for section in ("### Role", "### Task", "### Context", "### Constraints", "### Output Format"):
        assert section in text
    assert "200 words" in text


def test_role_and_fewshot_and_constraints(spec):
    assert role_based(spec).prompt.startswith("You are ")
    fs = few_shot(spec).prompt
    assert "Example 1:" in fs and fs.rstrip().endswith("Output:")
    spec.constraints = "include an example; avoid jargon"
    cb = constraint_based(spec).prompt
    assert "User rule: include an example" in cb and "User rule: avoid jargon" in cb


def test_select_subset_and_unknown_technique(spec):
    assert list(generate_optimized_prompts(spec, ["zero_shot"])) == ["zero_shot"]
    with pytest.raises(ValueError):
        generate_optimized_prompts(spec, ["magic"])


def test_auto_refine_improves_and_respects_iteration_limit(spec):
    hist = auto_refine(spec, max_iterations=3)
    assert hist[0].iteration == 0 and hist[0].prompt == spec.prompt
    assert len(hist) <= 4
    scores = [h.prompt_quality for h in hist]
    assert scores == sorted(scores)            # never gets worse
    assert scores[-1] > scores[0]
    assert len(auto_refine(spec, max_iterations=99)) <= 4   # hard limit of 3


def test_auto_refine_uses_llm_and_falls_back(spec):
    good_llm = lambda p: ("Explain recursion to beginners for my exam. Use bullet points, include one Python example "
                          "and keep it under 200 words.")
    hist = auto_refine(spec, max_iterations=1, llm=good_llm)
    assert "LLM rewrite" in hist[1].rationale

    def broken(p):
        raise RuntimeError("API down")
    hist = auto_refine(spec, max_iterations=1, llm=broken)
    assert "rule-based" in hist[1].rationale


def test_refine_with_feedback_targets_weakest_metrics(spec):
    scores = {"relevance": 90, "clarity": 85, "completeness": 40, "instruction_following": 88,
              "specificity": 30, "structure": 80, "consistency": 90}
    step = refine_with_feedback(spec.prompt, spec, scores, iteration=1)
    assert "concrete examples" in step.prompt        # specificity fix
    assert "Cover every part" in step.prompt         # completeness fix
    assert step.iteration == 1
