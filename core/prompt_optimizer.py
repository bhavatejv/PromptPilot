"""
Prompt Optimization Engine (Module 3).

Each prompting technique is a small, readable function:

    original prompt + user preferences (PromptSpec)  --technique-->  optimized prompt

Techniques A-G are template-based transformations (deterministic, explainable).
Technique H (Automatic Refinement) is an iterative loop:
    analyse -> find weaknesses -> apply targeted fixes -> re-analyse   (max 3 iterations)
It can optionally ask an LLM to rewrite the prompt; if that fails it falls back to
the rule-based fixes, so it always works (including demo mode).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, List, Optional

from config.settings import TECHNIQUES, MAX_ITERATIONS_LIMIT, METRIC_LABELS
from core.prompt_analyzer import analyze_prompt, WEAKNESS_DESCRIPTIONS
from core.prompt_templates import (
    ROLES, CATEGORY_CONTEXT, CATEGORY_DEFAULT_FORMAT, FORMAT_INSTRUCTIONS,
    FEW_SHOT_EXAMPLES, COT_INSTRUCTION,
)


@dataclass
class PromptSpec:
    """Everything the user told us about the task (Module 1 input)."""
    prompt: str
    category: str = "General"
    output_format: str = "Auto"
    audience: str = "General audience"
    complexity: str = "Intermediate"
    tone: str = "Neutral"
    max_length: int = 300          # words; 0 = no limit
    constraints: str = ""

    def validate(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ValueError("Please enter a prompt.")
        if len(self.prompt) > 8000:
            raise ValueError("Prompt is too long (maximum 8000 characters).")
        if self.max_length < 0:
            raise ValueError("Maximum length cannot be negative.")


@dataclass
class OptimizedPrompt:
    technique: str
    prompt: str
    rationale: str
    iteration: int = 0
    changes: List[str] = field(default_factory=list)
    prompt_quality: Optional[float] = None  # analyzer score of the optimized prompt

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Small helpers that turn user preferences into instruction sentences
# ---------------------------------------------------------------------------
def _clean(prompt: str) -> str:
    return re.sub(r"\s+", " ", prompt.strip())


def format_instruction(spec: PromptSpec) -> str:
    if spec.output_format and spec.output_format != "Auto":
        return FORMAT_INSTRUCTIONS.get(spec.output_format, f"Format the answer as: {spec.output_format}.")
    return CATEGORY_DEFAULT_FORMAT.get(spec.category, CATEGORY_DEFAULT_FORMAT["General"])


def length_instruction(spec: PromptSpec) -> str:
    return f"Keep the response under {spec.max_length} words." if spec.max_length else "Use as much length as needed, but no padding."


def audience_instruction(spec: PromptSpec) -> str:
    return f"The target audience is {spec.audience.lower()}; pitch the explanation at a {spec.complexity.lower()} level."


def tone_instruction(spec: PromptSpec) -> str:
    return f"Use a {spec.tone.lower()} tone."


def user_constraints(spec: PromptSpec) -> List[str]:
    if not spec.constraints:
        return []
    parts = re.split(r"[\n;]+", spec.constraints)
    return [p.strip(" -•") for p in parts if p.strip(" -•")]


def _role(spec: PromptSpec) -> str:
    return ROLES.get(spec.category, ROLES["General"])


# ---------------------------------------------------------------------------
# A-G: template-based techniques
# ---------------------------------------------------------------------------
def zero_shot(spec: PromptSpec) -> OptimizedPrompt:
    """A. A clear, direct instruction without examples."""
    p = _clean(spec.prompt)
    analysis = analyze_prompt(p, spec.category)
    task = p if analysis.action_verbs else f"Respond to the following request: {p}"
    text = f"{task}\n\n{format_instruction(spec)} {length_instruction(spec)}"
    return OptimizedPrompt("zero_shot", text,
                           "States the task as one clear instruction and adds the expected format and length, without examples.",
                           changes=["Clarified the instruction", "Added output format", "Added length limit"])


def role_based(spec: PromptSpec) -> OptimizedPrompt:
    """B. Assign an expert persona suited to the task category."""
    role = _role(spec)
    text = (f"You are {role}.\n\n{_clean(spec.prompt)}\n\n"
            f"{audience_instruction(spec)} {tone_instruction(spec)} {length_instruction(spec)}")
    return OptimizedPrompt("role_based", text,
                           f"Gives the model an expert identity ('{role.split(' who ')[0]}') so it adopts that expertise and vocabulary.",
                           changes=["Added expert role", "Added audience & tone", "Added length limit"])


def few_shot(spec: PromptSpec) -> OptimizedPrompt:
    """C. Show worked examples of the desired style/format before the task."""
    examples = FEW_SHOT_EXAMPLES.get(spec.category, FEW_SHOT_EXAMPLES["General"])
    blocks = [f"Example {i}:\nInput: {ex['input']}\nOutput:\n{ex['output']}" for i, ex in enumerate(examples, 1)]
    text = ("Follow the style, structure and level of detail shown in the example(s) below.\n\n"
            + "\n\n".join(blocks)
            + f"\n\nNow complete the following task in the same style.\nInput: {_clean(spec.prompt)}\n"
            + f"({length_instruction(spec)})\nOutput:")
    return OptimizedPrompt("few_shot", text,
                           f"Provides {len(examples)} demonstration(s) so the model can imitate the expected format (in-context learning).",
                           changes=[f"Added {len(examples)} example(s)", "Added input/output pattern"])


def structured(spec: PromptSpec) -> OptimizedPrompt:
    """D. Organise the prompt into labelled sections."""
    cons = [length_instruction(spec), tone_instruction(spec), "Stay focused on the task; do not add unrelated information."]
    cons += user_constraints(spec)
    text = (
        f"### Role\nYou are {_role(spec)}.\n\n"
        f"### Task\n{_clean(spec.prompt)}\n\n"
        f"### Context\n{CATEGORY_CONTEXT.get(spec.category, CATEGORY_CONTEXT['General'])} "
        f"Audience: {spec.audience} ({spec.complexity} level).\n\n"
        f"### Constraints\n" + "\n".join(f"- {c}" for c in cons) + "\n\n"
        f"### Output Format\n{format_instruction(spec)}"
    )
    return OptimizedPrompt("structured", text,
                           "Separates role, task, context, constraints and output format into labelled sections so nothing is missed.",
                           changes=["Role section", "Task section", "Context section", "Constraints section", "Output format section"])


def chain_of_thought(spec: PromptSpec) -> OptimizedPrompt:
    """E. Encourage stepwise problem solving with a concise justification."""
    text = f"{_clean(spec.prompt)}\n\n{COT_INSTRUCTION}\n\n{format_instruction(spec)} {length_instruction(spec)}"
    return OptimizedPrompt("chain_of_thought", text,
                           "Asks the model to decompose the problem and present key steps plus a concise justification (no hidden reasoning requested).",
                           changes=["Added step-by-step instruction", "Requested labelled final answer"])


def context_enriched(spec: PromptSpec) -> OptimizedPrompt:
    """F. Add background and make the user's objective explicit."""
    text = (
        f"Background: {CATEGORY_CONTEXT.get(spec.category, CATEGORY_CONTEXT['General'])}\n"
        f"Audience: {spec.audience} at a {spec.complexity.lower()} level.\n"
        f"Objective: Produce a {spec.category.lower()} response that fully satisfies the request below and is useful to this audience.\n\n"
        f"Request: {_clean(spec.prompt)}\n\n{length_instruction(spec)}"
    )
    return OptimizedPrompt("context_enriched", text,
                           "Adds background, audience and an explicit objective so the model understands why the answer is needed.",
                           changes=["Added background", "Added audience", "Stated objective"])


def constraint_based(spec: PromptSpec) -> OptimizedPrompt:
    """G. Add explicit, checkable rules."""
    rules = [
        f"Length: {length_instruction(spec)}",
        f"Format: {format_instruction(spec)}",
        f"Tone: {tone_instruction(spec)}",
        f"Audience: written for {spec.audience.lower()}.",
        "Scope: answer only what is asked; do not include unrelated information.",
        "Accuracy: if something is uncertain, say so instead of guessing.",
    ] + [f"User rule: {c}" for c in user_constraints(spec)]
    text = f"{_clean(spec.prompt)}\n\nYou must follow these requirements:\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1))
    return OptimizedPrompt("constraint_based", text,
                           f"Adds {len(rules)} explicit, verifiable rules (length, format, tone, scope, accuracy).",
                           changes=[f"Added {len(rules)} explicit rules"])


# ---------------------------------------------------------------------------
# H: Automatic refinement (iterative)
# ---------------------------------------------------------------------------
RULE_FIXES: Dict[str, Callable[[PromptSpec], str]] = {
    "poor_task_definition": lambda s: "Task: respond clearly and directly to the request above.",
    "too_short": lambda s: f"Context: {CATEGORY_CONTEXT.get(s.category, CATEGORY_CONTEXT['General'])}",
    "missing_context": lambda s: f"Purpose: the goal is a {s.category.lower()} answer that is useful to the reader.",
    "unclear_output_format": lambda s: f"Format: {format_instruction(s)}",
    "no_audience": lambda s: f"Audience: the target audience is {s.audience.lower()} ({s.complexity.lower()} level).",
    "lack_of_constraints": lambda s: f"Constraints: {length_instruction(s)} Stay focused on the request and avoid unrelated content.",
    "ambiguity": lambda s: "Be specific: use concrete examples, facts or figures instead of general statements.",
}

# Fixes driven by weak *response* metrics (feedback from the evaluator).
METRIC_FIXES: Dict[str, str] = {
    "relevance": "Focus strictly on the exact question asked; every paragraph must relate to it.",
    "clarity": "Use short sentences and plain language; define any technical term the first time it appears.",
    "completeness": "Cover every part of the request; finish with a short summary of the key points.",
    "instruction_following": "Follow every formatting and length requirement exactly.",
    "specificity": "Include concrete examples, numbers or named facts rather than generalities.",
    "structure": "Organise the answer with headings or numbered/bulleted lists.",
    "consistency": "Keep terminology, formatting and level of detail consistent throughout.",
}

LLM_REWRITE_TEMPLATE = """You are an expert prompt engineer. Improve the user's prompt so that a language model will produce a better answer.

Original prompt:
\"\"\"{prompt}\"\"\"

Known weaknesses to fix:
{weaknesses}

Task preferences: category={category}; audience={audience}; tone={tone}; output format={fmt}; max length={length}.

Rules:
- Keep the user's original intent and topic exactly.
- Do not answer the prompt yourself.
- Return ONLY the improved prompt text, with no preamble or explanation."""


def _apply_rule_fixes(prompt: str, spec: PromptSpec, weaknesses: List[str]) -> tuple[str, List[str]]:
    additions, changes = [], []
    for w in weaknesses:
        fix = RULE_FIXES.get(w)
        if fix:
            line = fix(spec)
            if line not in prompt:
                additions.append(line)
                changes.append(f"Fixed '{w.replace('_', ' ')}'")
    if not additions:
        return prompt, []
    return prompt.rstrip() + "\n\n" + "\n".join(additions), changes


def _llm_rewrite(prompt: str, spec: PromptSpec, problems: List[str], llm: Callable[[str], str]) -> Optional[str]:
    meta = LLM_REWRITE_TEMPLATE.format(
        prompt=prompt, weaknesses="\n".join(f"- {p}" for p in problems) or "- (none detected; make it clearer and more specific)",
        category=spec.category, audience=spec.audience, tone=spec.tone,
        fmt=spec.output_format, length=spec.max_length or "no limit")
    try:
        out = (llm(meta) or "").strip().strip('"').strip()
    except Exception:  # LLM failure -> caller falls back to rules
        return None
    # Basic sanity checks on the rewrite
    if len(out) < 10 or out.startswith("[DEMO"):
        return None
    return out


def auto_refine(spec: PromptSpec, max_iterations: int = 3, llm: Optional[Callable[[str], str]] = None,
                target_quality: float = 90.0) -> List[OptimizedPrompt]:
    """
    Iteratively improve the prompt using the analyzer as the objective function.
    Returns the full history: element 0 is the original prompt (iteration 0).
    An iteration is kept only if it does not lower the prompt quality score.
    """
    max_iterations = max(1, min(MAX_ITERATIONS_LIMIT, int(max_iterations)))
    current = _clean(spec.prompt)
    analysis = analyze_prompt(current, spec.category)
    history = [OptimizedPrompt("auto_refine", current, "Original prompt (starting point).", 0,
                               [], analysis.quality_score)]

    for it in range(1, max_iterations + 1):
        if analysis.quality_score >= target_quality and not analysis.weaknesses:
            break
        candidate, changes, method = None, [], "rule-based"
        if llm is not None:
            problems = [WEAKNESS_DESCRIPTIONS[w] for w in analysis.weaknesses]
            candidate = _llm_rewrite(current, spec, problems, llm)
            if candidate:
                method, changes = "LLM rewrite", ["LLM rewrote the prompt to fix: " + ", ".join(analysis.weaknesses or ["clarity"])]
        if not candidate:
            candidate, changes = _apply_rule_fixes(current, spec, analysis.weaknesses)
        if not changes or candidate == current:
            break
        new_analysis = analyze_prompt(candidate, spec.category)
        if new_analysis.quality_score < analysis.quality_score:
            # Reject regressions (and stop: the rule fixes would not change anything new).
            candidate, changes = _apply_rule_fixes(current, spec, analysis.weaknesses)
            if candidate == current:
                break
            new_analysis = analyze_prompt(candidate, spec.category)
            method = "rule-based (LLM rewrite rejected)"
        history.append(OptimizedPrompt(
            "auto_refine", candidate,
            f"Iteration {it} ({method}): quality {analysis.quality_score:.0f} → {new_analysis.quality_score:.0f}.",
            it, changes, new_analysis.quality_score))
        current, analysis = candidate, new_analysis
    return history


def refine_with_feedback(prompt: str, spec: PromptSpec, metric_scores: Dict[str, float],
                         llm: Optional[Callable[[str], str]] = None, n_weakest: int = 2,
                         iteration: int = 1) -> OptimizedPrompt:
    """
    One step of response-feedback refinement: look at the weakest evaluation metrics
    of the last response and add targeted instructions (a lightweight version of the
    'textual gradient' idea from Pryzant et al., 2023).
    """
    weakest = sorted((m for m in metric_scores if m in METRIC_FIXES), key=lambda m: metric_scores[m])[:n_weakest]
    problems = [f"Low {METRIC_LABELS[m]} ({metric_scores[m]:.0f}/100) in the last response" for m in weakest]
    if llm is not None:
        rewritten = _llm_rewrite(prompt, spec, problems, llm)
        if rewritten:
            return OptimizedPrompt("auto_refine", rewritten,
                                   f"Iteration {iteration}: LLM rewrite targeting " + ", ".join(METRIC_LABELS[m] for m in weakest),
                                   iteration, problems, analyze_prompt(rewritten, spec.category).quality_score)
    additions = [METRIC_FIXES[m] for m in weakest if METRIC_FIXES[m] not in prompt]
    new_prompt = prompt.rstrip() + ("\n\nAdditional requirements:\n" + "\n".join(f"- {a}" for a in additions) if additions else "")
    return OptimizedPrompt("auto_refine", new_prompt,
                           f"Iteration {iteration}: rule-based fixes targeting " + ", ".join(METRIC_LABELS[m] for m in weakest),
                           iteration, problems, analyze_prompt(new_prompt, spec.category).quality_score)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
TECHNIQUE_FUNCTIONS: Dict[str, Callable[[PromptSpec], OptimizedPrompt]] = {
    "zero_shot": zero_shot,
    "role_based": role_based,
    "few_shot": few_shot,
    "structured": structured,
    "chain_of_thought": chain_of_thought,
    "context_enriched": context_enriched,
    "constraint_based": constraint_based,
}


def generate_optimized_prompts(spec: PromptSpec, techniques: Optional[List[str]] = None,
                               max_iterations: int = 3, llm: Optional[Callable[[str], str]] = None
                               ) -> Dict[str, OptimizedPrompt]:
    """Generate one optimized prompt per requested technique."""
    spec.validate()
    techniques = techniques or list(TECHNIQUES.keys())
    unknown = [t for t in techniques if t not in TECHNIQUES]
    if unknown:
        raise ValueError(f"Unknown technique(s): {', '.join(unknown)}")
    results: Dict[str, OptimizedPrompt] = {}
    for t in techniques:
        if t == "auto_refine":
            history = auto_refine(spec, max_iterations=max_iterations, llm=llm)
            final = history[-1]
            final.rationale = (f"Automatically refined over {len(history) - 1} iteration(s). " + final.rationale) if len(history) > 1 \
                else "Prompt already strong; no refinement needed."
            results[t] = final
        else:
            op = TECHNIQUE_FUNCTIONS[t](spec)
            op.prompt_quality = analyze_prompt(op.prompt, spec.category).quality_score
            results[t] = op
    return results
