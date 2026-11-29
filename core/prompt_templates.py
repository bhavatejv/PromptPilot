"""
Prompt templates and knowledge used by the optimizer.

Everything here is plain data so students can read and modify it easily.
Each prompting technique is a function in prompt_optimizer.py that combines the
user's prompt with the data below.
"""
from __future__ import annotations

from typing import Dict, List

# Expert role assigned by the Role-Based technique, per task category.
ROLES: Dict[str, str] = {
    "Education": "an experienced university professor and patient teacher who explains ideas with clear examples",
    "Coding": "a senior software engineer who writes clean, well-documented, tested code",
    "Summarization": "a professional editor who writes accurate, concise summaries without adding new information",
    "Creative Writing": "an award-winning creative writer with a vivid but controlled style",
    "Question Answering": "a careful subject-matter expert who gives accurate, direct answers and states uncertainty honestly",
    "Reasoning": "a logician and problem-solving coach who works through problems systematically",
    "Data Analysis": "a senior data analyst who explains findings with numbers, assumptions and caveats",
    "Professional Writing": "an experienced business communication consultant",
    "General": "a knowledgeable, helpful assistant",
}

# Background context added by the Context-Enriched technique.
CATEGORY_CONTEXT: Dict[str, str] = {
    "Education": "The goal is genuine understanding, not memorisation. Build from fundamentals to the main idea and connect it to a real-world example.",
    "Coding": "The code will be read and maintained by other developers, so correctness, readability, edge cases and brief documentation matter.",
    "Summarization": "The reader has limited time and needs the key points, the main conclusion and any important numbers, faithful to the source.",
    "Creative Writing": "The piece should feel original and engaging, with a clear beginning, middle and end and concrete sensory details.",
    "Question Answering": "The reader needs a correct, direct answer first, followed by a short justification. Accuracy matters more than length.",
    "Reasoning": "The reader wants to verify the answer, so the logic should be transparent and each step should follow from the previous one.",
    "Data Analysis": "The reader will make decisions from this analysis, so state assumptions, use concrete figures and mention limitations.",
    "Professional Writing": "The text represents a professional; it must be polite, clear, action-oriented and appropriate for a workplace.",
    "General": "Provide a helpful, accurate and well-organised response that fully addresses the request.",
}

# Default output-format instruction per category (used when the user chose "Auto").
CATEGORY_DEFAULT_FORMAT: Dict[str, str] = {
    "Education": "Use short headings, an explanation, one worked example and a 3-point recap.",
    "Coding": "Provide the code in a fenced code block, followed by a short explanation and an example usage.",
    "Summarization": "Give a one-sentence overview followed by 3-5 bullet points.",
    "Creative Writing": "Write in flowing prose paragraphs.",
    "Question Answering": "Start with a one-sentence direct answer, then give a brief explanation.",
    "Reasoning": "Present numbered steps followed by a clearly labelled final answer.",
    "Data Analysis": "Use a short summary, a table or bullet list of findings, and a 'Limitations' note.",
    "Professional Writing": "Use a clear subject/opening, short paragraphs and a call to action.",
    "General": "Use clear paragraphs and bullet points where helpful.",
}

FORMAT_INSTRUCTIONS: Dict[str, str] = {
    "Paragraphs": "Write the answer in well-structured paragraphs.",
    "Bullet points": "Format the answer as bullet points.",
    "Numbered steps": "Format the answer as numbered steps.",
    "Table": "Present the key information in a Markdown table.",
    "Code": "Provide the solution in a fenced code block with brief comments.",
    "JSON": "Return only valid JSON.",
    "Essay": "Write a structured essay with an introduction, body paragraphs and a conclusion.",
    "Email": "Write it as an email with a subject line, greeting, body and sign-off.",
    "Short answer": "Answer briefly in no more than three sentences.",
}

# Demonstrations for the Few-Shot technique. They illustrate the *style and format*
# of a good answer; they are deliberately on a different topic from the user's task.
FEW_SHOT_EXAMPLES: Dict[str, List[Dict[str, str]]] = {
    "Education": [
        {"input": "Explain what photosynthesis is.",
         "output": "**Definition:** Photosynthesis is how plants turn light energy into chemical energy (glucose).\n"
                   "**How it works:** Leaves absorb sunlight with chlorophyll; water and carbon dioxide are converted into glucose and oxygen.\n"
                   "**Example:** A sunflower growing towards light is maximising photosynthesis.\n"
                   "**Recap:** 1) light in, 2) CO2 + water used, 3) glucose + oxygen out."},
    ],
    "Coding": [
        {"input": "Write a Python function that checks whether a string is a palindrome.",
         "output": "```python\ndef is_palindrome(text: str) -> bool:\n    \"\"\"Return True if text reads the same forwards and backwards (ignoring case and spaces).\"\"\"\n"
                   "    cleaned = ''.join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```\n"
                   "**Explanation:** Non-alphanumeric characters are removed, then the string is compared with its reverse.\n"
                   "**Example:** `is_palindrome('Race car')` returns `True`."},
    ],
    "Summarization": [
        {"input": "Summarise: 'The city council approved a new cycling lane network costing $4 million. Construction starts in March and will take 18 months. Supporters expect fewer traffic accidents; some shop owners worry about parking.'",
         "output": "**Overview:** The council approved a $4M cycling lane network, starting in March for 18 months.\n"
                   "- Goal: improve road safety and reduce accidents\n- Timeline: March start, ~18 months\n- Concern: shop owners fear reduced parking"},
    ],
    "Creative Writing": [
        {"input": "Write a two-sentence story about a lighthouse.",
         "output": "Every night for forty years, Mara climbed the lighthouse stairs to light a lamp that no ship needed anymore. "
                   "On the night she finally stayed home, a small boat lost in the fog circled the dark coast, searching for the light that had always been there."},
    ],
    "Question Answering": [
        {"input": "What is the boiling point of water at sea level?",
         "output": "**Answer:** 100 °C (212 °F).\n**Why:** At sea-level atmospheric pressure (1 atm), water's vapour pressure equals the surrounding pressure at 100 °C. At higher altitudes the boiling point is lower."},
    ],
    "Reasoning": [
        {"input": "If 3 pens cost $6, how much do 7 pens cost?",
         "output": "1. Price per pen = $6 / 3 = $2.\n2. Cost of 7 pens = 7 × $2 = $14.\n**Final answer:** $14."},
    ],
    "Data Analysis": [
        {"input": "Monthly sales were 120, 135, 150, 90. What do you notice?",
         "output": "**Summary:** Sales grew steadily for three months, then fell sharply.\n"
                   "| Month | Sales | Change |\n|---|---|---|\n| 1 | 120 | – |\n| 2 | 135 | +12.5% |\n| 3 | 150 | +11.1% |\n| 4 | 90 | −40.0% |\n"
                   "**Limitations:** Four data points cannot establish a trend; seasonality is unknown."},
    ],
    "Professional Writing": [
        {"input": "Write a short email asking a colleague for the project report.",
         "output": "**Subject:** Request: Q3 project report\n\nHi Priya,\n\nCould you please share the Q3 project report by Thursday? I need it to prepare Friday's client update.\n\nThank you,\nArjun"},
    ],
    "General": [
        {"input": "Give tips for better sleep.",
         "output": "- **Keep a schedule:** go to bed and wake up at the same time daily.\n- **Limit screens:** avoid phones 30–60 minutes before bed.\n- **Watch caffeine:** avoid it after early afternoon."},
    ],
}

# Category detection keywords used by the analyzer when no category is given.
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Coding": ["code", "function", "python", "java", "javascript", "program", "algorithm", "bug", "debug",
               "sql", "api", "class", "script", "compile", "c++", "implement", "regex"],
    "Summarization": ["summarize", "summarise", "summary", "tl;dr", "condense", "key points", "brief overview"],
    "Creative Writing": ["story", "poem", "creative", "fiction", "character", "novel", "lyrics", "narrative", "plot"],
    "Reasoning": ["solve", "puzzle", "logic", "prove", "calculate", "how many", "deduce", "riddle", "step by step"],
    "Data Analysis": ["data", "dataset", "analyze", "analyse", "trend", "statistics", "chart", "csv", "average", "correlation"],
    "Professional Writing": ["email", "letter", "resume", "cover letter", "proposal", "memo", "linkedin", "report for"],
    "Education": ["explain", "teach", "learn", "student", "lesson", "concept", "understand", "what is"],
    "Question Answering": ["who", "when", "where", "which", "what year", "capital of", "how does"],
}

ACTION_VERBS = [
    "explain", "write", "create", "generate", "list", "describe", "summarize", "summarise", "compare",
    "analyze", "analyse", "solve", "calculate", "design", "draft", "translate", "classify", "evaluate",
    "build", "implement", "outline", "define", "identify", "give", "provide", "suggest", "recommend",
    "convert", "debug", "fix", "prove", "plan", "review", "rewrite", "improve", "teach", "show", "find",
]

VAGUE_TERMS = [
    "something", "stuff", "things", "thing", "some", "etc", "whatever", "anything", "good", "nice",
    "better", "best", "a bit", "kind of", "sort of", "maybe", "it", "this", "that", "about",
]

FORMAT_KEYWORDS = [
    "bullet", "list", "table", "json", "steps", "numbered", "paragraph", "essay", "email", "code block",
    "markdown", "headings", "format", "outline", "csv", "words", "sentences", "points",
]

AUDIENCE_KEYWORDS = [
    "beginner", "student", "child", "kid", "expert", "professional", "manager", "audience", "reader",
    "non-technical", "class", "grade", "developer", "engineer", "customer", "for a", "for my",
]

CONSTRAINT_KEYWORDS = [
    "must", "should", "only", "avoid", "without", "limit", "maximum", "minimum", "at least", "at most",
    "under", "no more than", "exactly", "within", "don't", "do not", "include", "exclude",
]

# Text used by the Chain-of-Thought-inspired technique. It asks for a structured,
# concise justification rather than hidden reasoning.
COT_INSTRUCTION = (
    "Approach this systematically: break the problem into smaller parts and address them in a logical order. "
    "In your answer, show the key steps briefly and then give a clearly labelled final answer. "
    "Provide a concise justification of the answer rather than a long internal monologue."
)
