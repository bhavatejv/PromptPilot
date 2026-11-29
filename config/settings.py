"""
Central configuration for PromptPilot.

Values come from (highest priority first):
  1. Session-level overrides made on the Settings page (kept in memory only)
  2. Environment variables / the .env file
  3. The defaults defined below

API keys are NEVER written to the database, log files or exported results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List

try:  # python-dotenv is optional at import time so tests run without it
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

# --------------------------------------------------------------------------
# Paths (pathlib keeps everything Windows-compatible)
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASETS_DIR = BASE_DIR / "datasets"
EXPORTS_DIR = DATA_DIR / "exports"
SAMPLE_DATASET_PATH = DATASETS_DIR / "sample_prompts.csv"

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

DATA_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DB_PATH = Path(os.getenv("PROMPTPILOT_DB_PATH", str(DATA_DIR / "promptpilot.db")))

# --------------------------------------------------------------------------
# Domain constants
# --------------------------------------------------------------------------
TASK_CATEGORIES: List[str] = [
    "Education",
    "Coding",
    "Summarization",
    "Creative Writing",
    "Question Answering",
    "Reasoning",
    "Data Analysis",
    "Professional Writing",
    "General",
]

OUTPUT_FORMATS = ["Auto", "Paragraphs", "Bullet points", "Numbered steps", "Table",
                  "Code", "JSON", "Essay", "Email", "Short answer"]
AUDIENCES = ["General audience", "Beginners", "Students", "Professionals", "Experts", "Children"]
COMPLEXITY_LEVELS = ["Basic", "Intermediate", "Advanced"]
TONES = ["Neutral", "Formal", "Friendly", "Academic", "Persuasive", "Concise", "Enthusiastic"]

# Technique identifiers used everywhere (DB, charts, exports)
BASELINE = "original"
TECHNIQUES: Dict[str, str] = {
    "zero_shot": "Zero-Shot",
    "role_based": "Role-Based",
    "few_shot": "Few-Shot",
    "structured": "Structured",
    "chain_of_thought": "Chain-of-Thought-Inspired",
    "context_enriched": "Context-Enriched",
    "constraint_based": "Constraint-Based",
    "auto_refine": "Automatic Refinement",
}
TECHNIQUE_LABELS: Dict[str, str] = {BASELINE: "Original (baseline)", **TECHNIQUES, "edited": "Edited (manual)"}

METRICS: List[str] = [
    "relevance", "clarity", "completeness", "instruction_following",
    "specificity", "structure", "consistency",
]
METRIC_LABELS: Dict[str, str] = {
    "relevance": "Relevance",
    "clarity": "Clarity",
    "completeness": "Completeness",
    "instruction_following": "Instruction Following",
    "specificity": "Specificity",
    "structure": "Structure",
    "consistency": "Consistency",
}
DEFAULT_WEIGHTS: Dict[str, float] = {
    "relevance": 0.20,
    "clarity": 0.15,
    "completeness": 0.20,
    "instruction_following": 0.20,
    "specificity": 0.10,
    "structure": 0.10,
    "consistency": 0.05,
}

PROVIDERS = ["demo", "gemini", "openai", "ollama"]
PROVIDER_LABELS = {
    "demo": "Demo mode (no API key, simulated responses)",
    "gemini": "Google Gemini",
    "openai": "OpenAI",
    "ollama": "Ollama (local)",
}
# Suggested model names. Model catalogues change often, so the Settings page also
# accepts any custom model name and can list the models your key has access to.
SUGGESTED_MODELS: Dict[str, List[str]] = {
    "demo": ["demo-simulator"],
    "gemini": ["gemini-3.5-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite",
               "gemini-3.1-flash-lite", "gemini-2.5-flash"],
    "openai": ["gpt-5-mini", "gpt-5", "gpt-4.1-mini", "gpt-4o-mini"],
    "ollama": ["llama3.2", "llama3.1", "mistral", "qwen2.5", "gemma2"],
}

EVALUATOR_MODES = {
    "hybrid": "Hybrid (LLM judge + rule-based)",
    "rule": "Rule-based only (deterministic, free)",
    "llm": "LLM judge only (falls back to rule-based on failure)",
}

MAX_ITERATIONS_LIMIT = 3
MAX_UPLOAD_ROWS = 500
MAX_UPLOAD_BYTES = 2 * 1024 * 1024  # 2 MB
MAX_PROMPT_CHARS = 8000


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _default_provider() -> str:
    explicit = os.getenv("PROMPTPILOT_PROVIDER", "").strip().lower()
    if explicit in PROVIDERS:
        return explicit
    if os.getenv("GEMINI_API_KEY"):
        return "gemini"
    if os.getenv("OPENAI_API_KEY"):
        return "openai"
    return "demo"


@dataclass
class AppConfig:
    """Runtime configuration. Never serialise `api_key` - use `public_dict()`."""
    provider: str = field(default_factory=_default_provider)
    model: str = ""
    api_key: str = ""  # session-level key; empty means "use environment variable"
    temperature: float = field(default_factory=lambda: _env_float("PROMPTPILOT_TEMPERATURE", 0.7))
    max_tokens: int = field(default_factory=lambda: _env_int("PROMPTPILOT_MAX_TOKENS", 2048))
    timeout: int = field(default_factory=lambda: _env_int("PROMPTPILOT_TIMEOUT", 60))
    max_retries: int = 3
    # Minimum seconds between API calls. Free API tiers allow only a few requests per
    # minute; e.g. 6 s keeps you at <= 10 calls/minute. 0 = no pacing.
    request_delay: float = field(default_factory=lambda: _env_float("PROMPTPILOT_REQUEST_DELAY", 0.0))
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    weights: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    max_iterations: int = 3
    default_technique: str = "structured"
    evaluator_mode: str = "hybrid"
    llm_judge_blend: float = 0.6   # share of the LLM judge in hybrid mode
    judge_model: str = ""          # empty = same model as generator
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.model:
            self.model = os.getenv(f"{self.provider.upper()}_MODEL", "") or SUGGESTED_MODELS[self.provider][0]
        self.max_iterations = max(1, min(MAX_ITERATIONS_LIMIT, int(self.max_iterations)))

    # -- API key handling --------------------------------------------------
    def resolved_api_key(self) -> str:
        if self.api_key:
            return self.api_key.strip()
        env_name = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}.get(self.provider)
        return os.getenv(env_name, "").strip() if env_name else ""

    def has_api_key(self) -> bool:
        return self.provider in ("demo", "ollama") or bool(self.resolved_api_key())

    @property
    def is_demo(self) -> bool:
        return self.provider == "demo"

    def public_dict(self) -> dict:
        """Configuration safe to store/export (API key removed)."""
        d = asdict(self)
        d.pop("api_key", None)
        if self.provider in ("demo", "ollama"):
            d["api_key_source"] = "not required"
        else:
            d["api_key_source"] = ("session" if self.api_key else "environment") if self.has_api_key() else "none"
        return d


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Return weights that cover every metric and sum to 1.0."""
    cleaned = {m: max(0.0, float(weights.get(m, 0.0))) for m in METRICS}
    total = sum(cleaned.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {m: v / total for m, v in cleaned.items()}


def mask_secret(value: str) -> str:
    """Mask a secret for display, e.g. 'AIza...9xQ'."""
    if not value:
        return "(not set)"
    if len(value) <= 8:
        return "*" * len(value)
    return f"{value[:4]}…{value[-3:]}"
