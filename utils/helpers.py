"""General helper functions: logging with secret redaction, validation, text utilities."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"(?:AIza|AQ\.)[0-9A-Za-z\-_.]{20,}"),  # Google API keys (old AIza and new AQ. format)
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),           # OpenAI-style keys
    re.compile(r"(?i)(api[_-]?key|authorization|x-goog-api-key)(\s*[=:]\s*)(?:bearer\s+)?([^\s&\"',]+)"),
    re.compile(r"(?i)\b(bearer)(\s+)([^\s&\"',]+)"),
]


def redact(text: Any) -> str:
    """Remove anything that looks like an API key from a string."""
    s = str(text)
    s = SECRET_PATTERNS[0].sub("[REDACTED]", s)
    s = SECRET_PATTERNS[1].sub("[REDACTED]", s)
    for pat in SECRET_PATTERNS[2:]:
        s = pat.sub(lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", s)
    return s


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = ()
        return True


def get_logger(name: str = "promptpilot") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        handler.addFilter(RedactingFilter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def short_hash(text: str, n: int = 10) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def truncate(text: str, n: int = 120) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def word_count(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text or ""))


def safe_json_loads(text: str, default: Any = None) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def extract_json_object(text: str) -> dict | None:
    """Find the first JSON object in an LLM reply (handles ```json fences and extra prose)."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for c in candidates:
        obj = safe_json_loads(c)
        if isinstance(obj, dict):
            return obj
    return None


def pct_change(new: float, base: float) -> float | None:
    if base is None or new is None or base == 0:
        return None
    return (new - base) / abs(base) * 100.0
