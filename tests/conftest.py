import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def no_api_keys(monkeypatch):
    """Tests never use real API keys or the network."""
    for k in ("GEMINI_API_KEY", "OPENAI_API_KEY", "PROMPTPILOT_PROVIDER"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def db(tmp_path):
    from database.db import Database
    return Database(tmp_path / "test.db")


@pytest.fixture
def demo_cfg():
    from config.settings import AppConfig
    return AppConfig(provider="demo", evaluator_mode="rule")


@pytest.fixture
def spec():
    from core.prompt_optimizer import PromptSpec
    return PromptSpec(prompt="Explain recursion", category="Education", audience="Beginners", max_length=200)
