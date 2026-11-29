"""
End-to-end UI tests using Streamlit's official testing framework (AppTest).
Skipped automatically if Streamlit/Plotly are not installed.
"""
import os

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("plotly")

APP = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
PAGES = ["🏠 Home Dashboard", "✨ Prompt Optimizer", "⚖️ Prompt Comparison", "🧪 Experiments",
         "🗂️ Dataset Management", "📊 Analytics", "📚 Prompt Library", "⚙️ Settings", "ℹ️ About Project"]


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMPTPILOT_DB_PATH", str(tmp_path / "ui.db"))
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, app.exception


def test_demo_optimizer_workflow(app):
    app.sidebar.radio[0].set_value("✨ Prompt Optimizer").run()
    app.text_area(key="opt_prompt").set_value("Explain recursion").run()
    next(b for b in app.button if "Analyze" in b.label).click().run()
    assert not app.exception
    next(b for b in app.button if "Optimize, generate" in b.label).click().run()
    assert not app.exception
    assert any("Recommended" in m.value for m in app.markdown)
