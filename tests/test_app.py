"""Run the real Streamlit pages headlessly."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from insightflow import ui

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["home", "explorer", "cleaning", "analytics", "ask", "anomalies", "forecast", "workflow",
         "reports", "settings"]


@pytest.fixture(autouse=True)
def no_ollama(monkeypatch):
    monkeypatch.setenv("INSIGHTFLOW_OLLAMA_HOST", "http://127.0.0.1:1")


def start(sample: str | None = "SYNTHETIC · Sales with known totals") -> AppTest:
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    app.run()
    if sample:
        app.selectbox[0].set_value(sample)
        next(b for b in app.button if b.label == "Load sample").click().run()
    return app


def go(app: AppTest, page: str) -> AppTest:
    app.switch_page(f"views/{page}.py").run()
    assert not app.exception, [e.message for e in app.exception]
    return app


@pytest.mark.parametrize("sample", list(ui.SAMPLES))
def test_every_page_renders_for_every_sample(sample):
    app = start(sample)
    for page in PAGES:
        go(app, page)


@pytest.mark.parametrize("page", PAGES)
def test_pages_without_data_explain_what_to_do(page):
    go(start(None), page)


def test_ask_page_answers_and_refuses():
    app = go(start(), "ask")
    app.text_input[0].set_value("What is the total revenue?")
    app.button[0].click().run()
    assert any("105,000" in s.value for s in app.success)
    app.text_input[0].set_value("What is the profit?")
    app.button[0].click().run()
    assert any("cannot answer" in w.value for w in app.warning)
    assert not app.success


def test_cleaning_apply_and_restore():
    app = go(start("SYNTHETIC · Messy staff list (cleaning demo)"), "cleaning")
    app.multiselect[0].set_value(["Remove duplicate rows"]).run()
    next(b for b in app.button if b.label == "Apply selected operations").click().run()
    assert len(app.session_state["dataset"]["cleaned"]) == 6
    assert len(app.session_state["dataset"]["original"]) == 7
    next(b for b in app.button if b.label == "Restore original").click().run()
    assert app.session_state["dataset"]["operations"] == []


def test_workflow_then_report():
    app = go(start(), "workflow")
    assert "run" not in app.session_state
    next(b for b in app.button if b.label == "Run workflow").click().run()
    assert app.session_state["run"].ok
    assert any("AI is off" in i.value for i in app.info)
    go(app, "reports")
    assert any("Executive summary" in s.value for s in app.subheader)


def test_isolation_forest_button_and_undated_forecast():
    app = go(start(), "anomalies")
    app.button[0].click().run()
    assert not app.exception
    app = go(start("SYNTHETIC · Messy staff list (cleaning demo)"), "forecast")
    assert any("complete" in w.value for w in app.warning)


def test_uploading_files_through_the_home_page():
    app = start(None)
    content = (ROOT / "data/samples/SYNTHETIC_two_sheets.xlsx").read_bytes()
    app.file_uploader[0].set_value(("book.xlsx", content, "application/vnd.ms-excel")).run()
    app.selectbox[0].set_value("Staff")
    next(b for b in app.button if b.label == "Load file").click().run()
    assert app.session_state["dataset"]["label"] == "UPLOADED"
    assert len(app.session_state["dataset"]["original"]) == 7
    app.file_uploader[0].set_value(("bad.xlsx", b"junk", "application/vnd.ms-excel")).run()
    assert any("corrupted" in e.value for e in app.error)


def test_the_flow_line_reports_what_has_really_happened():
    from insightflow import flow
    app = start()
    go(app, "workflow")
    next(b for b in app.button if b.label == "Run workflow").click().run()
    run = app.session_state["run"]
    assert [a.status for a in run.agents] == ["completed"] * 6
    assert len(app.get("page_link")) >= len(flow.STEPS)


def test_a_question_asked_on_the_home_page_is_answered():
    app = start()
    app.text_input[0].set_value("What is the total revenue?")
    next(b for b in app.button if b.label == "Ask").click().run()
    assert not app.exception, [e.message for e in app.exception]
    assert any("105,000" in s.value for s in app.success)


def test_one_session_is_never_shown_another_sessions_results():
    """Cached results are shared between visitors, so their keys must not collide."""
    first = go(start("SYNTHETIC · Messy staff list (cleaning demo)"), "cleaning")
    theirs = first.multiselect[0].options
    second = go(start("SYNTHETIC · Sales with known totals"), "cleaning")
    assert first.session_state["dataset"]["version"] != second.session_state["dataset"]["version"]
    assert not any(option in theirs for widget in second.multiselect for option in widget.options)
