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


def upload(mark: str) -> AppTest:
    """A visitor with their own file, every name in it carrying `mark`."""
    rows = [f"2024-{1 + i % 12:02d}-01,{mark}PROD{i % 4},{mark}ZONE{i % 3},{5 + i % 4}" for i in range(60)]
    content = "\n".join([f"Order Date,{mark}Product,{mark}Region,{mark}Value", *rows, rows[0]])
    app = start(None)
    app.file_uploader[0].set_value((f"{mark}.csv", content.encode(), "text/csv")).run()
    next(b for b in app.button if b.label == "Load file").click().run()
    return app


def everything_shown(app: AppTest) -> str:
    """The text of every element on the current page, including table contents."""
    parts = []

    def walk(node):
        for child in getattr(node, "children", {}).values():
            walk(child)
        if not getattr(node, "children", None):
            value = getattr(node, "proto", None)
            parts.append(str(value))
            if node.__class__.__name__ == "Dataframe":
                parts.append(node.value.to_string())

    walk(app._tree)
    return "\n".join(parts)


def test_two_visitors_never_see_each_others_data():
    visitors = {"ALPHA": upload("ALPHA"), "BETA": upload("BETA")}
    for page in PAGES:  # turn and turn about, so both are active at once
        for mark, app in visitors.items():
            go(app, page)
            if page == "workflow":
                next(b for b in app.button if b.label == "Run workflow").click().run()
            other = "BETA" if mark == "ALPHA" else "ALPHA"
            assert other not in everything_shown(app), (mark, page)
    for mark, app in visitors.items():
        assert mark in everything_shown(go(app, "explorer"))


def test_no_shared_cache_holds_a_visitors_data():
    """Streamlit's caches are shared by all visitors. Only the local model status may use one."""
    cached = {f"{path.name}" for path in [*ROOT.glob("insightflow/*.py"), *ROOT.glob("views/*.py")]
              if "@st.cache" in path.read_text(encoding="utf-8")}
    assert cached == {"ui.py"}
    assert (ROOT / "insightflow" / "ui.py").read_text(encoding="utf-8").count("@st.cache") == 1


def test_each_agents_output_can_be_opened_from_the_flow_line():
    app = go(start(), "workflow")
    next(b for b in app.button if b.label == "Run workflow").click().run()
    shown = everything_shown(go(app, "home"))
    for agent in app.session_state["run"].agents:
        assert agent.summary in shown, agent.agent


def test_the_local_model_is_not_offered_without_ollama():
    app = start(None)
    modes = next(r for r in app.radio if r.label == "AI mode").options
    assert "Local (Ollama)" not in modes and "No AI" in modes


def test_the_real_sample_says_it_leaves_out_uk_sales_and_shows_gbp():
    app = start("REAL · Online Retail II, non-UK extract (UCI)")
    assert any("leaves out all United Kingdom sales" in c.value for c in app.caption)
    go(app, "ask")
    app.text_input[0].set_value("top three countries by revenue")
    next(b for b in app.button if b.label == "Answer").click().run()
    assert any("Ireland (EIRE) (GBP 610,244.27)" in s.value for s in app.success)
    assert list(app.dataframe[0].value.columns) == ["Country", "Total Revenue (GBP)", "Number of rows"]
