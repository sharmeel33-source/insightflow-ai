"""The online mode against a stand-in for Cloudflare. Nothing here uses the network."""
import io
import json
import urllib.error
from datetime import datetime, timedelta, timezone

import pytest
from streamlit.testing.v1 import AppTest

from insightflow import cloud, interpret, llm, nlq, ui

from test_app import ROOT, go, start

CREDS = ("a" * 32, "test-token-value-that-must-never-appear")
PLAN = {"answerable": True, "intent": "total", "number_column": "Revenue", "aggregation": "sum",
        "group_by": None, "filters": [], "order": "highest", "limit": 10, "frequency": "Monthly"}


def response(content, shape="choices", tokens=(1000, 200)):
    usage = {"prompt_tokens": tokens[0], "completion_tokens": tokens[1]}
    if shape == "choices":
        return {"success": True, "result": {"usage": usage,
                                            "choices": [{"message": {"content": content}}]}}
    return {"success": True, "result": {"usage": usage, "response": content}}


class Service:
    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def __call__(self, account, token, body, timeout):
        self.bodies.append(body)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def http_error(status, code=0):
    body = io.BytesIO(json.dumps({"errors": [{"code": code, "message": CREDS[1]}]}).encode())
    return urllib.error.HTTPError("https://example.invalid", status, "x", {}, body)


@pytest.fixture
def service(monkeypatch):
    def install(*replies):
        stub = Service(*replies)
        monkeypatch.setattr(cloud, "_post", stub)
        monkeypatch.setattr(cloud, "credentials", lambda: CREDS)
        return stub
    return install


@pytest.mark.parametrize("content, shape", [
    (json.dumps(PLAN), "choices"), ("```json\n" + json.dumps(PLAN) + "\n```", "choices"),
    ("<think>hmm {no}</think>" + json.dumps(PLAN), "choices"), (PLAN, "response"),
])
def test_reply_shapes_are_read(service, content, shape):
    service(response(content, shape))
    assert cloud.ask("prompt", {}, creds=CREDS) == PLAN


def test_the_online_prompt_contains_no_row_values(service, model, database):
    stub = service(response(json.dumps(PLAN)))
    plan = interpret.interpret("How much money came in altogether?", model,
                               lambda p, s: cloud.ask(p, s, creds=CREDS), private=True)
    assert nlq.execute(plan, model, database).verified
    sent = json.dumps(stub.bodies)
    for column in ["Region", "Product", "Customer"]:
        if column not in model.frame:
            continue
        for value in model.frame[column].dropna().unique():
            assert str(value) not in sent, value
    assert "Region" in sent and CREDS[1] not in sent


def test_refused_extras_are_dropped_and_retried(service):
    stub = service(http_error(400), response(json.dumps(PLAN)))
    assert cloud.ask("prompt", {}, creds=CREDS) == PLAN
    assert "response_format" in stub.bodies[0] and "response_format" not in stub.bodies[1]


@pytest.mark.parametrize("error, text", [
    (http_error(429, 3036), "allowance is used up"), (http_error(401), "rejected"),
    (http_error(410, 5028), "retired"), (http_error(429, 3040), "busy"),
    (urllib.error.URLError(CREDS[1]), "could not be reached"),
])
def test_failures_are_explained_without_the_token(service, error, text):
    service(error)
    with pytest.raises(cloud.Unavailable, match=text) as caught:
        cloud.ask("prompt", {}, creds=CREDS)
    assert CREDS[1] not in str(caught.value) and caught.value.__cause__ is None


def test_a_refused_request_is_not_charged_but_a_lost_one_is(service):
    service(http_error(410, 5028))
    with pytest.raises(cloud.Unavailable):
        cloud.ask("prompt", {}, creds=CREDS)
    assert cloud.usage_today()["neurons"] == 0
    service(urllib.error.URLError("timeout"))
    with pytest.raises(cloud.Unavailable):
        cloud.ask("prompt", {}, creds=CREDS)
    assert cloud.usage_today()["neurons"] > 0


def test_a_reply_that_is_not_json_does_not_switch_the_service_off(service):
    service(response("I think the answer is 5"))
    with pytest.raises(llm.LLMError) as caught:
        cloud.ask("prompt", {}, creds=CREDS)
    assert not isinstance(caught.value, cloud.Unavailable)


def saved_count(calls=0, neurons=0.0, days_ago=0):
    """A count left on disk by an app that has been running, so the full allowance applies."""
    day = datetime.now(timezone.utc).date() - timedelta(days=days_ago)
    cloud._write(cloud.STORE / "online_usage.json",
                 {"day": day.isoformat(), "calls": calls, "neurons": neurons})


def test_visitor_and_daily_limits(service, monkeypatch):
    saved_count()
    stub = service(response(json.dumps(PLAN)))
    visitor = {"calls": 0}
    for number in range(cloud.VISITOR_CALLS):
        cloud.ask(f"prompt {number}", {}, creds=CREDS, visitor=visitor)
    with pytest.raises(cloud.Unavailable, match="this visit"):
        cloud.ask("one more", {}, creds=CREDS, visitor=visitor)
    monkeypatch.setattr(cloud, "DAILY_CALLS", cloud.VISITOR_CALLS)
    with pytest.raises(cloud.Unavailable, match="daily limit"):
        cloud.ask("another visitor", {}, creds=CREDS, visitor={})
    assert len(stub.bodies) == cloud.VISITOR_CALLS
    cloud._MEMORY.clear()  # a restart keeps the count, because it is on disk
    assert cloud.usage_today()["calls"] == cloud.VISITOR_CALLS


def test_the_neuron_budget_stays_below_the_free_allowance(service):
    saved_count()
    service(response(json.dumps(PLAN), tokens=(3000, cloud.MAX_TOKENS)))
    assert cloud.DAILY_NEURONS < 10_000
    with pytest.raises(cloud.Unavailable, match="daily limit"):
        for number in range(1000):
            cloud.ask("x" * 9000 + str(number), {}, creds=CREDS)  # about 3,000 tokens
    assert cloud.usage_today()["neurons"] <= cloud.DAILY_NEURONS


def test_a_lost_count_gives_a_small_allowance_until_the_next_day(service):
    stub = service(response(json.dumps(PLAN), tokens=(100, 20)))  # small, so calls run out first
    assert cloud.usage_today()["call_limit"] == cloud.RESTART_CALLS < cloud.DAILY_CALLS
    for number in range(cloud.RESTART_CALLS):
        cloud.ask(f"prompt {number}", {}, creds=CREDS, visitor={})
    with pytest.raises(cloud.Unavailable, match="daily limit"):
        cloud.ask("one more", {}, creds=CREDS, visitor={})
    assert len(stub.bodies) == cloud.RESTART_CALLS
    cloud._MEMORY.clear()  # restarting again does not lift the small allowance
    assert cloud.usage_today()["call_limit"] == cloud.RESTART_CALLS


def test_the_full_allowance_returns_the_next_day(service, monkeypatch):
    saved_count(calls=cloud.RESTART_CALLS, days_ago=1)
    assert cloud.usage_today()["call_limit"] == cloud.DAILY_CALLS
    assert cloud.usage_today()["calls"] == 0
    cloud._MEMORY.clear()
    (cloud.STORE / "online_usage.json").unlink()
    monkeypatch.setattr(cloud, "_write", lambda path, value: None)  # hosting that cannot save
    cloud._MEMORY.update(day="2000-01-01", calls=5, neurons=1.0, partial=True)
    assert cloud.usage_today()["call_limit"] == cloud.DAILY_CALLS


def test_sample_answers_are_cached_and_uploads_are_not(service, tmp_path):
    stub = service(response(json.dumps(PLAN)))
    cache = tmp_path / "cache.json"
    cloud.ask("same", {}, creds=CREDS, cache=cache)
    cloud.ask("same", {}, creds=CREDS, cache=cache)
    assert len(stub.bodies) == 1 and CREDS[1] not in cache.read_text()
    cloud.ask("same", {}, creds=CREDS)
    cloud.ask("same", {}, creds=CREDS)
    assert len(stub.bodies) == 3


@pytest.mark.parametrize("secrets", [
    {}, {"CLOUDFLARE_ACCOUNT_ID": "", "CLOUDFLARE_API_TOKEN": ""},
    {"CLOUDFLARE_ACCOUNT_ID": "../x", "CLOUDFLARE_API_TOKEN": CREDS[1]},
    {"CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": "bad\ntoken-with-a-newline-inside"},
])
def test_missing_or_malformed_secrets_mean_not_configured(monkeypatch, secrets):
    import importlib.util
    import streamlit
    spec = importlib.util.spec_from_file_location("insightflow.cloud_fresh", ROOT / "insightflow/cloud.py")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    monkeypatch.setattr(streamlit, "secrets", secrets)
    assert fresh.credentials() is None


def test_the_example_secrets_file_is_empty_and_the_real_one_is_ignored():
    example = (ROOT / ".streamlit/secrets.toml.example").read_text()
    assert 'CLOUDFLARE_ACCOUNT_ID = ""' in example and 'CLOUDFLARE_API_TOKEN = ""' in example
    assert ".streamlit/secrets.toml" in (ROOT / ".gitignore").read_text()


def ask(app: AppTest, question: str) -> AppTest:
    app.text_input[0].set_value(question)
    next(b for b in app.button if b.label == "Answer").click().run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def mode(app: AppTest):
    return next(r for r in app.radio if r.label == "AI mode")


def active(app: AppTest) -> str:
    kind, name = app.session_state["ai_choice"], cloud.MODEL
    return f"{kind} {name}" if kind == ui.ONLINE else kind


def test_without_any_model_the_mode_is_no_ai():
    app = go(start(), "ask")
    assert mode(app).value == ui.NO_AI and "No AI" in active(app)


def test_online_mode_is_shown_and_answers(service):
    service(response(json.dumps(PLAN)))
    app = go(start(), "ask")
    assert mode(app).value == ui.ONLINE and cloud.MODEL in active(app)
    ask(app, "How much money came in altogether?")
    assert any("105,000" in s.value for s in app.success)
    assert any("online model interpreted" in i.value for i in app.info)


def test_changing_mode_clears_the_previous_answer(service):
    service(response(json.dumps(PLAN)))
    app = ask(go(start(), "ask"), "How much money came in altogether?")
    assert app.success
    mode(app).set_value(ui.NO_AI).run()
    assert not app.success and not any("interpreted" in i.value for i in app.info)


def test_a_failing_service_switches_to_no_ai_with_a_message(service):
    service(http_error(429, 3036))
    app = ask(go(start(), "ask"), "How much money came in altogether?")
    assert mode(app).value == ui.NO_AI and "No AI" in active(app)
    assert any("Switched to No AI" in e.value and "allowance" in e.value for e in app.error)
    ask(app, "What is the total revenue?")
    assert any("105,000" in s.value for s in app.success)


def test_an_uploaded_file_needs_consent_before_anything_is_sent(service):
    stub = service(response(json.dumps(PLAN)))
    app = start(None)
    content = (ROOT / "data/samples/SYNTHETIC_sales.csv").read_bytes()
    app.file_uploader[0].set_value(("mine.csv", content, "text/csv")).run()
    next(b for b in app.button if b.label == "Load file").click().run()
    go(app, "ask")
    assert not app.checkbox[0].value
    ask(app, "How much money came in altogether?")
    assert not stub.bodies and any("Tick the box" in i.value for i in app.info)
    app.checkbox[0].set_value(True).run()
    ask(app, "How much money came in altogether?")
    assert len(stub.bodies) == 1 and any("105,000" in s.value for s in app.success)


def test_choosing_no_ai_sends_nothing(service):
    stub = service(response(json.dumps(PLAN)))
    app = go(start(), "ask")
    mode(app).set_value(ui.NO_AI).run()
    ask(app, "How much money came in altogether?")
    assert not stub.bodies and app.warning


def test_online_explanation_goes_through_the_critic(service):
    sentences = {"sentences": [{"finding": "F1", "text": "Total Revenue is 999,999."}]}
    service(response(json.dumps(sentences)))
    app = go(start(), "workflow")
    next(b for b in app.button if b.label == "Run workflow").click().run()
    next(b for b in app.button if b.label == "Generate explanation").click().run()
    approved, rejected = app.session_state["llm_claims"]
    assert not approved and len(rejected) == 1
