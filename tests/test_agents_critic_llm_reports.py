import dataclasses
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import openpyxl
import pandas as pd
import pytest
from conftest import load_sample
from pypdf import PdfReader

from insightflow import agents, llm, reporting
from insightflow.critic import Critic


@pytest.fixture(scope="module")
def run(sales):
    return agents.run_workflow(sales, "Focus on Product")


def test_all_six_agents_complete_with_real_outputs(run):
    assert [a.agent for a in run.agents] == [name for name, _ in agents.PIPELINE]
    assert run.ok and all(a.summary for a in run.agents)
    assert run.plan and run.quality and run.findings and run.approved and run.report
    assert not run.rejected
    assert run.plan[1]["columns"][0] == "Product"  # the objective moved it forward
    text = " ".join(c.text for c in run.approved)
    assert "105,000" in text and "2024-06" in text and "Gamma" in text


def test_messy_and_undated_data_still_complete():
    assert agents.run_workflow(load_sample("SYNTHETIC_messy_staff.csv")).ok
    undated = agents.run_workflow(pd.DataFrame({"colour": list("abab"), "weight": [1, 2, 3, 4]}))
    assert undated.ok and undated.forecast is None
    assert "forecast" not in [s["operation"] for s in undated.plan]


def test_a_failing_agent_is_reported_and_later_agents_are_skipped(sales):
    class Broken:
        task = "fails"

        def run(self, run, frame):
            raise RuntimeError("boom")

    pipeline = agents.PIPELINE[:2] + [("Analyst Agent", Broken)] + agents.PIPELINE[3:]
    result = agents.run_workflow(sales, agents=pipeline)
    assert [a.status for a in result.agents] == ["completed", "completed", "failed",
                                                 "skipped", "skipped", "skipped"]
    assert "boom" in result.agents[2].error and result.report is None


@pytest.mark.parametrize("text, reason", [
    ("Total Revenue is 106,000.", "106,000"),
    ("Total Revenue is 105,000 across 7 countries.", "7"),
    ("Total Revenue is 105,000 because of marketing.", "because"),
    ("Revenue will reach 105,000.", "will"),
])
def test_critic_rejects_fabrications(run, text, reason):
    finding = next(f for f in run.findings if f.title == "Total Revenue")
    verdict = Critic(run.findings).check(agents.Claim(text, finding.id, "statistical"))
    assert verdict and reason in verdict


def test_critic_rejects_unknown_findings_and_accepts_supported_claims(run):
    critic = Critic(run.findings)
    finding = next(f for f in run.findings if f.title == "Total Revenue")
    assert critic.check(agents.Claim("Total Revenue is 105,000.", "F999", "x"))
    assert critic.check(agents.Claim("Total Revenue is 105,000.", finding.id, "x")) is None


def test_critic_recompute_catches_a_tampered_number(sales):
    class Tamper(agents.AnalystAgent):
        def run(self, run, frame):
            summary = super().run(run, frame)
            finding = next(f for f in run.findings if f.title == "Total Revenue")
            # As if the analysis itself had calculated the wrong number.
            finding.atoms = [dataclasses.replace(finding.atoms[0], value=999_999.0)]
            sql, parameters, _ = finding.checks[0]
            finding.checks = [(sql, parameters, 999_999.0)]
            finding.statement = "Total Revenue is 999,999."
            return summary

    pipeline = [(n, Tamper if n == "Analyst Agent" else c) for n, c in agents.PIPELINE]
    result = agents.run_workflow(sales, agents=pipeline)
    assert result.ok
    assert any("SQL gives" in reason for _, reason in result.rejected)
    assert "999,999" not in json.dumps(result.report["sections"])


def test_exports(run):
    pdf = PdfReader(io.BytesIO(reporting.to_pdf(run.report)))
    assert "105,000" in "".join(page.extract_text() for page in pdf.pages)
    book = openpyxl.load_workbook(io.BytesIO(reporting.to_excel(run.report)))
    assert {"Report", "Data issues", "Columns", "Forecast values", "Statements"} <= set(book.sheetnames)
    csv = reporting.to_csv(run.report["tables"]["Statements"]).decode("utf-8-sig")
    assert csv.startswith("type,finding,statement")
    hostile = pd.DataFrame({"=x": ["=1+1", "ok"]})
    assert reporting.sanitize(hostile).to_dict("list") == {"'=x": ["'=1+1", "ok"]}


def test_llm_host_must_be_local(monkeypatch):
    monkeypatch.setenv("INSIGHTFLOW_OLLAMA_HOST", "http://example.com:11434")
    with pytest.raises(llm.LLMError, match="local"):
        llm.host()
    assert llm.status()["running"] is False


def test_status_when_nothing_is_listening(monkeypatch):
    monkeypatch.setenv("INSIGHTFLOW_OLLAMA_HOST", "http://127.0.0.1:1")
    assert llm.status()["running"] is False


@pytest.fixture
def stub_server(monkeypatch, run):
    """A STUB of Ollama's HTTP API with a canned reply. No language model is involved."""
    total = next(f for f in run.findings if f.title == "Total Revenue").id
    sentences = [("Total Revenue came to 105,000.", total), ("Total Revenue was 500,000.", total),
                 ("Total Revenue rose because of adverts.", total), ("This cites nothing.", "")]
    reply = "<think>999</think>" + json.dumps(
        {"sentences": [{"finding": f, "text": t} for t, f in sentences]})

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self._send({"models": [{"name": "stub"}]})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self._send({"response": reply})

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("INSIGHTFLOW_OLLAMA_HOST", f"http://127.0.0.1:{server.server_port}")
    yield
    server.shutdown()


def test_llm_output_is_filtered_by_the_critic_with_a_stub(stub_server, run):
    assert llm.status() == {"running": True, "models": ["stub"], "error": ""}
    approved, rejected = llm.explain(run, "stub")
    assert [c.text.rstrip(".") for c in approved] == ["Total Revenue came to 105,000"]
    assert len(rejected) == 3
    report = reporting.build_report(run, approved)
    assert any("local LLM" in title for title, _ in report["sections"])


def test_model_runs_on_the_processor_unless_asked(monkeypatch):
    monkeypatch.delenv("INSIGHTFLOW_LLM_GPU", raising=False)
    assert llm.options()["num_gpu"] == 0 and llm.options()["temperature"] == 0
    monkeypatch.setenv("INSIGHTFLOW_LLM_GPU", "1")
    assert "num_gpu" not in llm.options()
