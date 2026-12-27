"""Six agents with separate jobs and structured hand-offs.

They are ordinary Python classes run in sequence, not language models. Only the
optional narrative step can use a local LLM, and the Critic checks its output.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import analytics, anomaly, forecasting, profiling, semantic
from .cleaning import suggest
from .critic import Critic
from .database import TABLE, Database, quote
from .formatting import number


@dataclass
class Finding:
    id: str
    kind: str      # overview | kpi | group | trend | correlation | anomaly | forecast | quality
    title: str
    statement: str
    facts: dict    # every number or label the statement is allowed to use
    check: dict | None = None  # how the Critic can recompute the headline with SQL


@dataclass
class Claim:
    text: str
    finding_id: str
    category: str  # "statistical" | "rule-based recommendation" | "LLM explanation"


@dataclass
class AgentResult:
    agent: str
    task: str
    status: str = "not run"  # completed | failed | skipped | not run
    summary: str = ""
    seconds: float = 0.0
    error: str = ""
    details: list[str] = field(default_factory=list)


@dataclass
class Run:
    objective: str
    agents: list[AgentResult]
    model: semantic.Model | None = None
    quality: dict | None = None
    plan: list[dict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    approved: list[Claim] = field(default_factory=list)
    rejected: list[tuple[Claim, str]] = field(default_factory=list)
    report: dict | None = None
    forecast: dict | None = None
    proposals: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(a.status == "completed" for a in self.agents)


class Planner:
    task = "Read the metadata and choose which analyses suit this data."

    def run(self, run: Run, frame: pd.DataFrame) -> str:
        run.model = model = semantic.build(frame)
        steps = [{"operation": "quality", "columns": list(frame.columns),
                  "reason": "Every analysis depends on data quality."}]
        if model.primary:
            steps.append({"operation": "kpi", "columns": list(model.measures),
                          "reason": f"Numeric measures found; '{model.primary}' is the main one."})
            for dimension in analytics.default_dimensions(model):
                steps.append({"operation": "group", "columns": [dimension, model.primary],
                              "reason": f"'{dimension}' has few enough values to compare."})
        if len(model.measures) > 1:
            steps.append({"operation": "correlation", "columns": list(model.measures),
                          "reason": "Two or more numeric columns."})
        if model.date and model.primary:
            for operation in ("trend", "anomaly", "forecast"):
                steps.append({"operation": operation, "columns": [model.date, model.primary],
                              "reason": f"'{model.date}' gives a time axis."})
        text = run.objective.lower()
        named = [c for c in frame.columns if c.lower() in text]
        if named:  # the stated objective moves matching steps to the front
            steps.sort(key=lambda s: (s["operation"] != "quality", not set(named) & set(s["columns"])))
        run.plan = steps
        return (f"{len(steps)} steps planned; {len(model.measures)} measures, "
                f"{len(model.dimensions)} dimensions, date column: {model.date or 'none'}.")


class DataAgent:
    task = "Profile quality, list problems and propose (not apply) cleaning."

    def run(self, run: Run, frame: pd.DataFrame) -> str:
        run.quality = report = profiling.profile(frame)
        run.proposals = suggest(frame, report)
        if len(run.model.frame) != len(frame):
            raise ValueError("Typed data lost rows.")
        facts = {"score": report["score"], "rows": report["rows"], "columns": report["columns"],
                 "issues": len(report["findings"]), "scale": 100}
        run.findings.append(Finding(
            "Q1", "quality", "Data quality",
            f"The data has {number(report['rows'])} rows and {number(report['columns'])} columns, "
            f"with a quality score of {number(report['score'])} out of 100 and "
            f"{number(len(report['findings']))} issues listed.", facts,
            {"sql": f"SELECT count(*) FROM {TABLE}", "fact": "rows"}))
        return f"Score {report['score']}/100, {len(run.proposals)} cleaning proposals."


class AnalystAgent:
    task = "Calculate metrics, comparisons, trends, correlations, anomalies and a forecast."

    def run(self, run: Run, frame: pd.DataFrame) -> str:
        model, notes = run.model, []
        counter = iter(range(1, 1000))

        def add(kind, title, statement, facts, check=None):
            run.findings.append(Finding(f"F{next(counter)}", kind, title, statement, facts, check))

        for step in run.plan:
            operation, columns = step["operation"], step["columns"]
            if operation == "kpi":
                for kpi in analytics.kpis(model):
                    if kpi["agg"] not in ("sum", "mean"):
                        continue
                    sql_agg = {"sum": "sum", "mean": "avg"}[kpi["agg"]]
                    add("kpi", kpi["name"], f"{kpi['name']} is {number(kpi['value'])}.",
                        {"value": kpi["value"], "column": kpi["column"]},
                        {"sql": f"SELECT {sql_agg}({quote(kpi['column'])}) FROM {TABLE}",
                         "fact": "value"})
            elif operation == "group":
                dimension, measure = columns
                table = analytics.group_by(model, dimension, measure)
                if len(table) < 2:
                    continue
                best, worst = table.iloc[0], table.iloc[-1]
                how = "total" if model.measures[measure] == "sum" else "average"
                facts = {"top": str(best[dimension]), "top_value": float(best["value"]),
                         "bottom": str(worst[dimension]), "bottom_value": float(worst["value"]),
                         "groups": len(table), "dimension": dimension, "measure": measure}
                share = ""
                if "share" in table and pd.notna(best.get("share")):
                    facts["top_share"] = round(100 * float(best["share"]), 1)
                    share = f", {number(facts['top_share'])}% of the total"
                sql_agg = {"sum": "sum", "mean": "avg"}[model.measures[measure]]
                add("group", f"{measure} by {dimension}",
                    f"Across {number(len(table))} values of {dimension}, {best[dimension]} has the "
                    f"highest {how} {measure} ({number(best['value'])}{share}) and {worst[dimension]} "
                    f"the lowest ({number(worst['value'])}).", facts,
                    {"sql": f"SELECT {sql_agg}({quote(measure)}) AS v FROM {TABLE} WHERE "
                            f"{quote(dimension)} IS NOT NULL GROUP BY {quote(dimension)} "
                            "ORDER BY v DESC NULLS LAST LIMIT 1", "fact": "top_value"})
            elif operation == "trend":
                measure = columns[1]
                summary = analytics.trend_summary(analytics.trend(model, measure))
                if not summary or summary["change_pct"] is None:
                    notes.append("trend: not two comparable periods")
                    continue
                facts = {**summary, "change_pct": round(summary["change_pct"], 1), "measure": measure}
                direction = "up" if facts["change_pct"] > 0 else "down" if facts["change_pct"] < 0 else "unchanged"
                add("trend", f"{measure} over time",
                    f"{measure} in {summary['latest_period']} was {number(summary['latest_value'])}, "
                    f"{direction} {number(abs(facts['change_pct']))}% on {summary['previous_period']} "
                    f"({number(summary['previous_value'])}). The highest complete period was "
                    f"{summary['best_period']} at {number(summary['best_value'])}.", facts)
            elif operation == "correlation":
                _, pairs = analytics.correlations(model)
                pairs = pairs[[not analytics.derived_from(model, a, b)
                               for a, b in zip(pairs["first"], pairs["second"])]]
                if pairs.empty:
                    continue
                top = pairs.iloc[0]
                facts = {"r": round(float(top["correlation"]), 3), "first": top["first"],
                         "second": top["second"]}
                strength = "strong" if abs(facts["r"]) >= 0.7 else "moderate" if abs(facts["r"]) >= 0.4 else "weak"
                add("correlation", "Strongest correlation",
                    f"The strongest linear relationship is {strength}: {top['first']} and "
                    f"{top['second']}, r = {number(facts['r'])}.", facts)
            elif operation == "anomaly":
                measure = columns[1]
                try:
                    table = anomaly.periods(model, measure)
                except ValueError as exc:
                    notes.append(f"anomaly: {exc}")
                    continue
                found = table[table["anomaly"]]
                facts = {"count": len(found), "periods": len(table), "measure": measure}
                listed = []
                for index, row in enumerate(found.head(3).itertuples(), 1):
                    facts.update({f"period_{index}": row.period, f"value_{index}": float(row.value),
                                  f"expected_{index}": float(row.expected)})
                    listed.append(f"{row.period} ({number(row.value)} against a typical "
                                  f"{number(row.expected)})")
                add("anomaly", f"Unusual periods in {measure}",
                    f"{number(len(found))} of {number(len(table))} complete periods are unusual"
                    + (": " + "; ".join(listed) if listed else "") + ".", facts)
            elif operation == "forecast":
                try:
                    run.forecast = result = forecasting.forecast(model, columns[1])
                except forecasting.CannotForecast as exc:
                    notes.append(f"forecast: {exc}")
                    continue
                first = result["future"].iloc[0]
                facts = {"period": first["period"], "forecast": float(first["forecast"]),
                         "lower": float(first["lower"]), "upper": float(first["upper"]),
                         "mae": result["test_error"]["MAE"], "method": result["best"],
                         "measure": columns[1]}
                add("forecast", f"Forecast of {columns[1]}",
                    f"{result['best']} gives {number(facts['forecast'])} for {facts['period']} "
                    f"(approximate range {number(facts['lower'])} to {number(facts['upper'])}; "
                    f"test mean absolute error {number(facts['mae'])}).", facts)

        return f"{len(run.findings) - 1} findings." + (" Skipped: " + "; ".join(notes) if notes else "")


class InsightAgent:
    task = "Turn findings into statements and suggested follow-ups."

    def run(self, run: Run, frame: pd.DataFrame) -> str:
        for finding in run.findings:
            run.claims.append(Claim(finding.statement, finding.id, "statistical"))
            facts, advice = finding.facts, None
            if finding.kind == "group" and facts.get("top_share", 0) >= 50:
                advice = (f"Results depend heavily on {facts['top']}; review what would happen if "
                          "it declined.")
            elif finding.kind == "group":
                advice = (f"Compare what differs between {facts['top']} and {facts['bottom']} before "
                          "acting on the gap.")
            elif finding.kind == "trend" and facts["change_pct"] <= -10:
                advice = (f"Investigate the fall in {facts['latest_period']}; check for missing data "
                          "first.")
            elif finding.kind == "anomaly" and facts["count"]:
                advice = "Ask someone who knows the business whether the unusual periods are expected."
            elif finding.kind == "quality" and facts["score"] < 95:
                advice = "Review the cleaning proposals before relying on totals."
            elif finding.kind == "forecast":
                advice = "Treat the forecast as a baseline and compare it with actual results."
            if advice:
                run.claims.append(Claim(advice, finding.id, "rule-based recommendation"))
        return f"{len(run.claims)} draft statements (rule-based, no language model)."


class CriticAgent:
    task = "Recompute headline numbers with SQL and reject unsupported statements."

    def run(self, run: Run, frame: pd.DataFrame) -> str:
        critic = Critic(run.findings)
        database = Database(run.model.frame)
        try:
            failed = critic.recompute(database)
        finally:
            database.close()
        run.approved, run.rejected = [], []
        for claim in run.claims:
            reason = failed.get(claim.finding_id) or critic.check(claim)
            if reason:
                run.rejected.append((claim, reason))
            else:
                run.approved.append(claim)
        checked = sum(1 for f in run.findings if f.check)
        return (f"Recomputed {checked} headline values with SQL ({len(failed)} mismatches); "
                f"approved {len(run.approved)}, rejected {len(run.rejected)} statements.")


class ReportingAgent:
    task = "Assemble the approved statements into report sections."

    def run(self, run: Run, frame: pd.DataFrame) -> str:
        from .reporting import build_report
        run.report = build_report(run)
        return f"{len(run.report['sections'])} report sections ready."


PIPELINE = [("Planner", Planner), ("Data Agent", DataAgent), ("Analyst Agent", AnalystAgent),
            ("Insight Agent", InsightAgent), ("Critic Agent", CriticAgent),
            ("Reporting Agent", ReportingAgent)]


def run_workflow(frame: pd.DataFrame, objective: str = "", agents=None) -> Run:
    """Run each agent in order. After a failure the rest are marked skipped."""
    agents = agents or PIPELINE
    run = Run(objective, [AgentResult(name, cls.task) for name, cls in agents])
    failed = False
    for result, (_, cls) in zip(run.agents, agents):
        if failed:
            result.status, result.summary = "skipped", "An earlier agent failed."
            continue
        start = time.perf_counter()
        try:
            result.summary = cls().run(run, frame)
            result.status = "completed"
        except Exception as exc:  # recorded and shown, never hidden
            failed = True
            result.status, result.error = "failed", f"{type(exc).__name__}: {exc}"
        result.seconds = round(time.perf_counter() - start, 3)
    return run
