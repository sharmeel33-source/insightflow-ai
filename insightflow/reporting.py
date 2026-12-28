"""Executive report as sections of text and tables, exported to PDF, Excel and CSV."""
from __future__ import annotations

import io
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .formatting import number

LIMITATIONS = [
    "Findings describe this file only and do not establish causes.",
    "Recommendations are rule-based suggestions for further investigation, not decisions.",
    "Anomalies are statistically unusual values, not proven errors or fraud.",
    "Automatic type and measure detection can be wrong; check the column list.",
]


def build_report(run, llm_claims=()) -> dict:
    """Only statements the Critic approved go into the report."""
    kinds = {f.id: f.kind for f in run.findings}

    def lines(*wanted, category="statistical"):
        return [c.text for c in run.approved
                if c.category == category and kinds.get(c.finding_id) in wanted]

    model = run.model
    summary = lines("kpi")[:3] + lines("trend") + lines("group")[:1]
    sections = [
        ("Executive summary (calculated facts)", summary or lines("quality")),
        ("Dataset", [f"{number(run.quality['rows'])} rows, {number(run.quality['columns'])} columns. "
                     f"Time axis: {model.date or 'none'}."] + model.notes),
        ("Data quality", lines("quality") + [
            "Score = " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in run.quality["components"].items())]),
        ("Key performance indicators", lines("kpi")),
        ("Comparisons", lines("group") + lines("correlation")),
        ("Trends", lines("trend")),
        ("Anomalies", lines("anomaly")),
        ("Forecast", lines("forecast") + ([run.forecast["why"], *run.forecast["notes"]] if run.forecast else [])),
        ("Recommendations (rule-based)", [c.text for c in run.approved
                                          if c.category == "rule-based recommendation"]),
        ("Limitations", LIMITATIONS),
    ]
    if llm_claims:
        sections.insert(1, ("Explanation written by a local LLM (numbers checked)",
                            [c.text for c in llm_claims]))
    tables = {"Data issues": run.quality["findings"], "Columns": run.quality["column_table"]}
    if run.forecast:
        tables["Forecast values"] = run.forecast["future"]
    if run.rejected:
        tables["Rejected statements"] = pd.DataFrame(
            [(c.text, reason) for c, reason in run.rejected], columns=["statement", "reason"])
    facts = [(c.category, c.finding_id, c.text) for c in [*run.approved, *llm_claims]]
    tables["Statements"] = pd.DataFrame(facts, columns=["type", "finding", "statement"])
    return {"title": "InsightFlow AI executive report",
            "sections": [(t, body) for t, body in sections if body], "tables": tables}


def _safe(value):
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def sanitize(frame: pd.DataFrame) -> pd.DataFrame:
    """Stop spreadsheet programs running text from the file as formulas."""
    out = frame.copy()
    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype(object).map(_safe)
    out.columns = [_safe(str(c)) for c in out.columns]
    return out


def to_csv(table: pd.DataFrame) -> bytes:
    return sanitize(table).to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def to_excel(report: dict) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        rows = [(title, line) for title, body in report["sections"] for line in body]
        sanitize(pd.DataFrame(rows, columns=["section", "text"])).to_excel(
            writer, sheet_name="Report", index=False)
        for name, table in report["tables"].items():
            sanitize(table).to_excel(writer, sheet_name=name[:31], index=False)
    return buffer.getvalue()


def to_pdf(report: dict) -> bytes:
    buffer = io.BytesIO()
    styles = getSampleStyleSheet()
    small = styles["BodyText"].clone("cell", fontSize=7, leading=8.5)
    document = SimpleDocTemplate(buffer, pagesize=landscape(A4), title=report["title"])
    story = [Paragraph(escape(report["title"]), styles["Title"])]
    for title, body in report["sections"]:
        story.append(Paragraph(escape(title), styles["Heading2"]))
        story += [Paragraph(escape(str(line)), styles["BodyText"], bulletText="•") for line in body]
    for name in ("Data issues", "Forecast values"):
        table = report["tables"].get(name)
        if table is None or table.empty:
            continue
        rows = [[Paragraph(escape(str(c)), small) for c in table.columns]]
        for row in table.head(40).itertuples(index=False):
            rows.append([Paragraph(escape(number(v) if isinstance(v, float) else str(v)), small)
                         for v in row])
        block = Table(rows, colWidths=[document.width / len(table.columns)] * len(table.columns),
                      repeatRows=1)
        block.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                                   ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe7fa")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story += [Spacer(1, 10), Paragraph(escape(name), styles["Heading2"]), block]
    document.build(story)
    return buffer.getvalue()
