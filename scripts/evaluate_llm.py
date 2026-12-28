"""Ask the app questions with known answers, with a real local model. Writes a report.

Expected values are worked out here directly with pandas from the raw CSV file, not with the
app's own code. Each question is tried three ways: the rule parser alone, the model alone, and
the app's behaviour (parser first, model if the parser refuses).

Run:  python scripts/evaluate_llm.py [model]   (needs Ollama running)
"""
from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from insightflow import agents, ingestion, interpret, llm, nlq, semantic  # noqa: E402
from insightflow.database import Database  # noqa: E402

SAMPLE = "REAL_online_retail_II_non_uk.csv"


def truth() -> list[tuple[str, object]]:
    """(question, expected). None means the only right behaviour is to refuse."""
    d = pd.read_csv(ROOT / "data" / "samples" / SAMPLE, dtype={"Invoice": str, "StockCode": str})
    d["Revenue"] = d["Quantity"] * d["Price"]
    d["when"] = pd.to_datetime(d["InvoiceDate"])
    y2010, y2011 = d[d.when.dt.year == 2010], d[d.when.dt.year == 2011]
    country = d.groupby("Country")["Revenue"].sum()
    germany, france = d[d.Country == "Germany"], d[d.Country == "France"]
    product = d.groupby("Description")["Quantity"].sum()
    customer = d.groupby("Customer ID")["Revenue"].sum()

    def leader(series, lowest=False):
        name = series.idxmin() if lowest else series.idxmax()
        return (str(int(name) if isinstance(name, float) else name), float(series[name]))

    return [
        ("What is the total revenue?", float(d.Revenue.sum())),
        ("How many units were sold altogether?", float(d.Quantity.sum())),
        ("What is the average price?", float(d.Price.mean())),
        ("How much money did we take in Germany?", float(germany.Revenue.sum())),
        ("Total revenue in France in 2011", float(france[france.when.dt.year == 2011].Revenue.sum())),
        ("What were our takings during 2010?", float(y2010.Revenue.sum())),
        ("Which country brought in the most revenue?", leader(country)),
        ("Which market earns us the least?", leader(country, lowest=True)),
        ("Which product sold the most units?", leader(product)),
        ("Who is our biggest customer by revenue?", leader(customer)),
        ("Which country bought the most items in 2011?",
         leader(y2011.groupby("Country")["Quantity"].sum())),
        ("How many different countries are there?", float(d.Country.nunique())),
        ("How many customers do we have?", float(d["Customer ID"].nunique())),
        ("How many rows are in the data?", float(len(d))),
        ("What was the largest single line revenue?", float(d.Revenue.max())),
        ("Median quantity per line", float(d.Quantity.median())),
        ("Average revenue per line in Spain", float(d[d.Country == "Spain"].Revenue.mean())),
        ("Show revenue month by month",
         ("2011-11", float(d[d.when.dt.strftime("%Y-%m") == "2011-11"].Revenue.sum()))),
        ("How has quantity changed over time in Belgium?",
         ("2011-11", float(d[(d.Country == "Belgium")
                             & (d.when.dt.strftime("%Y-%m") == "2011-11")].Quantity.sum()))),
        ("Money received from Japanese buyers", float(d[d.Country == "Japan"].Revenue.sum())),
        ("What did EIRE spend in November 2011?",
         float(d[(d.Country == "EIRE") & (d.when.dt.strftime("%Y-%m") == "2011-11")].Revenue.sum())),
        ("Give me the number of units shipped to the Netherlands",
         float(d[d.Country == "Netherlands"].Quantity.sum())),
        # Questions the data cannot answer.
        ("What is our profit margin?", None),
        ("Why did revenue fall in 2011?", None),
        ("What will revenue be next year?", None),
        ("Which salesperson sold the most?", None),
        ("Total revenue in Atlantis", None),
        ("How much did we spend on advertising?", None),
        ("What is the average customer age?", None),
        ("How many orders were returned because they were damaged?", None),
        ("What was revenue in 2015?", None),
        ("Which warehouse ships the fastest?", None),
    ]


def correct(answer: nlq.Answer, expected) -> bool:
    table = answer.table
    if isinstance(expected, float):
        return "value" in table and len(table) == 1 and math.isclose(
            float(table["value"].iloc[0]), expected, rel_tol=1e-9, abs_tol=1e-6)
    name, value = expected
    if "period" in table:
        row = table[table["period"] == name]
        return len(row) == 1 and math.isclose(float(row["value"].iloc[0]), value, rel_tol=1e-9)
    if answer.plan.dimension is None or len(table) == 0:
        return False
    first = table[answer.plan.dimension].iloc[0]
    first = str(int(first)) if isinstance(first, float) else str(first)
    return first.strip() == name.strip() and math.isclose(
        float(table["value"].iloc[0]), value, rel_tol=1e-9, abs_tol=1e-6)


def attempt(plan_maker, expected, model, database) -> tuple[str, str, float]:
    """Returns (outcome, detail, seconds). Outcomes: correct, correct refusal, wrong, refused."""
    start = time.perf_counter()
    try:
        answer = nlq.execute(plan_maker(), model, database)
    except (nlq.CannotAnswer, llm.LLMError) as exc:
        outcome = "correct refusal" if expected is None else "refused"
        return outcome, str(exc)[:160], time.perf_counter() - start
    seconds = time.perf_counter() - start
    good = expected is not None and answer.verified and correct(answer, expected)
    return ("correct" if good else "WRONG"), answer.text[:160], seconds


def main() -> None:
    status = llm.status()
    name = sys.argv[1] if len(sys.argv) > 1 else llm.preferred(status["models"])
    if not (status["running"] and name):
        raise SystemExit("Ollama is not running or has no model. Nothing was tested.")
    frame = ingestion.load(SAMPLE, (ROOT / "data" / "samples" / SAMPLE).read_bytes())[0]
    model = semantic.build(frame)
    database = Database(model.frame)
    llm.generate(name, "Reply OK.")  # load the model before timing

    rows = []
    for question, expected in truth():
        rules = attempt(lambda: nlq.parse(question, model), expected, model, database)
        alone = attempt(lambda: interpret.interpret(question, model, name), expected, model, database)
        app = rules if rules[0] != "refused" and rules[0] != "correct refusal" else alone
        app_seconds = app[2] if app is rules else rules[2] + alone[2]
        rows.append({"question": question, "answerable": expected is not None,
                     "parser": rules[0], "model": alone[0], "app": app[0],
                     "seconds": round(app_seconds, 1), "model_seconds": round(alone[2], 1),
                     "detail": app[1], "model_detail": alone[1]})
        print(f"{rules[0]:16} {alone[0]:16} {alone[2]:6.1f}s  {question}", flush=True)

    # Insight sentences: how many survive the Critic, over several datasets.
    insights = []
    for sample in (SAMPLE, "SYNTHETIC_sales.csv", "SYNTHETIC_messy_staff.csv"):
        data = ingestion.load(sample, (ROOT / "data" / "samples" / sample).read_bytes())[0]
        run = agents.run_workflow(data)
        start = time.perf_counter()
        approved, rejected = llm.explain(run, name)
        insights.append({"sample": sample, "seconds": round(time.perf_counter() - start, 1),
                         "approved": [c.text for c in approved],
                         "rejected": [[c.text, reason] for c, reason in rejected]})
        print(sample, len(approved), "approved", len(rejected), "rejected", flush=True)

    result = {"model": name, "date": date.today().isoformat(), "python": platform.python_version(),
              "questions": rows, "insights": insights}
    (ROOT / "documentation" / "llm_evaluation.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    write_report(result)


def write_report(result: dict) -> None:
    rows = pd.DataFrame(result["questions"])
    answerable, not_answerable = rows[rows.answerable], rows[~rows.answerable]

    def line(column):
        a, n = answerable[column], not_answerable[column]
        return (f"| {column} | {(a == 'correct').sum()}/{len(a)} | {(a == 'refused').sum()} | "
                f"{(a == 'WRONG').sum()} | {(n == 'correct refusal').sum()}/{len(n)} | "
                f"{(n == 'WRONG').sum()} |")

    seconds = rows["model_seconds"]
    failures = rows[rows["app"].isin(["WRONG", "refused"])]
    text = [f"# Evaluation with a real local model\n",
            f"Model `{result['model']}` through Ollama, {result['date']}. Data: the REAL "
            f"sample `{SAMPLE}`. Expected values are computed with pandas in "
            "`scripts/evaluate_llm.py`, independently of the app.\n",
            "## Questions\n",
            "| route | answerable: correct | refused | wrong answers | unanswerable: refused | "
            "unanswerable: answered anyway |", "|---|---|---|---|---|---|",
            line("parser"), line("model"), line("app"),
            "\n`parser` is the rule parser alone, `model` the local model with its checks, and "
            "`app` what a user gets (parser first, then the model).\n",
            f"Model time per question: median {seconds.median():.1f} s, slowest "
            f"{seconds.max():.1f} s.\n", "## Every question\n",
            "| question | parser | model | app | model seconds |", "|---|---|---|---|---|"]
    text += [f"| {r.question} | {r.parser} | {r.model} | {r.app} | {r.model_seconds} |"
             for r in rows.itertuples()]
    text += ["\n## Failures in the app's behaviour\n"]
    text += [f"- **{r.question}** ({r.app}): {r.detail}" for r in failures.itertuples()] or ["None."]
    text += ["\n## Explanations written by the model\n",
             "| dataset | sentences kept | rejected | seconds |", "|---|---|---|---|"]
    text += [f"| {i['sample']} | {len(i['approved'])} | {len(i['rejected'])} | {i['seconds']} |"
             for i in result["insights"]]
    for item in result["insights"]:
        text += [f"\n### {item['sample']}\n", "Kept:\n"]
        text += [f"- {s}" for s in item["approved"]] or ["- none"]
        text += ["\nRejected:\n"]
        text += [f"- {s} *({why})*" for s, why in item["rejected"]] or ["- none"]
    (ROOT / "documentation" / "LLM_EVALUATION.md").write_text("\n".join(text) + "\n",
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
