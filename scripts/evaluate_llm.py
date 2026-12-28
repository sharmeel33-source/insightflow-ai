"""Ask the app questions with known answers, with a real local model. Writes a report.

Expected values are worked out here directly with pandas from the raw CSV file, not with the
app's own code. Each question is tried three ways: the rule parser alone, the model alone, and
the app's behaviour (parser first, model if the parser refuses).

Run:  python scripts/evaluate_llm.py [model]     local model (needs Ollama running)
      python scripts/evaluate_llm.py --online    Cloudflare (needs .streamlit/secrets.toml)
An online run keeps every reply in reports/, so if the free daily allowance runs out, the
same command continues the next day without repeating calls.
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

from insightflow import agents, cloud, ingestion, interpret, llm, nlq, semantic  # noqa: E402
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


def new_questions() -> list[tuple[str, object]]:
    """Written after the units/rows fix and reported apart from the 32. Nothing was tuned on them."""
    d = pd.read_csv(ROOT / "data" / "samples" / SAMPLE, dtype={"Invoice": str, "StockCode": str})
    year = pd.to_datetime(d["InvoiceDate"]).dt.year
    units = d.groupby("Country")["Quantity"].sum()

    def where(name):
        return d[d.Country == name]

    return [
        ("How many units did customers in France buy?", float(where("France").Quantity.sum())),
        ("How many items were sold to Germany?", float(where("Germany").Quantity.sum())),
        ("Total pieces shipped to Spain", float(where("Spain").Quantity.sum())),
        ("What quantity of goods went to Switzerland?", float(where("Switzerland").Quantity.sum())),
        ("How many units moved during 2011?", float(d[year == 2011].Quantity.sum())),
        ("Which country took the most units?", (str(units.idxmax()), float(units.max()))),
        ("What is the average number of units per line?", float(d.Quantity.mean())),
        ("How many rows are there for Germany?", float(len(where("Germany")))),
        ("How many transaction lines mention France?", float(len(where("France")))),
        ("Number of records in 2010", float((year == 2010).sum())),
        ("How many different stock codes were sold?", float(d.StockCode.nunique())),
        ("How many units of stock are in the warehouse?", None),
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
    online = "--online" in sys.argv
    if online:
        creds = cloud.credentials()
        if not creds:
            raise SystemExit("No Cloudflare credentials in .streamlit/secrets.toml. Nothing was tested.")
        name = cloud.MODEL

        usage_file = ROOT / "reports" / f"eval_online_usage_{name.split('/')[-1]}.json"
        usage = json.loads(usage_file.read_text()) if usage_file.exists() else []
        budget = cloud.usage_today()["neurons"] + 3000  # leave the rest of the day's allowance

        def backend(prompt, schema):
            if cloud.usage_today()["neurons"] > min(budget, cloud.DAILY_NEURONS):
                raise cloud.Unavailable("This run's share of today's allowance is spent.")
            try:
                return cloud.ask(prompt, schema, creds=creds, limited=False, log=usage,
                                 cache=ROOT / "reports" / "eval_online_cache.json")
            finally:
                usage_file.parent.mkdir(exist_ok=True)
                usage_file.write_text(json.dumps(usage))
    else:
        status = llm.status()
        name = next((a for a in sys.argv[1:] if not a.startswith("-")), llm.preferred(status["models"]))
        if not (status["running"] and name):
            raise SystemExit("Ollama is not running or has no model. Nothing was tested.")
        backend = name
        llm.generate(name, "Reply OK.")  # load the model before timing

    frame = ingestion.load(SAMPLE, (ROOT / "data" / "samples" / SAMPLE).read_bytes())[0]
    model = semantic.build(frame)
    database = Database(model.frame)

    def ask_all(questions):
        rows = []
        for question, expected in questions:
            rules = attempt(lambda: nlq.parse(question, model), expected, model, database)
            alone = attempt(lambda: interpret.interpret(question, model, backend, private=online),
                            expected, model, database)
            app = rules if rules[0] != "refused" and rules[0] != "correct refusal" else alone
            app_seconds = app[2] if app is rules else rules[2] + alone[2]
            rows.append({"question": question, "answerable": expected is not None,
                         "parser": rules[0], "model": alone[0], "app": app[0],
                         "seconds": round(app_seconds, 1), "model_seconds": round(alone[2], 1),
                         "detail": app[1], "model_detail": alone[1]})
            print(f"{rules[0]:16} {alone[0]:16} {alone[2]:6.1f}s  {question}", flush=True)
        return rows

    try:
        rows, extra = ask_all(truth()), ask_all(new_questions())
        # Insight sentences: how many survive the Critic, over several datasets.
        insights = []
        for sample in (SAMPLE, "SYNTHETIC_sales.csv", "SYNTHETIC_messy_staff.csv"):
            data = ingestion.load(sample, (ROOT / "data" / "samples" / sample).read_bytes())[0]
            run = agents.run_workflow(data)
            start = time.perf_counter()
            approved, rejected = llm.explain(run, backend)
            insights.append({"sample": sample, "seconds": round(time.perf_counter() - start, 1),
                             "approved": [c.text for c in approved],
                             "rejected": [[c.text, reason] for c, reason in rejected]})
            print(sample, len(approved), "approved", len(rejected), "rejected", flush=True)
    except cloud.Unavailable as failure:
        # A service failure is not a wrong answer: stop, and record nothing as a result.
        raise SystemExit(f"Stopped: {failure} Replies so far are kept; run the same command again.")

    result = {"model": name, "date": date.today().isoformat(), "python": platform.python_version(),
              "online": online, "questions": rows, "new_questions": extra, "insights": insights}
    if online:
        spent = [cloud.neurons(c["input"], c["output"]) for c in usage]
        result["cost"] = {"requests": len(usage), "neurons": round(sum(spent)),
                          "input_tokens": sum(c["input"] for c in usage),
                          "output_tokens": sum(c["output"] for c in usage),
                          "median_neurons": round(float(pd.Series(spent).median()), 1),
                          "neurons_today": round(cloud.usage_today()["neurons"])}
    suffix = "_online" if online else ""
    (ROOT / "documentation" / f"llm_evaluation{suffix}.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")
    write_report(result)
    write_comparison()


def score(rows: list[dict], column: str) -> str:
    good = [r for r in rows if r["answerable"]]
    bad = [r for r in rows if not r["answerable"]]
    return (f"{sum(r[column] == 'correct' for r in good)}/{len(good)} correct, "
            f"{sum(r[column] == 'refused' for r in good)} refused, "
            f"{sum(r[column] == 'WRONG' for r in rows)} wrong, "
            f"{sum(r[column] == 'correct refusal' for r in bad)}/{len(bad)} unanswerable refused")


def write_comparison() -> None:
    """Local against online, once both have been run."""
    files = [ROOT / "documentation" / f"llm_evaluation{s}.json" for s in ("", "_online")]
    if not all(f.exists() for f in files):
        return
    local, online = (json.loads(f.read_text(encoding="utf-8")) for f in files)
    text = ["# Local and online models on the same questions\n",
            f"Local `{local['model']}` ({local['date']}), online `{online['model']}` "
            f"({online['date']}). The online prompt leaves out example values from the data, "
            "so the two models did not get identical prompts.\n",
            "| | local | online |", "|---|---|---|"]
    for title, key, column in (("32 questions, model alone", "questions", "model"),
                               ("32 questions, as the app behaves", "questions", "app"),
                               ("new questions, as the app behaves", "new_questions", "app")):
        text.append(f"| {title} | {score(local[key], column)} | {score(online[key], column)} |")
    for label, pick in (("median", lambda v: float(pd.Series(v).median())), ("slowest", max)):
        times = [pick([r["model_seconds"] for r in x["questions"]]) for x in (local, online)]
        text.append(f"| model seconds, {label} | {times[0]:.1f} | {times[1]:.1f} |")
    kept = [f"{sum(len(i['approved']) for i in x['insights'])} kept, "
            f"{sum(len(i['rejected']) for i in x['insights'])} rejected" for x in (local, online)]
    text.append(f"| explanation sentences | {kept[0]} | {kept[1]} |")
    cost = online["cost"]
    text.append(f"| cost | electricity only | about {cost['median_neurons']} neurons a request, "
                f"{cost['neurons']:,} for the whole run (free allowance 10,000 a day) |")
    (ROOT / "documentation" / "LLM_COMPARISON.md").write_text("\n".join(text) + "\n",
                                                             encoding="utf-8")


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
    where = "Cloudflare Workers AI" if result["online"] else "Ollama"
    text = [f"# Evaluation with a real {'online' if result['online'] else 'local'} model\n",
            f"Model `{result['model']}` through {where}, {result['date']}. Data: the REAL "
            f"sample `{SAMPLE}`. Expected values are computed with pandas in "
            "`scripts/evaluate_llm.py`, independently of the app.\n",
            "## Questions\n",
            "| route | answerable: correct | refused | wrong answers | unanswerable: refused | "
            "unanswerable: answered anyway |", "|---|---|---|---|---|---|",
            line("parser"), line("model"), line("app"),
            "\n`parser` is the rule parser alone, `model` the language model with its checks, and "
            "`app` what a user gets (parser first, then the model).\n",
            f"Model time per question: median {seconds.median():.1f} s, slowest "
            f"{seconds.max():.1f} s.\n", "## Every question\n",
            "| question | parser | model | app | model seconds |", "|---|---|---|---|---|"]
    text += [f"| {r.question} | {r.parser} | {r.model} | {r.app} | {r.model_seconds} |"
             for r in rows.itertuples()]
    extra = result["new_questions"]
    text += ["\n## New questions on units and rows (not part of the 32)\n",
             f"Parser alone: {score(extra, 'parser')}. Model alone: {score(extra, 'model')}. "
             f"App: {score(extra, 'app')}.\n",
             "| question | parser | model | app |", "|---|---|---|---|"]
    text += [f"| {r['question']} | {r['parser']} | {r['model']} | {r['app']} |" for r in extra]
    if result["online"]:
        c = result["cost"]
        text.insert(3, f"Cost: {c['requests']} requests, {c['input_tokens']:,} input and "
                       f"{c['output_tokens']:,} output tokens, about {c['neurons']:,} neurons; "
                       f"median request {c['median_neurons']} neurons.\n")
    text += ["\n## Failures in the app's behaviour on the 32\n"]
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
    name = "LLM_EVALUATION_ONLINE.md" if result["online"] else "LLM_EVALUATION.md"
    (ROOT / "documentation" / name).write_text("\n".join(text) + "\n",
                                                             encoding="utf-8")


if __name__ == "__main__":
    main()
