"""Try each priced Qwen model on the same practice questions, to pick one by cost and reliability.

The practice questions are not among the 32 (or 12) evaluation questions.
Rule, set before the first run: a model is reliable if every reply is readable, no answer is
wrong and at most one question is refused; the cheapest reliable model is chosen.

Run:  python scripts/choose_online_model.py [most neurons to spend, default 2500]
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import evaluate_llm as ev  # noqa: E402
from insightflow import cloud, ingestion, interpret, llm, semantic  # noqa: E402
from insightflow.database import Database  # noqa: E402


def practice() -> list[tuple[str, object]]:
    d = pd.read_csv(ROOT / "data" / "samples" / ev.SAMPLE, dtype={"Invoice": str, "StockCode": str})
    d["Revenue"] = d["Quantity"] * d["Price"]
    when = pd.to_datetime(d["InvoiceDate"])
    country = d.groupby("Country")["Revenue"].sum()
    product = d.groupby("Description")["Revenue"].sum()
    november = d[when.dt.strftime("%Y-%m") == "2011-11"]
    return [
        ("Takings from Belgian customers in Belgium", float(d[d.Country == "Belgium"].Revenue.sum())),
        ("Which nation placed the highest value of purchases?", (country.idxmax(), float(country.max()))),
        ("How much did clients in Sweden spend during 2011?",
         float(d[(d.Country == "Sweden") & (when.dt.year == 2011)].Revenue.sum())),
        ("Count the separate clients in Germany",
         float(d[d.Country == "Germany"]["Customer ID"].nunique())),
        ("Goods dispatched to Italy, how many pieces?", float(d[d.Country == "Italy"].Quantity.sum())),
        ("What is the monthly pattern of our takings?", ("2011-11", float(november.Revenue.sum()))),
        ("Which five products earn us the most money?", (product.idxmax(), float(product.max()))),
        ("How many complaints did we receive?", None),
    ]


def main() -> None:
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 2500
    creds = cloud.credentials()
    if not creds:
        raise SystemExit("Not configured.")
    frame = ingestion.load(ev.SAMPLE, (ROOT / "data" / "samples" / ev.SAMPLE).read_bytes())[0]
    model = semantic.build(frame)
    database = Database(model.frame)
    out = ROOT / "documentation" / "online_model_choice.json"
    results = json.loads(out.read_text(encoding="utf-8"))["models"] if out.exists() else {}
    spent = 0.0
    for name in sorted(cloud.RATES, key=lambda n: cloud.RATES[n]):
        if name in results:
            continue
        cloud.MODEL = name
        rows, log = [], []
        try:
            for question, expected in practice():
                if spent > budget:
                    raise SystemExit(f"Stopped at {spent:.0f} neurons. Run again to continue.")
                before = len(log)

                def backend(prompt, schema):
                    return cloud.ask(prompt, schema, creds=creds, limited=False, log=log)

                outcome, detail, seconds = ev.attempt(
                    lambda: interpret.interpret(question, model, backend, private=True),
                    expected, model, database)
                new = log[before:]
                used = sum(cloud.neurons(c["input"], c["output"]) for c in new)
                spent += used
                rows.append({"question": question, "outcome": outcome, "detail": detail,
                             "neurons": round(used, 2), "seconds": round(seconds, 1),
                             "input": sum(c["input"] for c in new),
                             "output": sum(c["output"] for c in new)})
                print(f"{name:40} {outcome:16} {used:7.1f}n {seconds:5.1f}s  {question}", flush=True)
                if "Cloudflare" in detail and outcome == "refused":
                    raise SystemExit(f"Service problem: {detail}")
            results[name] = {"available": True, "rows": rows, "date": date.today().isoformat()}
        except SystemExit as stop:
            if "retired" not in str(stop):
                raise
            print(name, "->", stop)
            results[name] = {"available": False, "why": str(stop), "date": date.today().isoformat()}
        out.write_text(json.dumps({"models": results}, indent=1), encoding="utf-8")
    print(f"neurons spent in this run: {spent:.0f}")


if __name__ == "__main__":
    main()
