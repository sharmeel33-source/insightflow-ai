# InsightFlow AI

Upload a CSV or Excel file and get data-quality checks, previewable cleaning, KPIs, trends,
anomalies, forecasts, plain-English questions and an executive report. Numbers come from
deterministic Python and SQL. A local language model is optional.

> **Local model:** optional, tested with `qwen3.5:4b` on Ollama. On 32 known-answer
> questions the app got 17 of 22 answerable ones right and 3 wrong, and refused all 10
> unanswerable ones ([details](documentation/LLM_EVALUATION.md)). Everything else runs
> without a model.

![Automated analytics on the real sample](assets/analytics.png)

## Sample data
| File | Type | Notes |
|---|---|---|
| `REAL_online_retail_II_non_uk.csv` | **REAL** | 84,865 recorded transactions, Dec 2009 to Dec 2011 |
| `SYNTHETIC_sales.csv` | **SYNTHETIC** | totals fixed by construction (revenue 105,000) |
| `SYNTHETIC_messy_staff.csv` | **SYNTHETIC** | planted defects |
| `SYNTHETIC_two_sheets.xlsx` | **SYNTHETIC** | the two files above as sheets |

**REAL data credit:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5CG6D. Licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modified here: non-United
Kingdom rows only, with the overlapping 1-9 December 2010 kept once.

## Quick start (Windows)
Python 3.10 or newer.
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

## With and without a local model
All ten pages work without one: ingestion, profiling, cleaning, analytics, questions (rule
parser), anomalies, forecasting, the six-agent workflow and PDF/Excel/CSV reports.

With [Ollama](https://ollama.com) and `ollama pull qwen3.5:4b`, the app can also read
questions the parser cannot, and write a short explanation of the findings. Python and SQL
still calculate every number. Expect about 30 seconds per question on a 6-core processor.

## Tests
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Limitations
- The rule parser is narrow. The local model reads more, but can misread a question: in
  testing it twice counted rows when asked for units sold.
- One measure and at most one grouping per question; no period-against-period questions.
- Type and measure detection are heuristics; check the column list.
- The Critic checks each number's metric, group, period and unit with rules. It can reject
  true sentences with unusual wording, and is not proof against every false one.
- On the real sample no forecasting method dependably beats repeating the last month.
- In the real sample, "POSTAGE" appears as the top product by revenue: the source mixes
  charges with goods, and the app does not remove them for you.

## Documentation
See `documentation/`. No licence has been chosen for this project's code yet.
