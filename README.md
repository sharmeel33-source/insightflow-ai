# InsightFlow AI

Upload a CSV or Excel file and get data-quality checks, previewable cleaning, KPIs, trends,
anomalies, forecasts, plain-English questions and an executive report. Numbers come from
deterministic Python and SQL. A local language model is optional.

> **Status of the LLM mode: not tested with a real model.** Ollama was not installed on the
> build machine. The integration is tested against a stub server only. Everything else
> described here runs without a model.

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

## What works without an LLM
All ten pages: ingestion, profiling, cleaning, analytics, questions, anomalies,
forecasting, the six-agent workflow and PDF/Excel/CSV reports.

**Needs Ollama:** only the optional written explanation on the AI Agent Workflow page.

## Tests
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Limitations
- The question parser is rule-based and narrow. It refuses words it cannot map.
- One measure and at most one grouping per question; no period-against-period questions.
- Type and measure detection are heuristics; check the column list.
- The Critic confirms that numbers come from the cited finding, not that each is attached
  to the right name.
- In the real sample, "POSTAGE" appears as the top product by revenue: the source mixes
  charges with goods, and the app does not remove them for you.

## Documentation
See `documentation/`. No licence has been chosen for this project's code yet.
