# InsightFlow AI

Upload a CSV or Excel file and get data-quality checks, previewable cleaning, KPIs, trends,
anomalies, forecasts, plain-English questions and an executive report. Numbers come from
deterministic Python and SQL. A local language model is optional.

**Live app:** https://insightflow-sharmeel.streamlit.app

> **AI is optional.** On 32 known-answer questions the app got 19 of 22 answerable ones right
> with either the local or the online model. Locally it gave 1 wrong answer and answered 1
> impossible question; online it gave 1 wrong answer and refused all 10 impossible ones
> ([comparison](documentation/LLM_COMPARISON.md)). Everything else runs without a model.

![The Upload step: one large question box and the flow line](assets/home.png)

## The interface
The **flow line** is the navigation: Upload, Explore, Clean, Analyse, Ask, Check, Report.
Each step shows what has actually happened in this session, and the six agents sit on the
same line with the time each one took. After a file is loaded the Upload step becomes a
workspace of panels. It works on a phone, and statuses differ by shape as well as colour.

![Workspace after loading the real sample](assets/home_again.png)
![The six agents after a run](assets/workflow_done.png)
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
Tested with Python 3.10 and 3.12.
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run serve.py
```

## AI modes
Choose in the top bar, which also shows the active mode and how many online AI questions
the visitor has left.

| Mode | What runs | Status |
|---|---|---|
| Local (Ollama) | `qwen3.5:4b` on your computer (`ollama pull qwen3.5:4b`); offered only when you run the app yourself | tested with the real model |
| Online (Cloudflare) | `@cf/qwen/qwen2.5-coder-32b-instruct` with your own token ([setup](documentation/ONLINE_AI.md)) | run for real: 19 of 22 right, 1 wrong, about 2 s |
| No AI | nothing | tested |

In every mode Python and SQL calculate every number. A model only says how it read a
question, or rewords findings, and each sentence is checked.

## Tests
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Limitations
- The rule parser is narrow. A model reads more, but can answer a different question from the
  one asked: check the "interpreted as" line.
- One measure and at most one grouping per question; no period-against-period questions.
- Type and measure detection are heuristics; check the column list.
- The Critic checks each number's metric, group, period and unit with rules. It can reject
  true sentences with unusual wording, and is not proof against every false one.
- On the real sample no forecasting method dependably beats repeating the last month.
- In the real sample, "POSTAGE" appears as the top product by revenue: the source mixes
  charges with goods, and the app does not remove them for you.

## Documentation
See `documentation/`. No licence has been chosen for this project's code yet.
