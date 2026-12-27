# Agent workflow

The "agents" are Python classes with separate responsibilities, run in order. They are not
autonomous language models.

| Agent | Input | Output |
|---|---|---|
| Planner | table, optional objective | column roles and a list of steps with reasons |
| Data Agent | table | quality profile, cleaning proposals (not applied) |
| Analyst Agent | plan | findings: a sentence plus the exact facts behind it |
| Insight Agent | findings | statements and rule-based follow-up suggestions |
| Critic Agent | statements, facts, SQL | approved and rejected statements |
| Reporting Agent | approved statements | report sections and tables |

A failure marks that agent `failed` with its error and the rest `skipped`.

## What the Critic checks
1. Recomputes KPI totals and averages, the top group value and the row count with DuckDB.
2. Every number in a statement must be in the cited finding's facts.
3. Rejects causal or certain wording ("because", "will", "fraud" and similar).

## What it does not check
Trend, anomaly, correlation and forecast values are not recomputed by a second method. It
does not verify that names are paired with the right numbers, or judge whether a
suggestion is sensible.
