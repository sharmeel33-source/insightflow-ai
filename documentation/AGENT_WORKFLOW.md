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
Every calculated number is stored as an *atom*: value, unit, metric, group, period,
earlier period (for a change) and role (highest, lowest, forecast, typical, error...).

1. A number in a sentence must match an atom of the cited finding on **all** of these.
2. It rejects names, periods and metrics that are not part of the finding, including a
   capitalised word that names nothing in the data.
3. It rejects currency symbols, wrong count nouns ("105,000 units" for revenue), percent
   signs where there is no percentage, and totals described as averages.
4. It rejects contradicted direction or strength, causal or certain wording, negations,
   "last month" style time references and comparisons nobody calculated ("twice as much").
5. A model-written sentence with no number is rejected.
6. Headline values are recalculated with DuckDB: totals, averages, top and bottom group,
   row count, latest, previous and best period, correlation and unusual periods.

`tests/test_critic.py` holds 49 deliberately wrong claims (swapped names, wrong periods,
wrong units, wrong metric, wrong direction) that must be rejected, and correct rewordings
that must pass.

## What it cannot check
- It reads English with rules. Unusual grammar can be rejected when true (safe) and, in
  principle, accepted when false. The tests show what it catches, not that nothing slips.
- Which number goes with which name is decided by position in the clause.
- Forecast values, typical values and error figures are not recalculated by a second method.
- It does not judge whether a sentence is useful or a suggestion sensible.
