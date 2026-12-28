"""Deliberately wrong claims must be rejected; correct rewordings must pass.

The SYNTHETIC sales file has known answers: total Revenue 105,000 and Units 5,000; Gamma is
the top product (50,000, 47.6%) and Alpha the bottom (25,000); North is the top region
(42,000) and West the bottom (10,500); June 2024 is 8,400 where a normal month is 4,200.
"""
import pytest

from insightflow import agents
from insightflow.critic import Atom, Critic, normalise_periods, vocabulary


@pytest.fixture(scope="module")
def run(sales):
    return agents.run_workflow(sales)


@pytest.fixture(scope="module")
def critic(run):
    return Critic(run.findings, vocabulary(run.model))


def finding(run, title):
    return next(f for f in run.findings if f.title == title)


def verdict(critic, run, title, text, category="LLM explanation"):
    return critic.check(agents.Claim(text, finding(run, title).id, category))


def test_every_generated_statement_still_passes(run):
    assert not run.rejected, [(c.text, reason) for c, reason in run.rejected]


PRODUCT, REGION, TREND = "Revenue by Product", "Revenue by Region", "Revenue over time"
ANOMALY, FORECAST = "Unusual periods in Revenue", "Forecast of Revenue"

WRONG = [
    # swapped names
    (PRODUCT, "Alpha has the highest total Revenue at 50,000 and Gamma the lowest at 25,000.", "belongs to Gamma"),
    (PRODUCT, "Gamma has the highest total Revenue at 25,000.", "belongs to Alpha"),
    (PRODUCT, "Alpha has the highest total Revenue.", "does not have the highest"),
    (PRODUCT, "Gamma has the lowest total Revenue.", "does not have the lowest"),
    (REGION, "West leads with total Revenue of 42,000.", "belongs to North"),
    (PRODUCT, "Beta total Revenue was 50,000.", "not part of"),
    (PRODUCT, "North total Revenue was 50,000.", "not part of"),
    (PRODUCT, "Delta total Revenue was 50,000.", "does not name"),
    (PRODUCT, "Total Revenue was 50,000.", "does not name"),
    (PRODUCT, "Gamma has the lowest total Revenue at 50,000.", "highest value, described as the lowest"),
    ("Total Revenue", "Gamma total Revenue is 105,000.", "not part of"),
    # wrong metric
    (PRODUCT, "Gamma has the highest total Units at 50,000.", "not about Units"),
    (PRODUCT, "Gamma has the highest figure at 50,000.", "does not say so"),
    ("Total Units", "Total Revenue is 5,000.", "not about Revenue"),
    (PRODUCT, "Gamma has the highest average Revenue at 50,000.", "total, not an average"),
    ("Average Unit Price", "Total Unit Price is 26.67.", "average, not a total"),
    ("Total Revenue", "Total Revenue is 5,000.", "not among"),
    # wrong periods
    (TREND, "Revenue in 2024-11 was 4,200, unchanged on 2024-12.", "comparison is with"),
    (TREND, "The highest complete period for Revenue was 2024-07 at 8,400.", "not part of"),
    (TREND, "The highest complete period for Revenue was 2024-12 at 8,400.", "is for 2024-06"),
    (TREND, "Revenue in June 2023 was 8,400.", "not part of"),
    (TREND, "Revenue was 8,400.", "does not state"),
    (TREND, "Revenue was 8,400 last month.", "which period"),
    (TREND, "Revenue was 8,400 in June.", "without a year"),
    (TREND, "Revenue was 8,400 in 2024.", "not part of"),
    ("Total Revenue", "Total Revenue in 2024-06 was 105,000.", "not part of"),
    (ANOMALY, "Revenue in 2024-06 was 4,200.", "typical value"),
    (ANOMALY, "Revenue in 2024-06 was typically 8,400.", "recorded value"),
    (FORECAST, "Revenue was 4,200 in 2025-01.", "forecast"),
    (FORECAST, "Revenue is forecast at 4,200 for 2024-12.", "not part of"),
    # wrong units
    ("Total Revenue", "Total Revenue is $105,000.", "unit the data does not state"),
    ("Total Revenue", "Total Revenue is 105,000 units.", "not about Units"),
    ("Total Revenue", "Total Revenue is 105,000%.", "not a percentage"),
    ("Total Revenue", "Total Revenue is 105,000 million.", "not among"),
    ("Total Revenue", "Total Revenue is 105 million.", "not among"),
    (PRODUCT, "Gamma has 47.6 of total Revenue.", "it is a percentage"),
    (PRODUCT, "Gamma has 50,000% of the total Revenue.", "not a percentage"),
    ("Total Units", "Total Units is 5,000 rows.", "does not count"),
    ("Data quality", "The data has 288 columns.", "does not count"),
    ("Data quality", "The data has 6 rows.", "does not count"),
    # wrong direction, strength, cause, derivation
    (TREND, "Revenue in 2024-12 rose on 2024-11.", "contradicts"),
    ("Strongest correlation", "Units and Unit Price have a strong relationship, r = -0.515.", "moderate"),
    ("Strongest correlation", "Units and Revenue are related, r = -0.515.", "not about Revenue"),
    ("Total Revenue", "Total Revenue is 105,000 because of marketing.", "because"),
    ("Total Revenue", "Total Revenue will reach 105,000.", "will"),
    ("Total Revenue", "Total Revenue is not 105,000.", "negation"),
    (PRODUCT, "Gamma has twice the total Revenue of Alpha.", "not calculated"),
    ("Total Revenue", "Total Revenue is healthy.", "no calculated number"),
    ("Total Revenue", "Total Revenue in Atlantis was 105,000.", "not a name"),
]


@pytest.mark.parametrize("title, text, reason", WRONG, ids=[t for _, t, _ in WRONG])
def test_wrong_claims_are_rejected(critic, run, title, text, reason):
    result = verdict(critic, run, title, text)
    assert result is not None, "a wrong claim was accepted"
    assert reason in result, result


RIGHT = [
    ("Total Revenue", "Total Revenue came to 105,000."),
    ("Total Revenue", "Overall, total sales were 105,000."),
    ("Total Units", "A total of 5,000 units were recorded."),
    ("Average Unit Price", "The average Unit Price is 26.67."),
    (PRODUCT, "Gamma has the highest total Revenue at 50,000 and Alpha the lowest at 25,000."),
    (PRODUCT, "The top product by total Revenue is Gamma, with 47.6% of the total."),
    (PRODUCT, "Total Revenue for Gamma was 50,000."),
    (REGION, "North leads total Revenue with 42,000, while West trails with 10,500."),
    (TREND, "Revenue peaked in June 2024 at 8,400."),
    (TREND, "Revenue in December 2024 was 4,200, unchanged 0% on November 2024."),
    (ANOMALY, "In 2024-06, Revenue was 8,400 against a typical 4,200."),
    (ANOMALY, "One of 24 complete periods is unusual for Revenue."),
    (FORECAST, "The Revenue forecast for January 2025 is 4,200."),
    ("Data quality", "The data has 288 rows and 6 columns."),
]


@pytest.mark.parametrize("title, text", RIGHT, ids=[t for _, t in RIGHT])
def test_correct_rewordings_are_accepted(critic, run, title, text):
    assert verdict(critic, run, title, text) is None


def test_two_groups_with_the_same_value_are_still_told_apart():
    class Fake:
        id, kind, labels, checks = "F1", "group", [], []
        atoms = [Atom(10, "top", measure="Sales", agg="sum", group="North"),
                 Atom(10, "bottom", measure="Sales", agg="sum", group="South")]

    critic = Critic([Fake()], {"groups": {"North", "South", "East"}, "measures": ["Sales"],
                               "columns": ["Region", "Sales"]})
    assert critic.check(agents.Claim("North total Sales were 10.", "F1", "x")) is None
    assert "not part of" in critic.check(agents.Claim("East total Sales were 10.", "F1", "x"))


@pytest.mark.parametrize("text, expected", [
    ("November 2011", "2011-11"), ("Nov 2011", "2011-11"), ("Q3 2011", "2011Q3"),
    ("5 June 2024", "2024-06-05"), ("June 5, 2024", "2024-06-05"), ("May of 2024", "2024-05"),
])
def test_period_wording_is_normalised(text, expected):
    assert normalise_periods(text) == expected
