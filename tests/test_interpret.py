"""Validation of plans from a local model, with hand-written replies. No model runs here."""
import pandas as pd
import pytest

from insightflow import interpret, nlq, semantic


def reply(**changes):
    base = {"answerable": True, "intent": "total", "number_column": "Revenue",
            "aggregation": "sum", "group_by": None, "filters": [], "order": "highest",
            "limit": 10, "frequency": "Monthly"}
    return {**base, **changes}


def answer(model, database, question, **changes):
    return nlq.execute(interpret.to_plan(reply(**changes), question, model), model, database)


def test_a_valid_plan_is_calculated_by_sql(model, database):
    result = answer(model, database, "How much money came in altogether?")
    assert result.verified and "105,000" in result.text and result.sql.startswith("SELECT")


def test_filters_must_exist_and_be_asked_for(model, database):
    north = {"column": "Region", "value": "north"}
    result = answer(model, database, "money from the north area", filters=[north])
    assert "42,000" in result.text
    unasked = answer(model, database, "money overall", filters=[north])
    assert "105,000" in unasked.text
    with pytest.raises(nlq.CannotAnswer, match="does not appear"):
        answer(model, database, "money from Mars", filters=[{"column": "Region", "value": "Mars"}])


def test_a_year_in_the_question_is_applied_even_if_the_model_forgets(model, database):
    plan = interpret.to_plan(reply(), "What came in during 2024?", model)
    assert ("Order Date", "year", 2024) in plan.filters


@pytest.mark.parametrize("question, changes, message", [
    ("Total for Atlantis please", {}, "Atlantis"),
    ("Total money", {"number_column": "Profit"}, "does not exist"),
    ("Total money", {"number_column": "Region"}, "not a number"),
    ("Total money", {"answerable": False}, "found no column"),
    ("Split it", {"intent": "group"}, "which column"),
    ("Total money", {"number_column": None}, "which number"),
])
def test_bad_plans_are_refused(model, question, changes, message):
    with pytest.raises(nlq.CannotAnswer, match=message):
        interpret.to_plan(reply(**changes), question, model)


@pytest.mark.parametrize("question", [
    "Why did sales change?", "What will revenue be next year?", "What is our profit margin?",
    "Which salesperson sold the most?",
])
def test_questions_a_table_cannot_answer_never_reach_the_model(model, question, monkeypatch):
    monkeypatch.setattr(interpret.llm, "_json", lambda *a: pytest.fail("the model was called"))
    with pytest.raises(nlq.CannotAnswer):
        interpret.interpret(question, model, "stub")


def test_reply_shape_only_offers_real_columns(model):
    shape = interpret.schema(model)["properties"]
    assert shape["number_column"]["enum"] == [*model.measures, None]
    assert "Region" in shape["group_by"]["enum"] and "Revenue" not in shape["group_by"]["enum"]


@pytest.mark.parametrize("question, wrong_reply, expected", [
    ("How many units were sold altogether?", {"intent": "count", "number_column": None}, "Quantity"),
    ("How many units did the North buy?", {"intent": "count", "number_column": "Revenue"}, "Quantity"),
    ("How many items were shipped in total?", {"intent": "count", "number_column": None}, "Quantity"),
    ("Give me the quantity that went out", {"intent": "total", "number_column": "Revenue"}, "Quantity"),
])
def test_units_are_added_up_not_counted_as_rows(real_model, question, wrong_reply, expected):
    question = question.replace("the North", "Germany")
    plan = interpret.to_plan(reply(**wrong_reply), question, real_model)
    assert (plan.intent, plan.measure, plan.agg) == ("total", expected, "sum")


@pytest.mark.parametrize("question", [
    "How many rows are there?", "How many transaction lines are there?", "Number of records",
])
def test_rows_are_counted_even_if_the_model_adds_up_units(real_model, question):
    plan = interpret.to_plan(reply(intent="total", number_column="Quantity"), question, real_model)
    assert (plan.intent, plan.measure, plan.dimension) == ("count", None, None)


def test_which_country_took_most_units_stays_grouped(real_model):
    plan = interpret.to_plan(reply(intent="count", number_column=None, group_by="Country", limit=1),
                             "Which country took the most units?", real_model)
    assert (plan.intent, plan.measure, plan.dimension) == ("group", "Quantity", "Country")


@pytest.mark.parametrize("question", [
    "How many different items did we sell?", "What is the revenue per unit sold?",
    "What is the average unit price?",
])
def test_these_are_not_treated_as_a_count_of_units(real_model, question):
    assert not nlq.asks_quantity(question, real_model)


def test_units_without_a_quantity_column_is_refused():
    frame = pd.DataFrame({"Region": ["a", "b"] * 5, "Amount": range(10)})
    with pytest.raises(nlq.CannotAnswer, match="no quantity"):
        interpret.to_plan(reply(intent="count", number_column=None), "How many units were sold?",
                          semantic.build(frame))


@pytest.fixture(scope="module")
def real_model(real):
    return semantic.build(real)


@pytest.mark.parametrize("question", [
    "How many items were sold to Germany?", "How many units did we sell in Germany?",
    "number of units sold in Germany",
])
def test_the_parser_adds_up_units(real_model, question):
    plan = nlq.parse(question, real_model)
    assert (plan.intent, plan.measure, plan.agg) == ("total", "Quantity", "sum")
    assert ("Country", "=", "Germany") in plan.filters


def test_the_parser_still_counts_different_products(real_model):
    assert nlq.parse("How many different items did we sell?", real_model).intent == "count"
