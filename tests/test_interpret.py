"""Validation of plans from a local model, with hand-written replies. No model runs here."""
import pytest

from insightflow import interpret, nlq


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
