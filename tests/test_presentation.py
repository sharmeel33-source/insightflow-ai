"""How the REAL sample is shown: names, currency, and "top three" answers."""
from pathlib import Path

import pytest

from insightflow import agents, interpret, nlq, semantic, ui
from insightflow.database import Database

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / ui.REAL_SAMPLE


@pytest.fixture(scope="module")
def real():
    from insightflow import ingestion
    frame, _ = ingestion.load(ui.REAL_SAMPLE, SAMPLE.read_bytes())
    frame["Country"] = frame["Country"].replace("EIRE", "Ireland (EIRE)")
    frame.attrs["currency"] = "GBP"
    model = semantic.build(frame)
    database = Database(model.frame)
    yield frame, model, database
    database.close()


def test_top_three_names_all_three_with_currency(real):
    _, model, database = real
    answer = nlq.ask("top three countries by revenue", model, database)
    assert answer.verified and len(answer.table) == 3
    assert "Ireland (EIRE) (GBP 610,244.27)" in answer.text
    for country in answer.table["Country"]:
        assert country in answer.text


def test_a_model_plan_names_as_many_as_the_question_asks(real):
    _, model, database = real
    question = "Which three nations are our best markets by money?"
    reply = {"answerable": True, "intent": "group", "number_column": "Revenue", "aggregation": "sum",
             "group_by": "Country", "filters": [], "order": "highest", "limit": 1}
    answer = nlq.execute(interpret.to_plan(reply, question, model), model, database)
    assert len(answer.table) == 3
    assert all(country in answer.text for country in answer.table["Country"])


@pytest.mark.parametrize("name", ["EIRE", "Ireland", "Ireland (EIRE)"])
def test_every_name_of_ireland_still_filters(real, name):
    _, model, database = real
    answer = nlq.ask(f"total revenue in {name}", model, database)
    assert "for Ireland (EIRE) is GBP 610,244.27" in answer.text


def test_the_critic_accepts_statements_that_state_the_currency(real):
    frame = real[0]
    run = agents.run_workflow(frame)
    assert run.ok and not run.rejected, [(c.text, why) for c, why in run.rejected]
    assert any("GBP " in claim.text for claim in run.approved)


def test_data_without_a_stated_currency_gets_none(real):
    frame = real[0].copy()
    frame.attrs.clear()
    assert semantic.build(frame).unit("Revenue") is None
