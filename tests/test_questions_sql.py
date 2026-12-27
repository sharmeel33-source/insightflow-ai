import pytest

from insightflow import nlq, semantic
from insightflow.database import Database, UnsafeQuery


def ask(question, model, database):
    answer = nlq.ask(question, model, database)
    assert answer.verified
    return answer


def test_total(model, database):
    answer = ask("What is the total revenue?", model, database)
    assert answer.table["value"].iloc[0] == 105_000 and "105,000" in answer.text


@pytest.mark.parametrize("question, winner, value", [
    ("Which product generated the highest sales?", "Gamma", 50_000),
    ("Which region has the lowest performance?", "West", 10_500),
    ("Which product sold the most units?", "Alpha", 2_500),
])
def test_rankings(model, database, question, winner, value):
    answer = ask(question, model, database)
    assert str(answer.table.iloc[0, 0]) == winner and answer.table["value"].iloc[0] == value
    assert len(answer.table) == 1


def test_filters_years_months_and_limits(model, database):
    assert ask("total revenue in North", model, database).table["value"].iloc[0] == 42_000
    assert ask("total revenue in 2023", model, database).table["value"].iloc[0] == 50_400
    assert ask("revenue in June 2024 for West", model, database).table["value"].iloc[0] == 840
    top = ask("top 2 regions by revenue", model, database).table
    assert top["Region"].tolist() == ["North", "South"]


def test_trend_anomaly_correlation_and_count(model, database):
    trend = ask("Show monthly revenue growth.", model, database)
    assert len(trend.table) == 24 and trend.chart == "line"
    unusual = ask("Are there unusual changes in sales?", model, database)
    assert unusual.table.loc[unusual.table["anomaly"], "period"].tolist() == ["2024-06"]
    assert "-0.515" in ask("What are the strongest correlations?", model, database).text
    assert ask("How many regions are there?", model, database).table["value"].iloc[0] == 4
    assert ask("how many rows", model, database).table["value"].iloc[0] == 288


@pytest.mark.parametrize("question", [
    "What is the profit margin?",
    "Which customers contribute most to revenue?",
    "total revenue in France",
    "Why did sales drop?",
    "forecast revenue for next quarter",
    "compare revenue in 2023 and 2024",
    "",
    "'; DROP TABLE data; --",
])
def test_questions_it_cannot_answer_are_refused(model, database, question):
    with pytest.raises(nlq.CannotAnswer):
        nlq.ask(question, model, database)


def test_no_rows_is_reported(model, database):
    with pytest.raises(nlq.CannotAnswer, match="No rows"):
        nlq.ask("total revenue in 1999", model, database)


def test_real_data_questions(real):
    model = semantic.build(real)
    database = Database(model.frame)
    direct = real[real.Country == "France"]
    expected = (direct.Quantity * direct.Price).sum()
    answer = ask("total revenue in France", model, database)
    assert answer.table["value"].iloc[0] == pytest.approx(expected)
    top = ask("Which customers contribute most to revenue?", model, database)
    assert str(top.table["Customer ID"].iloc[0]) == "14646"
    assert "excluded" in top.text
    region = ask("Which region has the lowest performance?", model, database)
    assert "Country" in region.text


@pytest.mark.parametrize("sql", [
    "DROP TABLE data", "DELETE FROM data", "UPDATE data SET Units = 0",
    "INSERT INTO data SELECT * FROM data", "CREATE TABLE x AS SELECT 1",
    "SELECT 1; DROP TABLE data", "COPY data TO 'out.csv'", "ATTACH 'x.db'",
    "SET enable_external_access = true", "PRAGMA database_list", "INSTALL httpfs", "not sql",
])
def test_only_single_select_statements_run(database, sql):
    with pytest.raises(UnsafeQuery):
        database.query(sql)
    assert database.query("SELECT count(*) AS n FROM data")["n"].iloc[0] == 288


def test_select_cannot_reach_files(database, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("a\n1\n")
    with pytest.raises(Exception, match="(?i)permission|disabled"):
        database.query(f"SELECT * FROM read_csv_auto('{secret.as_posix()}')")


def test_hostile_column_names_and_values_stay_data():
    import pandas as pd
    frame = pd.DataFrame({'amount"; DROP TABLE data; --': [1, 2],
                          "name": ["x' OR '1'='1", "y"]})
    model = semantic.build(frame)
    database = Database(model.frame)
    plan = nlq.Plan("total", measure=frame.columns[0],
                    filters=[("name", "=", "x' OR '1'='1")])
    assert nlq.execute(plan, model, database).table["value"].iloc[0] == 1
    assert len(database.query("SELECT * FROM data")) == 2


@pytest.mark.parametrize("question", [
    "monthly revenue", "weekly revenue", "daily quantity", "yearly revenue", "quarterly revenue",
    "monthly average price",
])
def test_trends_are_verified_period_by_period_on_real_data(real, question):
    model = semantic.build(real)
    ask(question, model, Database(model.frame))
