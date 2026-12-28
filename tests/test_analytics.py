"""Expected values come from how the SYNTHETIC file is built, not from the code under test.

24 months, 4 regions (factors 4,3,2,1), 3 products (Alpha 10x10, Beta 6x20, Gamma 4x50).
A normal month is (100+120+200) x 10 = 4,200; June 2024 is doubled.
"""
import numpy as np
import pandas as pd
import pytest

from insightflow import analytics, anomaly, forecasting, semantic


def test_known_totals(model):
    values = {k["name"]: k["value"] for k in analytics.kpis(model)}
    assert values["Total Revenue"] == 105_000
    assert values["Total Units"] == 5_000
    assert values["Average Unit Price"] == pytest.approx(80 / 3)
    assert model.primary == "Revenue" and model.date == "Order Date"
    assert model.measures["Unit Price"] == "mean"


def test_known_product_and_region_performance(model):
    products = analytics.group_by(model, "Product", "Revenue")
    assert list(zip(products["Product"], products["value"])) == [
        ("Gamma", 50_000), ("Beta", 30_000), ("Alpha", 25_000)]
    regions = analytics.group_by(model, "Region", "Revenue")
    assert list(regions["value"]) == [42_000, 31_500, 21_000, 10_500]
    assert regions["share"].iloc[0] == pytest.approx(0.4)


def test_known_monthly_revenue_and_growth(model):
    table = analytics.trend(model, "Revenue", "Monthly").set_index("period")
    assert len(table) == 24 and not table["partial"].any()
    assert table.loc["2024-05", "value"] == 4_200 and table.loc["2024-06", "value"] == 8_400
    assert table.loc["2024-06", "growth"] == pytest.approx(1.0)
    assert table.loc["2024-07", "growth"] == pytest.approx(-0.5)


def test_partial_periods_are_marked_for_daily_data():
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", "2024-03-10").astype(str),
                          "sales": 1})
    model = semantic.build(frame)
    table = analytics.trend(model, "sales", "Monthly")
    assert table["partial"].tolist() == [False, False, True]
    assert analytics.trend_summary(table)["latest_period"] == "2024-02"


def test_derived_revenue_is_labelled():
    frame = pd.DataFrame({"Quantity": [2, 3, -1], "Price": [5.0, 10.0, 5.0], "Item": list("abc")})
    model = semantic.build(frame)
    assert model.frame["Revenue"].sum() == 35
    assert any("DERIVED" in note for note in model.notes)
    assert analytics.derived_from(model, "Quantity", "Revenue")
    assert "Revenue" not in frame.columns


def test_correlations_known_value():
    x = np.arange(50)
    model = semantic.build(pd.DataFrame({"a": x, "b": 3 * x + 1, "c": -x}))
    _, pairs = analytics.correlations(model)
    assert pairs["correlation"].abs().tolist() == pytest.approx([1, 1, 1])


def test_record_outliers_and_isolation_forest():
    frame = pd.DataFrame({"amount": [10, 11, 12, 9, 10, 11, 500] * 10,
                          "cost": [5, 6, 5, 6, 5, 6, 5] * 10})
    model = semantic.build(frame)
    for method in ("IQR", "Modified z-score"):
        found = anomaly.records(model, "amount", method)
        assert len(found) == 10 and set(found["amount"]) == {500}
    single = semantic.build(pd.DataFrame({"amount": [10.0] * 30 + [500.0]}))
    assert anomaly.records(single, "amount", "Z-score")["row"].tolist() == [31]
    forest = anomaly.isolation_forest(model, share=0.15)
    assert 500 in set(forest["amount"])
    with pytest.raises(ValueError):
        anomaly.records(model, "amount", "magic")
    with pytest.raises(ValueError):
        anomaly.isolation_forest(semantic.build(frame.head(10)))


def test_planted_anomalous_month_is_the_only_one_flagged(model):
    table = anomaly.periods(model, "Revenue", "Monthly")
    assert table.loc[table["anomaly"], "period"].tolist() == ["2024-06"]


def monthly(values):
    dates = pd.date_range("2020-01-01", periods=len(values), freq="MS").astype(str)
    return semantic.build(pd.DataFrame({"date": dates, "sales": values}))


def test_forecast_follows_a_trend_and_beats_naive():
    result = forecasting.forecast(monthly(np.arange(100, 460, 10)), "sales", "Monthly", 3)
    assert result["beats_naive"]
    assert result["future"]["period"].tolist() == ["2023-01", "2023-02", "2023-03"]
    assert result["future"]["forecast"].iloc[0] == pytest.approx(460, rel=0.03)


def test_forecast_finds_a_season():
    values = [100 + 50 * (month % 12 == 11) + (month % 12) for month in range(60)]
    result = forecasting.forecast(monthly(values), "sales", "Monthly", 6)
    assert result["best"] in ("Seasonal naive", "Holt-Winters")
    assert result["test_error"]["MAE"] < 2


def test_naive_stays_the_default_when_nothing_beats_it():
    walk = 1000 + np.cumsum(np.random.default_rng(3).normal(0, 50, 48))
    result = forecasting.forecast(monthly(walk), "sales", "Monthly", 3)
    table = result["comparison"].set_index("method")
    leader = table["backtest_MAE"].idxmin()
    if not result["beats_naive"]:
        assert result["best"] == forecasting.NAIVE and "Repeating the last value" in result["why"]
        assert result["future"]["forecast"].tolist() == pytest.approx([walk[-1]] * 3)
    else:
        assert table.loc[leader, "test_MAE"] <= table.loc[forecasting.NAIVE, "test_MAE"]


def test_a_backtest_winner_that_fails_on_newest_data_is_not_used(real):
    result = forecasting.forecast(semantic.build(real), "Revenue", "Monthly", 1)
    table = result["comparison"].set_index("method")
    leader = table["backtest_MAE"].idxmin()
    assert leader != forecasting.NAIVE
    assert table.loc[leader, "test_MAE"] > table.loc[forecasting.NAIVE, "test_MAE"]
    assert result["best"] == forecasting.NAIVE and leader in result["why"]


def test_backtest_errors_by_hand():
    misses = forecasting.backtest(np.array([1.0, 2, 3, 4, 5]), forecasting._naive, 2, None, 2)
    assert misses.tolist() == [[1, 2], [1, 2]]


def test_error_metrics_by_hand():
    out = forecasting.errors(np.array([10.0, 20.0]), np.array([12.0, 16.0]))
    assert out == {"MAE": 3.0, "RMSE": pytest.approx(10 ** 0.5), "MAPE_%": pytest.approx(20)}
    assert forecasting.errors(np.array([0.0, 1.0]), np.array([1.0, 1.0]))["MAPE_%"] is None


@pytest.mark.parametrize("model_, message", [
    (semantic.build(pd.DataFrame({"a": [1, 2, 3]})), "no date column"),
    (monthly([1, 2, 3, 4]), "at least 12"),
    (monthly([5] * 30), "constant"),
])
def test_forecast_refuses_unsuitable_data(model_, message):
    measure = next(iter(model_.measures))
    with pytest.raises(forecasting.CannotForecast, match=message):
        forecasting.forecast(model_, measure, "Monthly")
