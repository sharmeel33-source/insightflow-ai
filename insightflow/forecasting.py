"""Forecasting with simple, explainable methods and an honest holdout."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import analytics
from .semantic import Model

MIN_PERIODS = 12
SEASON = {"Daily": 7, "Weekly": 52, "Monthly": 12, "Quarterly": 4}


class CannotForecast(ValueError):
    pass


def _naive(train: np.ndarray, horizon: int, season: int) -> np.ndarray:
    return np.repeat(train[-1], horizon)


def _moving_average(train, horizon, season):
    return np.repeat(train[-min(3, len(train)):].mean(), horizon)


def _seasonal_naive(train, horizon, season):
    if len(train) < season:
        raise CannotForecast("not a full season")
    return np.resize(train[-season:], horizon)


def _smoothing(train, horizon, season, trend=None, seasonal=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(train, trend=trend, seasonal=seasonal,
                                   seasonal_periods=season if seasonal else None,
                                   damped_trend=trend is not None,
                                   initialization_method="estimated").fit()
    return np.asarray(fit.forecast(horizon))


def _methods(length: int, season: int | None) -> dict:
    methods = {"Naive (last value)": _naive, "Moving average (3)": _moving_average,
               "Exponential smoothing": _smoothing,
               "Damped trend smoothing": lambda t, h, s: _smoothing(t, h, s, trend="add")}
    if season and length >= 2 * season:
        methods["Seasonal naive"] = _seasonal_naive
    if season and length >= 3 * season:
        methods["Holt-Winters"] = lambda t, h, s: _smoothing(t, h, s, "add", "add")
    return methods


def errors(actual: np.ndarray, predicted: np.ndarray) -> dict:
    difference = actual - predicted
    out = {"MAE": float(np.abs(difference).mean()),
           "RMSE": float(np.sqrt((difference ** 2).mean())), "MAPE_%": None}
    if (actual > 0).all():  # undefined for zeros and misleading for negatives
        out["MAPE_%"] = float(100 * np.abs(difference / actual).mean())
    return out


def forecast(model: Model, measure: str, frequency: str | None = None, horizon: int = 3) -> dict:
    """Choose a method on a validation window, report error on a later test window.

    With too little history for both, one holdout does both jobs and says so.
    """
    if model.date is None:
        raise CannotForecast("There is no date column, so there is nothing to forecast over time.")
    frequency = frequency or analytics.default_frequency(model.frame[model.date].dropna())
    table = analytics.trend(model, measure, frequency)
    complete = table[~table["partial"]].dropna(subset=["value"])
    values = complete["value"].to_numpy(float)
    if len(values) < MIN_PERIODS:
        raise CannotForecast(f"Only {len(values)} complete {frequency.lower()} periods; at least "
                             f"{MIN_PERIODS} are needed.")
    if np.allclose(values, values[0]):
        raise CannotForecast("The series is constant.")
    horizon = max(1, min(int(horizon), len(values) // 4))
    season = SEASON.get(frequency)
    separate = len(values) - 2 * horizon >= MIN_PERIODS - horizon
    test = values[-horizon:]
    before_test = values[:-horizon]
    selection_actual = before_test[-horizon:] if separate else test
    selection_train = before_test[:-horizon] if separate else before_test

    scores, rows = {}, []
    for name, method in _methods(len(before_test), season).items():
        try:
            chosen_on = errors(selection_actual, method(selection_train, horizon, season))
            tested = errors(test, method(before_test, horizon, season))
        except (CannotForecast, ValueError, np.linalg.LinAlgError):
            continue
        scores[name] = chosen_on["MAE"]
        rows.append({"method": name, "selection_MAE": chosen_on["MAE"],
                     **{f"test_{k}": v for k, v in tested.items()}})
    best = min(scores, key=scores.get)
    method = _methods(len(values), season)[best]
    future = method(values, horizon, season)
    spread = next(r["test_RMSE"] for r in rows if r["method"] == best)
    # Approximate 95% band that widens with distance. Not a formal prediction interval.
    margin = 1.96 * spread * np.sqrt(np.arange(1, horizon + 1))
    codes = analytics.FREQUENCIES[frequency]
    start = pd.Period(complete["period"].iloc[-1].split("/")[0] if codes.startswith("W")
                      else complete["period"].iloc[-1], freq=codes)
    future_periods = [str(start + i) for i in range(1, horizon + 1)]
    lower = future - margin
    if (values >= 0).all():
        lower, future = np.maximum(lower, 0), np.maximum(future, 0)
    notes = ["The band is an approximation from the test error, not a statistical guarantee.",
             "Methods extrapolate past values only; they know nothing about prices, "
             "campaigns or events."]
    if not separate:
        notes.append("History is short, so the same periods chose the method and measured its "
                     "error; the error shown is optimistic.")
    if table["partial"].any():
        notes.append("Incomplete first or last periods were left out.")
    return {
        "measure": measure, "frequency": frequency, "horizon": horizon, "best": best,
        "comparison": pd.DataFrame(rows).sort_values("selection_MAE", ignore_index=True),
        "history": complete[["period", "value"]].reset_index(drop=True),
        "future": pd.DataFrame({"period": future_periods, "forecast": future, "lower": lower,
                                "upper": future + margin}),
        "test_error": {k[5:]: v for k, v in next(r for r in rows if r["method"] == best).items()
                       if k.startswith("test_")},
        "beats_naive": scores[best] < scores["Naive (last value)"],
        "notes": notes,
    }
