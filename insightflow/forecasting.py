"""Forecasting with simple methods, compared by rolling backtests.

Every method is fitted again from several past points and scored on the periods that
followed. The newest periods are held back. Repeating the last value is the default:
another method replaces it only if it has a lower backtest error AND does at least as
well on the held-back periods.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import analytics
from .semantic import Model

MIN_PERIODS = 12
NAIVE = "Naive (last value)"
MIN_TRAIN = 8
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


def _drift(train, horizon, season):
    step = (train[-1] - train[0]) / (len(train) - 1)
    return train[-1] + step * np.arange(1, horizon + 1)


def _methods(length: int, season: int | None) -> dict:
    methods = {NAIVE: _naive, "Moving average (3)": _moving_average, "Drift": _drift,
               "Exponential smoothing": _smoothing,
               "Damped trend smoothing": lambda t, h, s: _smoothing(t, h, s, trend="add")}
    if season and length > season:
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


def backtest(values: np.ndarray, method, horizon: int, season, first: int) -> np.ndarray | None:
    """Errors (actual minus forecast) from every origin: one row per origin, one column per step.

    Returns None if the method cannot run from every origin, so that all methods are
    compared on exactly the same periods.
    """
    rows = []
    for origin in range(first, len(values) - horizon + 1):
        try:
            predicted = method(values[:origin], horizon, season)
        except (CannotForecast, ValueError, np.linalg.LinAlgError):
            return None
        if not np.isfinite(predicted).all():
            return None
        rows.append(values[origin:origin + horizon] - predicted)
    return np.array(rows) if rows else None


def forecast(model: Model, measure: str, frequency: str | None = None, horizon: int = 3) -> dict:
    """Choose a method by rolling backtest, then test it once on the held-back periods."""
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
    test = values[-horizon:]
    earlier = values[:-horizon]
    separate = len(earlier) - horizon >= MIN_TRAIN
    window = earlier if separate else values
    # Start late enough that seasonal methods have a full season, if the data allows it.
    first = max(MIN_TRAIN, len(window) - horizon - 23)
    if season and len(window) - horizon >= season + 3:
        first = max(first, season + 1)

    scores, origins, spreads, rows = {}, 0, {}, []
    for name, method in _methods(len(earlier), season).items():
        misses = backtest(window, method, horizon, season, first)
        if misses is None:
            continue
        try:
            tested = errors(test, method(earlier, horizon, season))
        except (CannotForecast, ValueError, np.linalg.LinAlgError):
            continue
        scores[name] = float(np.abs(misses).mean())
        spreads[name] = np.sqrt((misses ** 2).mean(axis=0))
        origins = len(misses)
        rows.append({"method": name, "backtest_MAE": scores[name],
                     **{f"test_{k}": v for k, v in tested.items()}})
    # The backtest winner must also beat the naive forecast on the newest periods,
    # otherwise the advantage is not dependable and the simplest method is kept.
    leader = min(scores, key=lambda n: (scores[n], n != NAIVE))
    newest = {r["method"]: r["test_MAE"] for r in rows}
    best = leader if newest[leader] <= newest[NAIVE] else NAIVE
    future = _methods(len(values), season)[best](values, horizon, season)
    # Approximate 95% band from backtest misses at each step ahead; never narrowing.
    margin = 1.96 * np.maximum.accumulate(spreads[best])
    codes = analytics.FREQUENCIES[frequency]
    start = pd.Period(complete["period"].iloc[-1].split("/")[0] if codes.startswith("W")
                      else complete["period"].iloc[-1], freq=codes)
    future_periods = [str(start + i) for i in range(1, horizon + 1)]
    lower, upper = future - margin, future + margin
    if (values >= 0).all():
        lower, future = np.maximum(lower, 0), np.maximum(future, 0)

    best_row = next(r for r in rows if r["method"] == best)
    if leader == NAIVE:
        why = ("Repeating the last value had the lowest backtest error, so it is used. The history "
               "holds no pattern these methods could reliably extend: read the forecast as "
               "'no change expected', not as a prediction.")
    elif best == NAIVE:
        why = (f"Repeating the last value is used. {leader} did better in the backtests "
               f"({scores[leader]:,.2f} against {scores[NAIVE]:,.2f}) but worse on the newest "
               f"held-back periods ({newest[leader]:,.2f} against {newest[NAIVE]:,.2f}), so its "
               "advantage is not dependable. Read the forecast as 'no change expected'.")
    else:
        why = (f"{best} beat repeating the last value both in the backtests ({scores[best]:,.2f} "
               f"against {scores[NAIVE]:,.2f}) and on the newest held-back periods "
               f"({newest[best]:,.2f} against {newest[NAIVE]:,.2f}).")
    notes = ["The band is an approximation from backtest errors, not a statistical guarantee.",
             "Methods extrapolate past values only; they know nothing about prices, "
             "campaigns or events."]
    if origins < 6:
        notes.append(f"Only {origins} backtest starting point(s) fit in this history, so the "
                     "choice of method is weakly supported.")
    if not separate:
        notes.append("History is short, so the same periods chose the method and measured its "
                     "error; the error shown is optimistic.")
    if table["partial"].any():
        notes.append("Incomplete first or last periods were left out.")
    return {
        "measure": measure, "frequency": frequency, "horizon": horizon, "best": best,
        "why": why, "origins": origins,
        "comparison": pd.DataFrame(rows).sort_values("backtest_MAE", ignore_index=True),
        "history": complete[["period", "value"]].reset_index(drop=True),
        "future": pd.DataFrame({"period": future_periods, "forecast": future, "lower": lower,
                                "upper": upper}),
        "test_error": {k[5:]: v for k, v in best_row.items() if k.startswith("test_")},
        "beats_naive": best != NAIVE,
        "notes": notes,
    }
