"""Deterministic analytics. These numbers are the source of truth for everything else."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .semantic import Model, chartable

FREQUENCIES = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


def default_frequency(dates: pd.Series) -> str:
    span = (dates.max() - dates.min()).days
    if span > 365 * 5:
        return "Yearly"
    if span > 120:
        return "Monthly"
    if span > 28:
        return "Weekly"
    return "Daily"


def kpis(model: Model) -> list[dict]:
    """Headline values, each with the reason it was chosen."""
    data = model.frame
    out = [{"name": "Rows", "value": float(len(data)), "column": None, "agg": "count",
            "why": "Size of the dataset."}]
    ordered = sorted(model.measures, key=lambda c: c != model.primary)
    for column in ordered[:4]:
        how = model.measures[column]
        value = data[column].sum() if how == "sum" else data[column].mean()
        why = ("Numeric and additive across rows, so it is totalled." if how == "sum" else
               "A price, rate, score or level: adding it up is meaningless, so it is averaged.")
        out.append({"name": f"{'Total' if how == 'sum' else 'Average'} {column}",
                    "value": float(value), "column": column, "agg": how, "why": why})
    for column in model.identifiers[:2]:
        out.append({"name": f"Distinct {column}", "value": float(data[column].nunique()),
                    "column": column, "agg": "nunique",
                    "why": "An identifier, so counting distinct values is meaningful."})
    return out


def group_by(model: Model, dimension: str, measure: str, agg: str | None = None) -> pd.DataFrame:
    """One row per value of the dimension, largest first."""
    agg = agg or model.measures.get(measure, "sum")
    grouped = model.frame.groupby(dimension, observed=True, dropna=True)[measure]
    out = grouped.agg(value=agg, rows="size").reset_index()
    if agg == "sum":
        total = out["value"].sum()
        out["share"] = out["value"] / total if total > 0 and (out["value"] >= 0).all() else np.nan
    return out.sort_values("value", ascending=False, ignore_index=True)


def trend(model: Model, measure: str, frequency: str | None = None,
          agg: str | None = None) -> pd.DataFrame:
    """Totals per period. Edge periods the data only partly covers are marked."""
    if model.date is None:
        raise ValueError("This dataset has no date column.")
    data = model.frame[[model.date, measure]].dropna(subset=[model.date])
    if data.empty:
        raise ValueError("No usable dates.")
    frequency = frequency or default_frequency(data[model.date])
    code = FREQUENCIES[frequency]
    agg = agg or model.measures.get(measure, "sum")
    series = data.groupby(data[model.date].dt.to_period(code))[measure].agg(agg)
    full = pd.period_range(series.index.min(), series.index.max(), freq=code)
    series = series.reindex(full, fill_value=0 if agg in ("sum", "count") else np.nan)
    out = pd.DataFrame({"period": series.index.astype(str), "start": series.index.start_time,
                        "value": series.to_numpy(float)})
    out["growth"] = out["value"].pct_change(fill_method=None).where(out["value"].shift() > 0)
    out["partial"] = False
    first, last = data[model.date].min().normalize(), data[model.date].max().normalize()
    # Data often has gaps at weekends, so allow a few days of slack for longer periods.
    slack = pd.Timedelta(days={"D": 0, "W-SUN": 1, "M": 3, "Q": 5, "Y": 7}[code])
    if first - series.index[0].start_time > slack:
        out.loc[out.index[0], "partial"] = True
    # A date can stand for a whole period (month-stamped files), so allow for the usual gap.
    step = data[model.date].dt.normalize().drop_duplicates().sort_values().diff().median()
    covered = last + max(step - pd.Timedelta(days=1), pd.Timedelta(0)) if pd.notna(step) else last
    if series.index[-1].end_time.normalize() - covered > slack:
        out.loc[out.index[-1], "partial"] = True
    return out


def trend_summary(table: pd.DataFrame) -> dict | None:
    """Latest complete period against the one before, and the overall direction."""
    complete = table[~table["partial"]].dropna(subset=["value"])
    if len(complete) < 2:
        return None
    last, previous = complete.iloc[-1], complete.iloc[-2]
    slope = float(np.polyfit(np.arange(len(complete)), complete["value"], 1)[0])
    best = complete.loc[complete["value"].idxmax()]
    return {
        "periods": len(complete), "latest_period": last["period"],
        "latest_value": float(last["value"]), "previous_period": previous["period"],
        "previous_value": float(previous["value"]),
        "change_pct": float(100 * (last["value"] / previous["value"] - 1))
        if previous["value"] > 0 else None,
        "slope_per_period": slope, "best_period": best["period"], "best_value": float(best["value"]),
    }


def correlations(model: Model, method: str = "pearson") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matrix of numeric measures and the pairs ordered by strength."""
    columns = [c for c in model.measures if model.frame[c].nunique() > 1]
    if len(columns) < 2:
        return pd.DataFrame(), pd.DataFrame(columns=["first", "second", "correlation"])
    matrix = model.frame[columns].corr(method=method, min_periods=10)
    pairs = [(a, b, float(matrix.loc[a, b])) for i, a in enumerate(columns)
             for b in columns[i + 1:] if pd.notna(matrix.loc[a, b])]
    table = pd.DataFrame(pairs, columns=["first", "second", "correlation"])
    order = table["correlation"].abs().sort_values(ascending=False).index
    return matrix, table.reindex(order).reset_index(drop=True)


def derived_from(model: Model, first: str, second: str) -> bool:
    """True if a correlation is built in because Revenue was computed from the other column."""
    derived = any("DERIVED" in n for n in model.notes)
    return derived and "Revenue" in (first, second)


def describe(model: Model) -> pd.DataFrame:
    if not model.measures:
        return pd.DataFrame()
    table = model.frame[list(model.measures)].describe().T
    table["median"] = model.frame[list(model.measures)].median()
    return table.reset_index(names="column")


def default_dimensions(model: Model, count: int = 3) -> list[str]:
    return chartable(model)[:count]
