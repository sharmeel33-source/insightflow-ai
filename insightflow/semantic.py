"""Decide what each column means for analysis, and say why."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from . import profiling

# Averaged rather than summed: adding these across rows is meaningless.
_NON_ADDITIVE = re.compile(r"price|rate|ratio|percent|%|age|score|rating|level|year|month|"
                           r"salary|distance|temperature|satisfaction", re.I)
_REVENUE = re.compile(r"revenue|sales|turnover|amount|total|income|spend|value", re.I)
_MONEY = re.compile(r"price|revenue|amount", re.I)
_QUANTITY = re.compile(r"quantity|qty|units", re.I)
_UNIT_PRICE = re.compile(r"(unit\s*)?price|unit\s*cost", re.I)


@dataclass
class Model:
    frame: pd.DataFrame  # typed copy, plus any derived column
    types: dict[str, str]
    measures: dict[str, str] = field(default_factory=dict)  # column -> "sum" or "mean"
    dimensions: list[str] = field(default_factory=list)
    identifiers: list[str] = field(default_factory=list)
    date: str | None = None
    primary: str | None = None
    notes: list[str] = field(default_factory=list)
    currency: str | None = None  # only when the source states it

    def unit(self, column) -> str | None:
        """The currency of a money column, or None."""
        return self.currency if self.currency and _MONEY.search(str(column)) else None


def build(frame: pd.DataFrame) -> Model:
    types = profiling.column_types(frame)
    data = profiling.typed(frame, types)
    model = Model(frame=data, types=types, currency=frame.attrs.get("currency"))
    for column, kind in types.items():
        if kind == "numeric":
            model.measures[column] = "mean" if _NON_ADDITIVE.search(column) else "sum"
        elif kind in ("categorical", "boolean", "text", "identifier"):
            if data[column].nunique() > 1:
                model.dimensions.append(column)
            if kind == "identifier":
                model.identifiers.append(column)
    dates = [c for c, k in types.items() if k == "datetime" and data[c].notna().any()]
    if dates:
        model.date = max(dates, key=lambda c: data[c].nunique())
        model.notes.append(f"'{model.date}' is used as the time axis (most distinct dates).")

    revenue = [c for c, how in model.measures.items() if how == "sum" and _REVENUE.search(c)]
    quantity = next((c for c in model.measures if _QUANTITY.search(c)), None)
    price = next((c for c in model.measures if _UNIT_PRICE.search(c)), None)
    if not revenue and quantity and price and "Revenue" not in data.columns:
        data["Revenue"] = data[quantity] * data[price]
        model.types["Revenue"] = "numeric"
        model.measures["Revenue"] = "sum"
        revenue = ["Revenue"]
        model.notes.append(f"'Revenue' is DERIVED as {quantity} x {price}; it is not in the file. "
                           "Negative quantities (returns, cancellations) reduce it.")
    summable = [c for c, how in model.measures.items() if how == "sum"]
    model.primary = (revenue or summable or list(model.measures) or [None])[0]
    return model


def chartable(model: Model, limit: int = 1000) -> list[str]:
    """Dimensions that make sensible groupings, fewest values first."""
    counts = {c: model.frame[c].nunique() for c in model.dimensions}
    usable = [c for c, n in counts.items() if 2 <= n <= limit and c not in model.identifiers]
    return sorted(usable, key=lambda c: (counts[c] > 60, counts[c]))
