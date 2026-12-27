"""Type detection, column profiles, data-quality findings and the quality score."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

PARSE_SHARE = 0.8  # a text column is numeric/date if this share of values parses
QUALITY_WEIGHTS = {"completeness": 0.40, "uniqueness": 0.20, "validity": 0.25,
                   "consistency": 0.15}
# A whole word ("order id", "zip") or a camel-case suffix ("StockCode", "CustomerID").
_ID_NAME = re.compile(r"(?i:(^|[\s_])(id|code|no|number|key|invoice|zip|postcode|phone)($|[\s_]))"
                      r"|(ID|Id|No|Code|Number|Key)$")


def parse_numbers(series: pd.Series) -> pd.Series:
    """Numbers written as text: thousands separators, currency signs, percentages."""
    text = series.astype("string").str.strip()
    text = text.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    text = text.str.replace(r"[,\s£$€₹%]", "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype(float)


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse text dates.

    Day-first is used when some value can only be read that way. If every value is
    ambiguous (both parts 12 or under) month-first is assumed.
    """
    text = series.astype("string").str.strip()
    if not text.str.contains(r"\d{1,4}[-/.\s][A-Za-z0-9]{1,4}[-/.\s]\d{1,4}", regex=True,
                             na=False).any():
        return pd.Series(pd.NaT, index=series.index)
    iso = text.str.match(r"^\d{4}-", na=False).mean() > 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # A leading number above 12 can only be a day; one such value settles the column.
        parts = text.str.extract(r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}").astype("Float64")
        dayfirst = not iso and bool((parts[0] > 12).any()) and not bool((parts[1] > 12).any())
        return pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=dayfirst)


def infer_type(series: pd.Series, name: str = "") -> str:
    """One of: numeric, datetime, boolean, identifier, categorical, text, empty."""
    values = series.dropna()
    if values.empty:
        return "empty"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    unique = values.nunique()
    if pd.api.types.is_numeric_dtype(series):
        whole = bool(np.all(np.mod(values.to_numpy(float), 1) == 0))
        if whole and _ID_NAME.search(name):
            return "identifier"
        return "numeric"
    sample = values if len(values) <= 5000 else values.sample(5000, random_state=0)
    if _ID_NAME.search(name) and unique > max(20, 0.02 * len(values)):
        return "identifier"
    if parse_numbers(sample).notna().mean() >= PARSE_SHARE:
        return "numeric"
    if parse_dates(sample).notna().mean() >= PARSE_SHARE:
        return "datetime"
    if set(sample.astype(str).str.strip().str.lower()) <= {"yes", "no", "true", "false", "y", "n"}:
        return "boolean"
    if unique <= 50 or unique / len(values) < 0.5:
        return "categorical"
    if unique / len(values) > 0.95 and sample.astype(str).str.len().mean() < 30:
        return "identifier"
    return "text"


def column_types(frame: pd.DataFrame) -> dict[str, str]:
    return {c: infer_type(frame[c], c) for c in frame.columns}


def typed(frame: pd.DataFrame, types: dict[str, str] | None = None) -> pd.DataFrame:
    """A copy with numeric and date text converted, for analysis. The input is unchanged."""
    types = types or column_types(frame)
    out = frame.copy()
    for column, kind in types.items():
        if kind == "numeric" and not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = parse_numbers(out[column])
        elif kind == "datetime" and not pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = parse_dates(out[column])
        elif kind == "identifier" and pd.api.types.is_numeric_dtype(out[column]):
            # An ID is a label: show 14646, not 14646.0, and never add it up.
            out[column] = out[column].astype("Int64").astype("string")
        elif kind in ("categorical", "text", "identifier", "boolean") and out[column].dtype == object:
            out[column] = out[column].astype("string")
    return out


def variant_groups(series: pd.Series) -> dict[str, list[str]]:
    """Category spellings that differ only in case or surrounding/repeated spaces."""
    values = pd.Series(series.dropna().unique()).astype(str)
    key = values.str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
    return {k: sorted(v) for k, v in values.groupby(key) if len(v) > 1}


def outlier_mask(series: pd.Series) -> pd.Series:
    values = series.astype(float)
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    if not iqr > 0:
        return pd.Series(False, index=series.index)
    return (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)


def duplicate_columns(frame: pd.DataFrame) -> list[tuple[str, str]]:
    seen: dict[int, str] = {}
    pairs = []
    for column in frame.columns:
        key = int(pd.util.hash_pandas_object(frame[column].astype("string"), index=False)
                  .to_numpy().sum())
        if key in seen and frame[column].astype("string").equals(frame[seen[key]].astype("string")):
            pairs.append((seen[key], column))
        else:
            seen[key] = column
    return pairs


def profile(frame: pd.DataFrame) -> dict:
    """Column table, findings and score. Read-only."""
    types = column_types(frame)
    rows, findings = [], []
    valid_cells = checked_cells = consistent = categorical_cells = 0

    def add(column, issue, count, detail):
        findings.append({"column": column, "issue": issue, "count": int(count), "detail": detail})

    for column, kind in types.items():
        series = frame[column]
        present = series.dropna()
        missing = int(series.isna().sum())
        unique = int(present.nunique())
        rows.append({"column": column, "type": kind, "missing": missing,
                     "missing_%": round(100 * missing / len(frame), 2), "unique": unique,
                     "example": str(present.iloc[0])[:40] if len(present) else ""})
        if missing:
            add(column, "missing values", missing, f"{missing / len(frame):.1%} of rows")
        checked_cells += len(present)
        valid_cells += len(present)
        if kind in ("numeric", "datetime") and not (
                pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series)):
            parsed = parse_numbers(present) if kind == "numeric" else parse_dates(present)
            bad = int(parsed.isna().sum())
            valid_cells -= bad
            if bad:
                add(column, "invalid dates" if kind == "datetime" else "invalid numbers", bad,
                    f"text that is not a {'date' if kind == 'datetime' else 'number'}")
            add(column, "type stored as text", len(present) - bad, f"looks {kind}")
        if kind in ("categorical", "boolean", "text"):
            categorical_cells += len(present)
            variants = variant_groups(series)
            affected = 0
            for spellings in variants.values():
                counts = present.astype(str).value_counts().reindex(spellings).fillna(0)
                affected += int(counts.sum() - counts.max())
            consistent += len(present) - affected
            if affected:
                add(column, "inconsistent categories", affected,
                    "; ".join("/".join(repr(s) for s in v) for v in list(variants.values())[:3]))
        if kind == "numeric":
            numbers = series if pd.api.types.is_numeric_dtype(series) else parse_numbers(series)
            count = int(outlier_mask(numbers).sum())
            if count:
                add(column, "outliers (IQR)", count, "unusual values, not necessarily errors")
            negative = int((numbers < 0).sum())
            if 0 < negative < 0.1 * len(present):
                add(column, "suspicious values", negative, "negative in a mostly positive column")
        if kind == "datetime":
            dates = series if pd.api.types.is_datetime64_any_dtype(series) else parse_dates(series)
            odd = int(((dates < "1900-01-01") | (dates > "2100-01-01")).sum())
            if odd:
                add(column, "suspicious values", odd, "dates before 1900 or after 2100")
        if kind == "identifier":
            add(column, "potential identifier", unique, "excluded from totals and correlations")
        if kind in ("categorical", "text") and unique > 100:
            add(column, "high cardinality", unique, "too many values to chart in full")
        if unique == 1:
            add(column, "constant column", len(present), "a single value")

    duplicate_rows = int(frame.duplicated().sum())
    if duplicate_rows:
        add("(rows)", "duplicate rows", duplicate_rows, "identical in every column")
    for first, second in duplicate_columns(frame):
        add(second, "duplicate column", len(frame), f"same values as {first}")

    components = {
        "completeness": 1 - frame.isna().to_numpy().mean(),
        "uniqueness": 1 - duplicate_rows / len(frame),
        "validity": valid_cells / checked_cells if checked_cells else 1.0,
        "consistency": consistent / categorical_cells if categorical_cells else 1.0,
    }
    score = 100 * sum(QUALITY_WEIGHTS[k] * v for k, v in components.items())
    return {
        "rows": len(frame), "columns": frame.shape[1], "types": types,
        "column_table": pd.DataFrame(rows),
        "findings": pd.DataFrame(findings, columns=["column", "issue", "count", "detail"]),
        "score": round(float(score), 1),
        "components": {k: round(float(v), 4) for k, v in components.items()},
    }
