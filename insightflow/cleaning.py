"""Cleaning as explicit, previewable operations with an audit trail."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import profiling

LABELS = {
    "trim_text": "Trim and collapse spaces",
    "unify_case": "Unify category spellings",
    "convert_numeric": "Convert text to numbers",
    "convert_date": "Convert text to dates",
    "drop_duplicate_rows": "Remove duplicate rows",
    "drop_column": "Remove duplicate column",
    "fill_median": "Fill missing numbers with the median",
    "fill_label": "Fill missing categories with 'Unknown'",
    "drop_missing": "Remove rows with a missing value",
    "cap_outliers": "Cap outliers at the IQR fences",
}


@dataclass(frozen=True)
class Operation:
    kind: str
    column: str | None = None
    reason: str = ""
    recommended: bool = False

    @property
    def title(self) -> str:
        return LABELS[self.kind] + (f": {self.column}" if self.column else "")


def apply(frame: pd.DataFrame, operation: Operation) -> pd.DataFrame:
    """Return a new frame; the input is never modified."""
    out = frame.copy()
    kind, column = operation.kind, operation.column
    if kind not in LABELS:
        raise ValueError(f"Unknown operation: {kind}")
    if kind != "drop_duplicate_rows" and column not in out.columns:
        raise ValueError(f"Column '{column}' is not in the data.")
    if kind == "trim_text":
        text = out[column].astype("string")
        out[column] = text.str.strip().str.replace(r"\s+", " ", regex=True)
    elif kind == "unify_case":
        text = out[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        most_common = text.groupby(text.str.lower()).agg(lambda s: s.mode().iloc[0])
        out[column] = text.str.lower().map(most_common).astype("string")
    elif kind == "convert_numeric":
        out[column] = profiling.parse_numbers(out[column])
    elif kind == "convert_date":
        out[column] = profiling.parse_dates(out[column])
    elif kind == "drop_duplicate_rows":
        out = out.drop_duplicates().reset_index(drop=True)
    elif kind == "drop_column":
        out = out.drop(columns=[column])
    elif kind == "fill_median":
        numbers = profiling.parse_numbers(out[column]) if out[column].dtype == object else out[column]
        median = numbers.median()
        if pd.api.types.is_integer_dtype(numbers) and median % 1:
            numbers = numbers.astype(float)
        out[column] = numbers.fillna(median)
    elif kind == "fill_label":
        out[column] = out[column].astype("string").fillna("Unknown")
    elif kind == "drop_missing":
        out = out[out[column].notna()].reset_index(drop=True)
    elif kind == "cap_outliers":
        values = out[column].astype(float)
        q1, q3 = values.quantile([0.25, 0.75])
        out[column] = values.clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    return out


def preview(frame: pd.DataFrame, operation: Operation, sample: int = 8) -> dict:
    """What the operation would change, without changing anything."""
    after = apply(frame, operation)
    result = {"rows_before": len(frame), "rows_after": len(after), "cells_changed": 0,
              "columns_before": frame.shape[1], "columns_after": after.shape[1],
              "examples": pd.DataFrame(columns=["row", "before", "after"])}
    column = operation.column
    if len(after) == len(frame) and column in after.columns:
        before_text = frame[column].astype("string").fillna("<missing>")
        after_text = after[column].astype("string").fillna("<missing>")
        changed = before_text != after_text
        result["cells_changed"] = int(changed.sum())
        rows = changed[changed].index[:sample]
        result["examples"] = pd.DataFrame(
            {"row": rows + 1, "before": before_text[rows].to_numpy(),
             "after": after_text[rows].to_numpy()})
    return result


def suggest(frame: pd.DataFrame, report: dict | None = None) -> list[Operation]:
    report = report or profiling.profile(frame)
    types = report["types"]
    operations: list[Operation] = []
    for row in report["findings"].itertuples(index=False):
        column, issue, count = row.column, row.issue, row.count
        kind = types.get(column)
        if issue == "duplicate rows":
            operations.append(Operation("drop_duplicate_rows", None,
                                        f"{count} identical rows. Check they are not real repeats."))
        elif issue == "duplicate column":
            operations.append(Operation("drop_column", column, row.detail, True))
        elif issue == "inconsistent categories":
            operations.append(Operation("unify_case", column, row.detail, True))
        elif issue == "type stored as text":
            name = "convert_numeric" if kind == "numeric" else "convert_date"
            operations.append(Operation(name, column, "Text that reads as " + kind, True))
        elif issue == "missing values":
            if kind == "numeric":
                operations.append(Operation("fill_median", column,
                                            f"{count} missing. Filling changes the distribution."))
            elif kind in ("categorical", "text", "boolean"):
                operations.append(Operation("fill_label", column, f"{count} missing."))
            operations.append(Operation("drop_missing", column, f"{count} rows lack a value."))
        elif issue == "outliers (IQR)" and kind == "numeric" and pd.api.types.is_numeric_dtype(frame[column]):
            operations.append(Operation("cap_outliers", column,
                                        f"{count} unusual values. They may be genuine."))
    return operations


def apply_all(frame: pd.DataFrame, operations: list[Operation]) -> tuple[pd.DataFrame, list[dict]]:
    current, trail = frame, []
    for step, operation in enumerate(operations, 1):
        change = preview(current, operation)
        current = apply(current, operation)
        trail.append({"step": step, "operation": operation.title,
                      "rows_before": change["rows_before"], "rows_after": change["rows_after"],
                      "cells_changed": change["cells_changed"]})
    return current, trail
