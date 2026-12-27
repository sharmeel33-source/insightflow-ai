"""Flag unusual records and periods. Unusual is not the same as wrong or fraudulent."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import analytics, profiling
from .semantic import Model

CAVEAT = ("Flagged means statistically unusual. It may be legitimate (a bulk order, a "
          "seasonal peak, a return) and needs a person to check it.")


def _robust_z(values: pd.Series) -> pd.Series:
    """Modified z-score (median and MAD), with a mean-deviation fallback when MAD is zero."""
    deviation = values - values.median()
    mad = deviation.abs().median()
    if mad > 0:
        return 0.6745 * deviation / mad
    spread = deviation.abs().mean()
    return deviation / (1.2533 * spread) if spread > 0 else deviation * 0.0


def records(model: Model, column: str, method: str = "IQR", threshold: float = 3.5) -> pd.DataFrame:
    """Unusual rows of one numeric column."""
    values = model.frame[column].astype(float)
    if method == "IQR":
        mask = profiling.outlier_mask(values)
        score = (values - values.median()).abs()
        why = "outside 1.5 interquartile ranges of the middle half"
    elif method == "Z-score":
        std = values.std()
        score = (values - values.mean()) / std if std > 0 else values * 0.0
        mask = score.abs() > 3
        why = "more than 3 standard deviations from the mean"
    elif method == "Modified z-score":
        score = _robust_z(values)
        mask = score.abs() > threshold
        why = f"modified z-score beyond {threshold} (median and MAD)"
    else:
        raise ValueError(f"Unknown method: {method}")
    mask = mask.fillna(False)
    out = model.frame[mask].copy()
    out.insert(0, "row", out.index + 1)
    out.insert(1, "why", f"{column} is {why}")
    order = score[mask].abs().sort_values(ascending=False).index
    return out.loc[order]


def isolation_forest(model: Model, share: float = 0.01, columns: list[str] | None = None) -> pd.DataFrame:
    """Rows whose combination of numeric values is unusual. The share is a chosen setting."""
    columns = columns or list(model.measures)
    data = model.frame[columns].astype(float)
    data = data.fillna(data.median()).dropna(axis=1)
    if len(data) < 50 or data.shape[1] < 2:
        raise ValueError("Isolation Forest needs at least 50 rows and 2 numeric columns.")
    forest = IsolationForest(contamination=share, random_state=42).fit(data)
    mask = forest.predict(data) == -1
    out = model.frame[mask].copy()
    out.insert(0, "row", out.index + 1)
    out.insert(1, "why", "unusual combination of " + ", ".join(data.columns))
    return out.iloc[np.argsort(forest.score_samples(data)[mask])]


def periods(model: Model, measure: str, frequency: str | None = None,
            threshold: float = 3.5, window: int = 7) -> pd.DataFrame:
    """Complete periods that stand apart from the surrounding rolling median."""
    table = analytics.trend(model, measure, frequency)
    complete = table[~table["partial"]].dropna(subset=["value"]).reset_index(drop=True)
    if len(complete) < 8:
        raise ValueError("At least 8 complete periods are needed to judge unusual periods.")
    expected = complete["value"].rolling(window, center=True, min_periods=3).median()
    score = _robust_z(complete["value"] - expected)
    # Also require a material difference, so tiny wobbles in flat series are ignored.
    material = (complete["value"] - expected).abs() > 0.1 * expected.abs()
    out = complete.assign(expected=expected, score=score)
    out["anomaly"] = (score.abs() > threshold) & material
    return out
