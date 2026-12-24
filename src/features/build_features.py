"""Temporal and business feature engineering for ML forecasting models."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def build_tabular_features(
    series: pd.Series,
    lags: Tuple[int, ...] = (1, 2, 3, 7, 14, 21, 28),
    windows: Tuple[int, ...] = (7, 14, 28),
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build supervised lag, rolling, and calendar features for a univariate demand series."""
    df = pd.DataFrame({"y": series.astype(float)})
    idx = pd.to_datetime(series.index)

    df["day_of_week"] = idx.dayofweek
    df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    day_of_year = idx.dayofyear
    df["sin_annual"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    df["cos_annual"] = np.cos(2.0 * np.pi * day_of_year / 365.25)
    df["sin_weekly"] = np.sin(2.0 * np.pi * idx.dayofweek / 7.0)
    df["cos_weekly"] = np.cos(2.0 * np.pi * idx.dayofweek / 7.0)

    for lag in lags:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    shifted = df["y"].shift(1)
    for w in windows:
        df[f"roll_mean_{w}"] = shifted.rolling(w, min_periods=1).mean()
        df[f"roll_std_{w}"] = shifted.rolling(w, min_periods=1).std().fillna(0.0)

    df = df.dropna()
    X = df.drop(columns=["y"])
    y = df["y"]
    return X, y


def create_sequence_windows(
    values: np.ndarray,
    context_length: int,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding (X, Y) windows from a 2D array of shape (T, n_features)."""
    T, F = values.shape
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for start in range(0, T - context_length - horizon + 1):
        xs.append(values[start : start + context_length])
        ys.append(values[start + context_length : start + context_length + horizon])
    if not xs:
        raise ValueError(
            f"Series length {T} too short for context_length={context_length} and horizon={horizon}."
        )
    return np.stack(xs, axis=0), np.stack(ys, axis=0)
