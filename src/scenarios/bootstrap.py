"""Historical residual bootstrap scenario generation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_bootstrap_scenarios(
    point_forecast: np.ndarray,
    history_df: pd.DataFrame,
    n_scenarios: int,
    seed: int = 42,
) -> np.ndarray:
    """Generate demand scenarios by block-bootstrapping centered historical residuals.

    Preserves empirical cross-product correlation, temporal autocorrelation, and tail spikes.
    """
    rng = np.random.default_rng(seed)
    H, P = point_forecast.shape
    hist = history_df.values.astype(float)
    # Use 7-day rolling mean as local level to extract empirical residuals
    rolling = history_df.rolling(7, min_periods=1).mean().values
    residuals = hist - rolling

    n_hist = len(residuals)
    scenarios = np.zeros((n_scenarios, H, P), dtype=float)
    if n_hist <= H:
        idx = rng.integers(0, n_hist, size=(n_scenarios, H))
        sampled_res = residuals[idx]
    else:
        starts = rng.integers(0, n_hist - H + 1, size=n_scenarios)
        sampled_res = np.stack([residuals[s : s + H] for s in starts], axis=0)

    scenarios = point_forecast[None, :, :] + sampled_res
    return np.maximum(0.0, scenarios)
