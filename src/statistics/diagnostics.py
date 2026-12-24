"""Time-series diagnostics: decomposition, stationarity, and autocorrelation."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf


def test_stationarity(series: pd.Series) -> Dict[str, Any]:
    """Run Augmented Dickey-Fuller test on a 1D time series."""
    clean = series.dropna().astype(float)
    if len(clean) < 12 or clean.std() == 0:
        return {"adf_statistic": 0.0, "p_value": 1.0, "is_stationary": False}
    stat, pval, used_lag, nobs, crit, _ = adfuller(clean, autolag="AIC")
    return {
        "adf_statistic": float(stat),
        "p_value": float(pval),
        "used_lag": int(used_lag),
        "n_obs": int(nobs),
        "critical_values": {k: float(v) for k, v in crit.items()},
        "is_stationary": bool(pval < 0.05),
    }


def decompose_series(series: pd.Series, period: int = 7) -> Dict[str, pd.Series]:
    """Decompose time series into trend, seasonal, and residual components."""
    clean = series.ffill().bfill().astype(float)
    if len(clean) < 2 * period:
        return {"observed": clean, "trend": clean, "seasonal": clean * 0.0, "resid": clean * 0.0}
    res = seasonal_decompose(clean, model="additive", period=period, extrapolate_trend="freq")
    return {
        "observed": res.observed,
        "trend": res.trend,
        "seasonal": res.seasonal,
        "resid": res.resid,
    }


def compute_acf_pacf(series: pd.Series, nlags: int = 21) -> Dict[str, np.ndarray]:
    """Compute ACF and PACF up to nlags."""
    clean = series.dropna().astype(float)
    max_lags = min(nlags, max(1, len(clean) // 2 - 1))
    return {
        "acf": acf(clean, nlags=max_lags, fft=True),
        "pacf": pacf(clean, nlags=max_lags),
    }
