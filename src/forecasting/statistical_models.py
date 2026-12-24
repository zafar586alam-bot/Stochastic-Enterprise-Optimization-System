"""Classical statistical forecasting baselines: Naive, Moving Average, Exponential Smoothing, ARIMA."""

from __future__ import annotations

import time
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.forecasting.base import ForecastResult


def _build_normal_quantiles(mean: np.ndarray, std: np.ndarray) -> dict[float, np.ndarray]:
    z_map = {0.05: -1.64485, 0.25: -0.67449, 0.50: 0.0, 0.75: 0.67449, 0.95: 1.64485}
    return {q: np.maximum(0.0, mean + z * std) for q, z in z_map.items()}


class SeasonalNaiveForecaster:
    """Weekly seasonal naive baseline (repeats last 7 days)."""

    def __init__(self, season_length: int = 7) -> None:
        self.season_length = season_length
        self.name = "SeasonalNaive"

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        vals = train_df.values.astype(float)
        n_products = vals.shape[1]
        preds = np.zeros((horizon, n_products), dtype=float)
        stds = np.zeros((horizon, n_products), dtype=float)
        for p in range(n_products):
            series = vals[:, p]
            tail = series[-self.season_length :] if len(series) >= self.season_length else series
            for h in range(horizon):
                preds[h, p] = tail[h % len(tail)]
            resid = np.diff(series[-min(len(series), 60) :])
            sigma = float(np.std(resid)) if len(resid) > 1 else float(np.std(series))
            stds[:, p] = sigma * np.sqrt(np.arange(1, horizon + 1) / 3.0)

        preds = np.maximum(0.0, preds)
        quants = _build_normal_quantiles(preds, stds)
        return ForecastResult(
            model_name=self.name,
            point_forecast=preds,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            aleatoric_std=stds,
            train_time_sec=time.perf_counter() - t0,
        )


class MovingAverageForecaster:
    """Rolling window moving average baseline."""

    def __init__(self, window: int = 14) -> None:
        self.window = window
        self.name = "MovingAverage"

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        vals = train_df.values.astype(float)
        n_products = vals.shape[1]
        preds = np.zeros((horizon, n_products), dtype=float)
        stds = np.zeros((horizon, n_products), dtype=float)
        for p in range(n_products):
            tail = vals[-self.window :, p]
            preds[:, p] = np.mean(tail)
            stds[:, p] = max(float(np.std(tail)), 1.0)

        preds = np.maximum(0.0, preds)
        quants = _build_normal_quantiles(preds, stds)
        return ForecastResult(
            model_name=self.name,
            point_forecast=preds,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            aleatoric_std=stds,
            train_time_sec=time.perf_counter() - t0,
        )


class ExponentialSmoothingForecaster:
    """Holt-Winters Exponential Smoothing with additive weekly seasonality."""

    def __init__(self, seasonal_periods: int = 7) -> None:
        self.seasonal_periods = seasonal_periods
        self.name = "ExponentialSmoothing"

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        vals = train_df.values.astype(float)
        n_products = vals.shape[1]
        preds = np.zeros((horizon, n_products), dtype=float)
        stds = np.zeros((horizon, n_products), dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p in range(n_products):
                y = vals[:, p]
                try:
                    seasonal = "add" if len(y) >= 2 * self.seasonal_periods else None
                    model = ExponentialSmoothing(
                        y,
                        trend="add",
                        seasonal=seasonal,
                        seasonal_periods=self.seasonal_periods if seasonal else None,
                    ).fit(optimized=True)
                    fc = np.asarray(model.forecast(horizon), dtype=float)
                    resid_std = float(np.std(model.resid))
                except Exception:
                    fc = np.full(horizon, float(np.mean(y[-14:])))
                    resid_std = float(np.std(y[-14:]))
                preds[:, p] = np.maximum(0.0, fc)
                stds[:, p] = max(resid_std, 1.0) * np.sqrt(1.0 + 0.05 * np.arange(horizon))

        quants = _build_normal_quantiles(preds, stds)
        return ForecastResult(
            model_name=self.name,
            point_forecast=preds,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            aleatoric_std=stds,
            train_time_sec=time.perf_counter() - t0,
        )


class ARIMAForecaster:
    """ARIMA(p, d, q) forecaster per product with automatic fallback."""

    def __init__(self, order: Tuple[int, int, int] = (2, 1, 2)) -> None:
        self.order = order
        self.name = "ARIMA"

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        vals = train_df.values.astype(float)
        n_products = vals.shape[1]
        preds = np.zeros((horizon, n_products), dtype=float)
        stds = np.zeros((horizon, n_products), dtype=float)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for p in range(n_products):
                y = vals[:, p]
                try:
                    fit = ARIMA(y, order=self.order).fit()
                    fc_res = fit.get_forecast(steps=horizon)
                    fc = np.asarray(fc_res.predicted_mean, dtype=float)
                    ci = np.asarray(fc_res.conf_int(alpha=0.10), dtype=float)
                    sigma = np.maximum((ci[:, 1] - ci[:, 0]) / (2.0 * 1.64485), 1.0)
                except Exception:
                    fc = np.full(horizon, float(np.mean(y[-14:])))
                    sigma = np.full(horizon, max(float(np.std(y[-14:])), 1.0))
                preds[:, p] = np.maximum(0.0, fc)
                stds[:, p] = sigma

        quants = _build_normal_quantiles(preds, stds)
        return ForecastResult(
            model_name=self.name,
            point_forecast=preds,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            aleatoric_std=stds,
            train_time_sec=time.perf_counter() - t0,
        )
