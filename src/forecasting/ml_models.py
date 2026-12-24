"""Machine learning forecasting models: Random Forest, Gradient Boosting, XGBoost."""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor

from src.features.build_features import build_tabular_features
from src.forecasting.base import ForecastResult


def _recursive_step_features(
    history_values: list[float],
    next_date: pd.Timestamp,
    feature_cols: list[str],
    lags: tuple[int, ...] = (1, 2, 3, 7, 14, 21, 28),
    windows: tuple[int, ...] = (7, 14, 28),
) -> pd.DataFrame:
    row: Dict[str, float] = {
        "day_of_week": float(next_date.dayofweek),
        "is_weekend": float(int(next_date.dayofweek >= 5)),
        "sin_annual": float(np.sin(2.0 * np.pi * next_date.dayofyear / 365.25)),
        "cos_annual": float(np.cos(2.0 * np.pi * next_date.dayofyear / 365.25)),
        "sin_weekly": float(np.sin(2.0 * np.pi * next_date.dayofweek / 7.0)),
        "cos_weekly": float(np.cos(2.0 * np.pi * next_date.dayofweek / 7.0)),
    }
    n = len(history_values)
    for lag in lags:
        row[f"lag_{lag}"] = float(history_values[-lag]) if n >= lag else float(history_values[0])
    for w in windows:
        tail = history_values[-min(n, w) :]
        row[f"roll_mean_{w}"] = float(np.mean(tail))
        row[f"roll_std_{w}"] = float(np.std(tail)) if len(tail) > 1 else 0.0
    return pd.DataFrame([[row[c] for c in feature_cols]], columns=feature_cols)


class _BaseMLForecaster:
    """Shared recursive multi-step ML forecaster with empirical residual intervals."""

    def __init__(self, model_name: str, seed: int = 42) -> None:
        self.name = model_name
        self.seed = seed

    def _make_estimator(self):
        raise NotImplementedError

    def fit_predict(self, train_df: pd.DataFrame, horizon: int) -> ForecastResult:
        t0 = time.perf_counter()
        n_products = train_df.shape[1]
        preds = np.zeros((horizon, n_products), dtype=float)
        stds = np.zeros((horizon, n_products), dtype=float)
        last_date = pd.to_datetime(train_df.index[-1])

        for p_idx, col in enumerate(train_df.columns):
            series = train_df[col]
            X, y = build_tabular_features(series)
            est = self._make_estimator()
            est.fit(X, y)
            in_sample_pred = est.predict(X)
            resid_std = max(float(np.std(y.values - in_sample_pred)), 1.0)

            history = list(series.values.astype(float))
            feat_cols = list(X.columns)
            for h in range(horizon):
                next_dt = last_date + pd.Timedelta(days=h + 1)
                x_next = _recursive_step_features(history, next_dt, feat_cols)
                y_hat = max(0.0, float(est.predict(x_next)[0]))
                preds[h, p_idx] = y_hat
                stds[h, p_idx] = resid_std * np.sqrt(1.0 + 0.04 * h)
                history.append(y_hat)

        z_map = {0.05: -1.64485, 0.25: -0.67449, 0.50: 0.0, 0.75: 0.67449, 0.95: 1.64485}
        quants = {q: np.maximum(0.0, preds + z * stds) for q, z in z_map.items()}
        return ForecastResult(
            model_name=self.name,
            point_forecast=preds,
            lower_bound=quants[0.05],
            upper_bound=quants[0.95],
            quantile_forecasts=quants,
            aleatoric_std=stds,
            train_time_sec=time.perf_counter() - t0,
        )


class RandomForestForecaster(_BaseMLForecaster):
    def __init__(self, n_estimators: int = 100, seed: int = 42) -> None:
        super().__init__("RandomForest", seed=seed)
        self.n_estimators = n_estimators

    def _make_estimator(self):
        return RandomForestRegressor(n_estimators=self.n_estimators, max_depth=8, random_state=self.seed, n_jobs=-1)


class GradientBoostingForecaster(_BaseMLForecaster):
    def __init__(self, n_estimators: int = 100, seed: int = 42) -> None:
        super().__init__("GradientBoosting", seed=seed)
        self.n_estimators = n_estimators

    def _make_estimator(self):
        return GradientBoostingRegressor(n_estimators=self.n_estimators, max_depth=4, learning_rate=0.06, random_state=self.seed)


class XGBoostForecaster(_BaseMLForecaster):
    def __init__(self, n_estimators: int = 120, seed: int = 42) -> None:
        super().__init__("XGBoost", seed=seed)
        self.n_estimators = n_estimators

    def _make_estimator(self):
        return XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.seed,
            n_jobs=1,
            verbosity=0,
        )
