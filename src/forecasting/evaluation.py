"""Forecasting evaluation metrics including point accuracy, pinball loss, coverage, and calibration."""

from __future__ import annotations

from typing import Dict

import numpy as np

from src.forecasting.base import ForecastResult


def compute_forecast_metrics(y_true: np.ndarray, result: ForecastResult) -> Dict[str, float]:
    """Evaluate point and probabilistic forecast accuracy against ground truth (horizon, n_products)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(result.point_forecast, dtype=float)

    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    # Safe MAPE (skip zeros)
    nonzero = np.abs(yt) > 1e-6
    mape = float(np.mean(np.abs(err[nonzero] / yt[nonzero])) * 100.0) if np.any(nonzero) else 0.0

    denom = np.abs(yt) + np.abs(yp)
    valid = denom > 1e-6
    smape = float(np.mean(2.0 * np.abs(err[valid]) / denom[valid]) * 100.0) if np.any(valid) else 0.0

    # Prediction interval coverage and width (nominal 90% interval: 5% to 95%)
    lb = np.asarray(result.lower_bound, dtype=float)
    ub = np.asarray(result.upper_bound, dtype=float)
    covered = (yt >= lb) & (yt <= ub)
    pi_coverage = float(np.mean(covered) * 100.0)
    pi_width = float(np.mean(ub - lb))
    calibration_error = float(abs(pi_coverage - 90.0))

    # Pinball loss averaged over available quantiles
    pinball_losses = []
    for q, q_pred in result.quantile_forecasts.items():
        q_err = yt - np.asarray(q_pred, dtype=float)
        pinball_losses.append(float(np.mean(np.maximum(q * q_err, (q - 1.0) * q_err))))
    mean_pinball = float(np.mean(pinball_losses)) if pinball_losses else mae * 0.5

    return {
        "model": result.model_name,
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape_pct": round(mape, 2),
        "smape_pct": round(smape, 2),
        "pinball_loss": round(mean_pinball, 3),
        "pi_90_coverage_pct": round(pi_coverage, 2),
        "pi_90_width": round(pi_width, 3),
        "calibration_error_pct": round(calibration_error, 2),
        "train_time_sec": round(result.train_time_sec, 3),
    }
