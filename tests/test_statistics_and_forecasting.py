"""Tests for statistical fitting, diagnostics, and forecasting models."""

import numpy as np
import pandas as pd

from src.forecasting.dl_models import GRUForecaster, LSTMForecaster, TransformerForecaster
from src.forecasting.evaluation import compute_forecast_metrics
from src.forecasting.ml_models import RandomForestForecaster, XGBoostForecaster
from src.forecasting.probabilistic_models import DeepEnsembleForecaster, QuantileGRUForecaster
from src.forecasting.statistical_models import (
    ARIMAForecaster,
    ExponentialSmoothingForecaster,
    SeasonalNaiveForecaster,
)
from src.statistics.distributions import (
    bayesian_normal_update,
    bootstrap_mean_ci,
    fit_distributions,
)


def _make_sample_df(n_days: int = 80, n_products: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)
    data = {}
    for p in range(n_products):
        data[f"P{p+1}"] = 40.0 + 8.0 * np.sin(2 * np.pi * t / 7.0 + p) + rng.normal(0.0, 3.0, size=n_days)
    return pd.DataFrame(data, index=dates).clip(lower=1.0)


def test_distribution_fitting_and_bayesian_update() -> None:
    rng = np.random.default_rng(10)
    sample = rng.lognormal(mean=3.5, sigma=0.3, size=200)
    fits = fit_distributions(sample)
    assert len(fits) == 4
    assert all(np.isfinite(f.aic) for f in fits)

    post = bayesian_normal_update(prior_mean=40.0, prior_std=10.0, observations=np.array([50.0, 52.0, 48.0]), obs_std=5.0)
    assert 40.0 < post["posterior_mean"] < 52.0
    assert post["posterior_std"] < 10.0

    mean, lo, hi = bootstrap_mean_ci(sample, n_bootstrap=200, seed=42)
    assert lo < mean < hi


def test_forecasting_models_shapes_and_metrics() -> None:
    df = _make_sample_df(n_days=80, n_products=3)
    train_df = df.iloc[:70]
    test_vals = df.iloc[70:77].values
    horizon = 7

    models = [
        SeasonalNaiveForecaster(),
        ExponentialSmoothingForecaster(),
        ARIMAForecaster(),
        RandomForestForecaster(n_estimators=20, seed=42),
        XGBoostForecaster(n_estimators=20, seed=42),
        LSTMForecaster(context_length=14, hidden_size=16, epochs=4, seed=42),
        GRUForecaster(context_length=14, hidden_size=16, epochs=4, seed=42),
        TransformerForecaster(context_length=14, hidden_size=16, epochs=4, seed=42),
        QuantileGRUForecaster(context_length=14, hidden_size=16, epochs=4, seed=42),
        DeepEnsembleForecaster(n_members=2, context_length=14, hidden_size=16, epochs=4, seed=42),
    ]

    for m in models:
        res = m.fit_predict(train_df, horizon=horizon)
        assert res.point_forecast.shape == (horizon, 3)
        assert np.all(res.point_forecast >= 0.0)
        assert np.all(res.lower_bound <= res.upper_bound + 1e-6)
        metrics = compute_forecast_metrics(test_vals, res)
        assert metrics["rmse"] >= 0.0
        assert 0.0 <= metrics["pi_90_coverage_pct"] <= 100.0
