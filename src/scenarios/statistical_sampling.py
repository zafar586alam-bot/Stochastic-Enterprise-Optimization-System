"""Statistical Monte Carlo demand scenario generators: independent, correlated, and copula-based."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def generate_independent_demand_scenarios(
    point_forecast: np.ndarray,
    forecast_std: np.ndarray,
    n_scenarios: int,
    seed: int = 42,
) -> np.ndarray:
    """Independent normal/clipped sampling per product and horizon step (baseline)."""
    rng = np.random.default_rng(seed)
    H, P = point_forecast.shape
    noise = rng.normal(0.0, 1.0, size=(n_scenarios, H, P))
    scenarios = point_forecast[None, :, :] + noise * forecast_std[None, :, :]
    return np.maximum(0.0, scenarios)


def generate_correlated_demand_scenarios(
    point_forecast: np.ndarray,
    forecast_std: np.ndarray,
    history_df: pd.DataFrame,
    n_scenarios: int,
    spike_prob: float = 0.08,
    spike_multiplier: float = 1.55,
    seed: int = 42,
) -> np.ndarray:
    """Correlated multivariate sampling preserving cross-product covariance and demand spikes."""
    rng = np.random.default_rng(seed)
    H, P = point_forecast.shape

    # Estimate cross-product correlation from historical first-differences
    diffs = history_df.diff().dropna().values
    if len(diffs) >= 5 and diffs.shape[1] == P:
        corr = np.corrcoef(diffs, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0)
        np.fill_diagonal(corr, 1.0)
        eigvals, eigvecs = np.linalg.eigh(corr)
        eigvals = np.maximum(eigvals, 1e-3)
        corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
        d_inv = np.diag(1.0 / np.sqrt(np.diag(corr)))
        corr = d_inv @ corr @ d_inv
    else:
        corr = np.eye(P)

    z = rng.multivariate_normal(mean=np.zeros(P), cov=corr, size=(n_scenarios, H))
    scenarios = point_forecast[None, :, :] + z * forecast_std[None, :, :]

    # Inject occasional demand spikes
    spike_mask = rng.random(size=(n_scenarios, 1, 1)) < spike_prob
    spike_factors = np.where(spike_mask, rng.uniform(1.25, spike_multiplier, size=(n_scenarios, 1, 1)), 1.0)
    scenarios = scenarios * spike_factors
    return np.maximum(0.0, scenarios)


def generate_distribution_copula_scenarios(
    point_forecast: np.ndarray,
    history_df: pd.DataFrame,
    n_scenarios: int,
    seed: int = 42,
) -> np.ndarray:
    """Gaussian copula with fitted Lognormal marginal distributions scaled to the forecast."""
    rng = np.random.default_rng(seed)
    H, P = point_forecast.shape
    vals = np.maximum(history_df.values.astype(float), 1e-3)
    corr = np.corrcoef(vals, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-3)
    corr = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d_inv = np.diag(1.0 / np.sqrt(np.diag(corr)))
    corr = d_inv @ corr @ d_inv

    z = rng.multivariate_normal(mean=np.zeros(P), cov=corr, size=(n_scenarios, H))
    u = stats.norm.cdf(z)
    u = np.clip(u, 1e-4, 1.0 - 1e-4)

    scenarios = np.zeros((n_scenarios, H, P), dtype=float)
    for p in range(P):
        col = vals[:, p]
        cv = float(np.std(col) / max(np.mean(col), 1e-3))
        sigma_ln = np.sqrt(np.log(1.0 + cv ** 2))
        mult = np.exp(stats.norm.ppf(u[:, :, p]) * sigma_ln - 0.5 * sigma_ln ** 2)
        scenarios[:, :, p] = point_forecast[None, :, p] * mult
    return np.maximum(0.0, scenarios)
