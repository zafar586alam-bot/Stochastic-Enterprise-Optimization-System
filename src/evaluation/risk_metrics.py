"""Financial and operational risk metrics: VaR, CVaR, downside deviation, tail ratio."""

from __future__ import annotations

import numpy as np


def compute_var(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Compute Value at Risk at confidence level alpha (upper tail of cost/loss)."""
    arr = np.asarray(losses, dtype=float)
    return float(np.quantile(arr, alpha))


def compute_cvar(losses: np.ndarray, alpha: float = 0.95) -> float:
    """Compute Conditional Value at Risk (Expected Shortfall) at confidence level alpha."""
    arr = np.asarray(losses, dtype=float)
    var = compute_var(arr, alpha=alpha)
    tail = arr[arr >= var - 1e-12]
    return float(np.mean(tail)) if len(tail) > 0 else var


def compute_downside_deviation(losses: np.ndarray, target: float | None = None) -> float:
    """Compute semi-deviation above target (default: mean loss)."""
    arr = np.asarray(losses, dtype=float)
    ref = float(np.mean(arr)) if target is None else float(target)
    excess = np.maximum(0.0, arr - ref)
    return float(np.sqrt(np.mean(excess ** 2)))
