"""Base types and interfaces for forecasting models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


@dataclass
class ForecastResult:
    """Standardized output for all statistical, ML, DL, and probabilistic forecasters."""

    model_name: str
    point_forecast: np.ndarray  # shape: (horizon, n_products)
    lower_bound: np.ndarray     # shape: (horizon, n_products), e.g. 5th percentile
    upper_bound: np.ndarray     # shape: (horizon, n_products), e.g. 95th percentile
    quantile_forecasts: Dict[float, np.ndarray] = field(default_factory=dict)
    epistemic_std: Optional[np.ndarray] = None
    aleatoric_std: Optional[np.ndarray] = None
    train_time_sec: float = 0.0
