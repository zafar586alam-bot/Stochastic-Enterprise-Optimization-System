"""Standardized ScenarioSet container for stochastic optimization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ScenarioSet:
    """Collection of joint enterprise uncertainty scenarios."""

    method_name: str
    demand_scenarios: np.ndarray          # (S, P, M) total horizon demand per product & market
    supplier_availability: np.ndarray     # (S, K) capacity availability multiplier in [0, 1]
    transport_cost_multipliers: np.ndarray  # (S,) transport cost shock multiplier
    purchase_price_multipliers: np.ndarray  # (S, P) purchasing price multiplier
    probabilities: np.ndarray             # (S,) scenario probabilities summing to 1.0
    daily_demand_scenarios: Optional[np.ndarray] = None  # (S, H, P)
    generation_time_sec: float = 0.0

    @property
    def n_scenarios(self) -> int:
        return int(self.demand_scenarios.shape[0])
