"""Unified Monte Carlo Scenario Engine combining demand, supply, and cost uncertainty."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
import pandas as pd

from src.data.load_data import EnterpriseDataset
from src.data.preprocess import prepare_market_shares
from src.forecasting.base import ForecastResult
from src.scenarios.base import ScenarioSet
from src.scenarios.bootstrap import generate_bootstrap_scenarios
from src.scenarios.cvae import CVAEScenarioGenerator
from src.scenarios.statistical_sampling import (
    generate_correlated_demand_scenarios,
    generate_distribution_copula_scenarios,
    generate_independent_demand_scenarios,
)

ScenarioMethod = Literal["independent", "correlated", "copula", "bootstrap", "cvae"]


class MonteCarloEngine:
    """Generates joint enterprise scenarios for demand, supplier disruptions, and cost shocks."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def generate(
        self,
        dataset: EnterpriseDataset,
        history_wide: pd.DataFrame,
        forecast: ForecastResult,
        method: ScenarioMethod = "correlated",
        n_scenarios: int = 200,
        disruption_prob_override: float | None = None,
        volatility_scale: float = 1.0,
        transport_shock_prob: float = 0.12,
        price_volatility: float = 0.06,
    ) -> ScenarioSet:
        """Generate joint enterprise scenarios for the optimization horizon."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        point = forecast.point_forecast
        if forecast.aleatoric_std is not None:
            std = forecast.aleatoric_std * volatility_scale
        else:
            std = np.maximum((forecast.upper_bound - forecast.lower_bound) / (2.0 * 1.64485), 1.0) * volatility_scale

        horizon = point.shape[0]
        if method == "independent":
            daily = generate_independent_demand_scenarios(point, std, n_scenarios, seed=self.seed)
        elif method == "correlated":
            daily = generate_correlated_demand_scenarios(point, std, history_wide, n_scenarios, seed=self.seed)
        elif method == "copula":
            daily = generate_distribution_copula_scenarios(point, history_wide, n_scenarios, seed=self.seed)
        elif method == "bootstrap":
            daily = generate_bootstrap_scenarios(point, history_wide, n_scenarios, seed=self.seed)
        elif method == "cvae":
            cvae = CVAEScenarioGenerator(seed=self.seed)
            daily = cvae.fit_generate(history_wide, horizon=horizon, n_scenarios=n_scenarios, point_forecast=point)
        else:
            raise ValueError(f"Unknown scenario generation method: {method}")

        # Aggregate daily demand across the planning horizon -> (S, P)
        total_prod_demand = np.sum(daily, axis=1)

        # Allocate across markets using empirical market shares + small market noise
        shares_df = prepare_market_shares(dataset.demand_history)
        prod_ids = list(history_wide.columns)
        market_ids = sorted(dataset.demand_history["market_id"].unique().tolist())
        shares_mat = shares_df.reindex(index=prod_ids, columns=market_ids).fillna(1.0 / len(market_ids)).values

        market_noise = rng.normal(1.0, 0.04, size=(n_scenarios, len(prod_ids), len(market_ids)))
        demand_spm = np.maximum(0.0, total_prod_demand[:, :, None] * shares_mat[None, :, :] * market_noise)

        # Supplier availability scenarios (Bernoulli outage / partial disruption)
        rel = dataset.suppliers["reliability_prob"].values.astype(float)
        if disruption_prob_override is not None:
            rel = np.clip(1.0 - disruption_prob_override, 0.05, 0.995) * np.ones_like(rel)
        u_sup = rng.random(size=(n_scenarios, len(dataset.suppliers)))
        # When disrupted, capacity drops to [0.25, 0.65] of nominal
        disrupted_cap = rng.uniform(0.25, 0.65, size=(n_scenarios, len(dataset.suppliers)))
        supplier_avail = np.where(u_sup <= rel[None, :], 1.0, disrupted_cap)

        # Transportation cost shock multiplier
        t_shock_mask = rng.random(size=n_scenarios) < transport_shock_prob
        transport_mult = np.where(t_shock_mask, rng.uniform(1.18, 1.48, size=n_scenarios), 1.0)

        # Purchasing price fluctuation multiplier
        price_mult = np.clip(
            rng.normal(1.0, price_volatility, size=(n_scenarios, len(prod_ids))),
            0.80,
            1.35,
        )

        probs = np.full(n_scenarios, 1.0 / n_scenarios, dtype=float)

        return ScenarioSet(
            method_name=method,
            demand_scenarios=demand_spm,
            supplier_availability=supplier_avail,
            transport_cost_multipliers=transport_mult,
            purchase_price_multipliers=price_mult,
            probabilities=probs,
            daily_demand_scenarios=daily,
            generation_time_sec=time.perf_counter() - t0,
        )
