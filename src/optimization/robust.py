"""Robust optimization against budgeted box uncertainty sets."""

from __future__ import annotations

import numpy as np

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.optimization.solver_core import solve_two_stage_milp
from src.scenarios.base import ScenarioSet


def solve_robust(
    prob: OptimizationProblemData,
    scenarios: ScenarioSet,
    gamma: float = 1.5,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Optimize against worst-case budgeted uncertainty set derived from scenario statistics.

    Constructs a single worst-case robust scenario:
      D_robust = mean(D) + gamma * std(D)
      avail_robust = quantile(avail, 0.10)
      transport_mult = quantile(transport_mult, 0.90)
      price_mult = mean(price_mult) + 0.5 * gamma * std(price_mult)
    """
    dem_mean = np.mean(scenarios.demand_scenarios, axis=0)
    dem_std = np.std(scenarios.demand_scenarios, axis=0)
    dem_robust = np.maximum(0.0, dem_mean + gamma * dem_std)

    avail_robust = np.quantile(scenarios.supplier_availability, 0.10, axis=0)
    trans_robust = float(np.quantile(scenarios.transport_cost_multipliers, 0.90))
    price_mean = np.mean(scenarios.purchase_price_multipliers, axis=0)
    price_std = np.std(scenarios.purchase_price_multipliers, axis=0)
    price_robust = np.clip(price_mean + 0.5 * gamma * price_std, 0.8, 1.5)

    robust_set = ScenarioSet(
        method_name="robust",
        demand_scenarios=dem_robust[None, :, :],
        supplier_availability=avail_robust[None, :],
        transport_cost_multipliers=np.array([trans_robust], dtype=float),
        purchase_price_multipliers=price_robust[None, :],
        probabilities=np.ones(1, dtype=float),
    )
    return solve_two_stage_milp(
        prob=prob,
        scenarios=robust_set,
        mode=f"Robust(Gamma={gamma:.2f})",
        cvar_lambda=0.0,
        chance_epsilon=None,
        time_limit=time_limit,
    )
