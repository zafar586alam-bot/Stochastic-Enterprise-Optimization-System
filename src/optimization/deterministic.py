"""Deterministic optimization baseline using point forecasts and nominal supplier capacities."""

from __future__ import annotations

import numpy as np

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.optimization.solver_core import solve_two_stage_milp
from src.scenarios.base import ScenarioSet


def solve_deterministic(
    prob: OptimizationProblemData,
    expected_demand: np.ndarray,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Solve deterministic MILP assuming demand = expected_demand and 100% supplier availability.

    Args:
        prob: Enterprise problem data.
        expected_demand: Point forecast demand matrix of shape (P, M).
        time_limit: Solver time limit in seconds.
    """
    P, M = expected_demand.shape
    K = len(prob.supplier_ids)
    det_scenarios = ScenarioSet(
        method_name="deterministic",
        demand_scenarios=expected_demand[None, :, :],
        supplier_availability=np.ones((1, K), dtype=float),
        transport_cost_multipliers=np.ones(1, dtype=float),
        purchase_price_multipliers=np.ones((1, P), dtype=float),
        probabilities=np.ones(1, dtype=float),
    )
    return solve_two_stage_milp(
        prob=prob,
        scenarios=det_scenarios,
        mode="Deterministic",
        cvar_lambda=0.0,
        chance_epsilon=None,
        time_limit=time_limit,
    )
