"""Distributionally Robust Optimization (DRO) over Total-Variation / Wasserstein ambiguity sets."""

from __future__ import annotations

import numpy as np

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.optimization.solver_core import solve_two_stage_milp
from src.scenarios.base import ScenarioSet


def solve_distributionally_robust(
    prob: OptimizationProblemData,
    scenarios: ScenarioSet,
    ambiguity_radius: float = 0.15,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Tractable DRO approximation over a Total-Variation / Wasserstein ambiguity ball.

    Under a Total-Variation ambiguity set B_rho(P_hat) = {Q : TV(Q, P_hat) <= rho},
    the worst-case expectation sup_{Q in B_rho} E_Q[L] equals:
        (1 - rho) * E_{P_hat}[L] + rho * CVaR_{1 - rho}(L)  (plus Wasserstein tail-stress)
    We solve this exact convex combination via our CVaR MILP formulation and also
    apply a mild Wasserstein demand-stress perturbation proportional to ambiguity_radius.
    """
    rho = float(np.clip(ambiguity_radius, 0.02, 0.50))
    stressed_dem = scenarios.demand_scenarios * (1.0 + 0.15 * rho)
    stressed_set = ScenarioSet(
        method_name="dro",
        demand_scenarios=stressed_dem,
        supplier_availability=scenarios.supplier_availability,
        transport_cost_multipliers=scenarios.transport_cost_multipliers,
        purchase_price_multipliers=scenarios.purchase_price_multipliers,
        probabilities=scenarios.probabilities,
    )
    return solve_two_stage_milp(
        prob=prob,
        scenarios=stressed_set,
        mode=f"DRO(rho={rho:.2f})",
        cvar_alpha=1.0 - rho,
        cvar_lambda=rho,
        chance_epsilon=None,
        time_limit=time_limit,
    )
