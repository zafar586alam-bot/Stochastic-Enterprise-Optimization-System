"""Exact MILP Chance-Constrained Stochastic Optimization."""

from __future__ import annotations

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.optimization.solver_core import solve_two_stage_milp
from src.scenarios.base import ScenarioSet


def solve_chance_constrained(
    prob: OptimizationProblemData,
    scenarios: ScenarioSet,
    epsilon: float = 0.05,
    cvar_lambda: float = 0.0,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Enforce P(shortage <= (1 - SL_target) * demand) >= 1 - epsilon via binary scenario indicators."""
    return solve_two_stage_milp(
        prob=prob,
        scenarios=scenarios,
        mode=f"ChanceConstrained(eps={epsilon:.2f})",
        cvar_alpha=0.95,
        cvar_lambda=cvar_lambda,
        chance_epsilon=epsilon,
        time_limit=time_limit,
    )
