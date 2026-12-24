"""Risk-aware Conditional Value at Risk (CVaR) two-stage stochastic optimization."""

from __future__ import annotations

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.optimization.solver_core import solve_two_stage_milp
from src.scenarios.base import ScenarioSet


def solve_cvar_stochastic(
    prob: OptimizationProblemData,
    scenarios: ScenarioSet,
    alpha: float = 0.95,
    risk_weight: float = 0.50,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Minimize (1 - lambda) * E[L] + lambda * CVaR_alpha(L) via Rockafellar-Uryasev linearization."""
    return solve_two_stage_milp(
        prob=prob,
        scenarios=scenarios,
        mode=f"CVaR(alpha={alpha:.2f},lambda={risk_weight:.2f})",
        cvar_alpha=alpha,
        cvar_lambda=risk_weight,
        chance_epsilon=None,
        time_limit=time_limit,
    )
