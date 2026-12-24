"""Two-stage expected-value stochastic programming (Sample Average Approximation)."""

from __future__ import annotations

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.optimization.solver_core import solve_two_stage_milp
from src.scenarios.base import ScenarioSet


def solve_stochastic_ev(
    prob: OptimizationProblemData,
    scenarios: ScenarioSet,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Minimize expected total operating cost across all scenarios."""
    return solve_two_stage_milp(
        prob=prob,
        scenarios=scenarios,
        mode="Stochastic_EV",
        cvar_lambda=0.0,
        chance_epsilon=None,
        time_limit=time_limit,
    )
