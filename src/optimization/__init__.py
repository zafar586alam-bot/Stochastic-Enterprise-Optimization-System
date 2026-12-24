"""Mathematical optimization engine: deterministic, stochastic, CVaR, chance-constrained, robust, DRO."""

from src.optimization.chance_constraints import solve_chance_constrained
from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.deterministic import solve_deterministic
from src.optimization.distributionally_robust import solve_distributionally_robust
from src.optimization.multistage import solve_multistage_approximation
from src.optimization.problem_data import (
    OptimizationProblemData,
    OptimizationSolution,
    extract_problem_data,
    point_forecast_to_market_demand,
    verify_first_stage_feasibility,
)
from src.optimization.robust import solve_robust
from src.optimization.stochastic import solve_stochastic_ev

__all__ = [
    "OptimizationProblemData",
    "OptimizationSolution",
    "extract_problem_data",
    "point_forecast_to_market_demand",
    "verify_first_stage_feasibility",
    "solve_deterministic",
    "solve_stochastic_ev",
    "solve_cvar_stochastic",
    "solve_chance_constrained",
    "solve_robust",
    "solve_distributionally_robust",
    "solve_multistage_approximation",
]
