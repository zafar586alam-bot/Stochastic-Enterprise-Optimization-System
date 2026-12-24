"""Sensitivity analysis across enterprise budget, service level, and uncertainty parameters."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.problem_data import OptimizationProblemData
from src.scenarios.base import ScenarioSet
from src.simulation.enterprise_simulator import evaluate_policy_out_of_sample


def run_risk_aversion_sweep(
    prob: OptimizationProblemData,
    train_scenarios: ScenarioSet,
    test_scenarios: ScenarioSet,
    lambdas: List[float] | None = None,
    alpha: float = 0.95,
) -> pd.DataFrame:
    """Sweep CVaR risk-aversion weight lambda in [0, 1] to trace the cost-risk Pareto frontier."""
    lambdas = lambdas or [0.0, 0.25, 0.50, 0.75, 1.0]
    rows = []
    for lam in lambdas:
        sol = solve_cvar_stochastic(prob, train_scenarios, alpha=alpha, risk_weight=lam)
        oos = evaluate_policy_out_of_sample(prob, sol, test_scenarios)
        rows.append(
            {
                "cvar_lambda": lam,
                "alpha": alpha,
                "is_feasible": sol.is_feasible,
                "oos_expected_cost": round(oos.expected_cost, 2),
                "oos_cvar_95": round(oos.cvar_95, 2),
                "oos_worst_case": round(oos.worst_case_cost, 2),
                "oos_fill_rate_pct": round(oos.mean_fill_rate * 100.0, 2),
                "total_safety_stock": round(float(np.sum(sol.safety_stock)), 2),
                "solve_time_sec": round(sol.solve_time_sec, 4),
            }
        )
    return pd.DataFrame(rows)


def run_budget_sensitivity(
    prob: OptimizationProblemData,
    train_scenarios: ScenarioSet,
    test_scenarios: ScenarioSet,
    multipliers: List[float] | None = None,
) -> pd.DataFrame:
    """Analyze how decisions and service levels change with available budget."""
    multipliers = multipliers or [0.75, 0.90, 1.0, 1.15, 1.30]
    orig_budget = prob.total_budget
    rows = []
    try:
        for mult in multipliers:
            prob.total_budget = orig_budget * mult
            sol = solve_cvar_stochastic(prob, train_scenarios, alpha=0.95, risk_weight=0.50)
            oos = evaluate_policy_out_of_sample(prob, sol, test_scenarios)
            rows.append(
                {
                    "budget_multiplier": mult,
                    "budget": round(prob.total_budget, 2),
                    "is_feasible": sol.is_feasible,
                    "oos_expected_cost": round(oos.expected_cost, 2),
                    "oos_cvar_95": round(oos.cvar_95, 2),
                    "oos_fill_rate_pct": round(oos.mean_fill_rate * 100.0, 2),
                    "budget_utilization_pct": round(sol.budget_utilization * 100.0, 2),
                }
            )
    finally:
        prob.total_budget = orig_budget
    return pd.DataFrame(rows)
