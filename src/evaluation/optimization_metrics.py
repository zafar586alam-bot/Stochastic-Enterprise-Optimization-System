"""Optimization and decision quality evaluation metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict

from src.optimization.problem_data import OptimizationSolution

if TYPE_CHECKING:
    from src.simulation.enterprise_simulator import OutOfSampleEvaluation


def summarize_optimization_comparison(
    in_sample: OptimizationSolution,
    out_of_sample: OutOfSampleEvaluation,
) -> Dict[str, float | str | bool]:
    """Combine in-sample solver metrics and out-of-sample simulation metrics."""
    return {
        "policy": in_sample.mode,
        "status": in_sample.status,
        "is_feasible": in_sample.is_feasible,
        "in_sample_expected_cost": round(in_sample.expected_cost, 2),
        "oos_expected_cost": round(out_of_sample.expected_cost, 2),
        "oos_std_cost": round(out_of_sample.std_cost, 2),
        "oos_var_95": round(out_of_sample.var_95, 2),
        "oos_cvar_95": round(out_of_sample.cvar_95, 2),
        "oos_worst_case_cost": round(out_of_sample.worst_case_cost, 2),
        "oos_fill_rate_pct": round(out_of_sample.mean_fill_rate * 100.0, 2),
        "oos_stockout_rate_pct": round(out_of_sample.stockout_rate * 100.0, 2),
        "oos_unmet_demand": round(out_of_sample.mean_unmet_demand, 2),
        "budget_utilization_pct": round(in_sample.budget_utilization * 100.0, 2),
        "solve_time_sec": round(in_sample.solve_time_sec, 4),
    }
