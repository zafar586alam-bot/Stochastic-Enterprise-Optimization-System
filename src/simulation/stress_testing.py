"""Stress testing under demand shocks, supplier disruptions, and distribution shifts."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.scenarios.base import ScenarioSet
from src.simulation.enterprise_simulator import evaluate_policy_out_of_sample


def run_stress_tests(
    prob: OptimizationProblemData,
    solutions: Dict[str, OptimizationSolution],
    base_test_scenarios: ScenarioSet,
    seed: int = 123,
) -> pd.DataFrame:
    """Evaluate policies across adverse stress regimes (demand shock, supply disruption, cost surge, regime shift)."""
    rng = np.random.default_rng(seed)
    S = base_test_scenarios.n_scenarios
    K = len(prob.supplier_ids)

    stress_regimes = {
        "Baseline_Test": base_test_scenarios,
        "Demand_Shock_+30%": ScenarioSet(
            method_name="stress_demand_30",
            demand_scenarios=base_test_scenarios.demand_scenarios * 1.30,
            supplier_availability=base_test_scenarios.supplier_availability,
            transport_cost_multipliers=base_test_scenarios.transport_cost_multipliers,
            purchase_price_multipliers=base_test_scenarios.purchase_price_multipliers,
            probabilities=base_test_scenarios.probabilities,
        ),
        "Supplier_Disruption_35%": ScenarioSet(
            method_name="stress_supply_35",
            demand_scenarios=base_test_scenarios.demand_scenarios,
            supplier_availability=np.where(rng.random((S, K)) < 0.35, rng.uniform(0.15, 0.55, (S, K)), 1.0),
            transport_cost_multipliers=base_test_scenarios.transport_cost_multipliers,
            purchase_price_multipliers=base_test_scenarios.purchase_price_multipliers,
            probabilities=base_test_scenarios.probabilities,
        ),
        "Transport_&_Price_Surge": ScenarioSet(
            method_name="stress_cost_surge",
            demand_scenarios=base_test_scenarios.demand_scenarios,
            supplier_availability=base_test_scenarios.supplier_availability,
            transport_cost_multipliers=base_test_scenarios.transport_cost_multipliers * 1.45,
            purchase_price_multipliers=base_test_scenarios.purchase_price_multipliers * 1.18,
            probabilities=base_test_scenarios.probabilities,
        ),
        "Combined_Distribution_Shift": ScenarioSet(
            method_name="stress_combined",
            demand_scenarios=base_test_scenarios.demand_scenarios * 1.22,
            supplier_availability=np.where(rng.random((S, K)) < 0.25, rng.uniform(0.20, 0.60, (S, K)), 1.0),
            transport_cost_multipliers=base_test_scenarios.transport_cost_multipliers * 1.25,
            purchase_price_multipliers=base_test_scenarios.purchase_price_multipliers * 1.10,
            probabilities=base_test_scenarios.probabilities,
        ),
    }

    rows: List[dict] = []
    for regime_name, scens in stress_regimes.items():
        for name, sol in solutions.items():
            ev = evaluate_policy_out_of_sample(prob, sol, scens)
            rows.append(
                {
                    "regime": regime_name,
                    "policy": name,
                    "expected_cost": round(ev.expected_cost, 2),
                    "cvar_95": round(ev.cvar_95, 2),
                    "worst_case_cost": round(ev.worst_case_cost, 2),
                    "fill_rate_pct": round(ev.mean_fill_rate * 100.0, 2),
                    "stockout_rate_pct": round(ev.stockout_rate * 100.0, 2),
                }
            )
    return pd.DataFrame(rows)
