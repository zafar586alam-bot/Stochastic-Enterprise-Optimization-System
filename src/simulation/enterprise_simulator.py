"""Out-of-sample enterprise simulator for evaluating first-stage decisions on unseen scenarios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from src.evaluation.risk_metrics import compute_cvar, compute_var
from src.optimization.problem_data import OptimizationProblemData, OptimizationSolution
from src.scenarios.base import ScenarioSet


@dataclass
class OutOfSampleEvaluation:
    """Out-of-sample performance metrics of a fixed first-stage policy."""

    policy_name: str
    n_test_scenarios: int
    expected_cost: float
    std_cost: float
    var_95: float
    cvar_95: float
    worst_case_cost: float
    mean_fill_rate: float
    stockout_rate: float
    mean_unmet_demand: float
    mean_emergency_units: float
    mean_excess_inventory: float
    scenario_costs: np.ndarray


def evaluate_policy_out_of_sample(
    prob: OptimizationProblemData,
    solution: OptimizationSolution,
    test_scenarios: ScenarioSet,
) -> OutOfSampleEvaluation:
    """Evaluate a fixed first-stage decision (y, q, r) on unseen test_scenarios.

    For each test scenario s, solves the exact optimal second-stage recourse LP
    (shipments x, emergency e, unmet demand u, leftover inventory I).
    """
    if not solution.is_feasible:
        S = test_scenarios.n_scenarios
        return OutOfSampleEvaluation(
            policy_name=solution.mode,
            n_test_scenarios=S,
            expected_cost=float("inf"),
            std_cost=0.0,
            var_95=float("inf"),
            cvar_95=float("inf"),
            worst_case_cost=float("inf"),
            mean_fill_rate=0.0,
            stockout_rate=1.0,
            mean_unmet_demand=float(np.mean(np.sum(test_scenarios.demand_scenarios, axis=(1, 2)))),
            mean_emergency_units=0.0,
            mean_excess_inventory=0.0,
            scenario_costs=np.full(S, float("inf")),
        )

    y = solution.supplier_selected
    q = solution.procurement_qty
    r = solution.safety_stock

    P = len(prob.product_ids)
    W = len(prob.warehouse_ids)
    M = len(prob.market_ids)
    S = test_scenarios.n_scenarios

    fixed_cost = float(np.sum(prob.fixed_supplier_cost * y))
    ss_cost = float(np.sum(prob.holding_cost[:, None] * r))

    # Variables per single-scenario recourse LP:
    # x[p, w, m] (P*W*M), e[p, m] (P*M), u[p, m] (P*M), I[p, w] (P*W)
    n_x = P * W * M
    n_e = P * M
    n_u = P * M
    n_I = P * W
    n_vars = n_x + n_e + n_u + n_I

    # Build equality matrix A_eq once (independent of scenario!)
    n_eq = P * W + P * M
    A_eq = np.zeros((n_eq, n_vars), dtype=float)
    row = 0
    for p in range(P):
        for w in range(W):
            for m in range(M):
                A_eq[row, (p * W + w) * M + m] = 1.0
            A_eq[row, n_x + n_e + n_u + p * W + w] = 1.0  # I[p,w]
            row += 1
    for p in range(P):
        for m in range(M):
            for w in range(W):
                A_eq[row, (p * W + w) * M + m] = 1.0
            A_eq[row, n_x + p * M + m] = 1.0              # e[p,m]
            A_eq[row, n_x + n_e + p * M + m] = 1.0        # u[p,m]
            row += 1

    scen_costs = np.zeros(S, dtype=float)
    fill_rates = np.zeros(S, dtype=float)
    unmet_totals = np.zeros(S, dtype=float)
    emg_totals = np.zeros(S, dtype=float)
    excess_totals = np.zeros(S, dtype=float)

    for s in range(S):
        avail_s = test_scenarios.supplier_availability[s]
        dem_s = test_scenarios.demand_scenarios[s]
        tau_s = test_scenarios.transport_cost_multipliers[s]
        rho_s = test_scenarios.purchase_price_multipliers[s]

        pur_cost_s = float(
            np.sum((rho_s[None, :, None] * prob.purchase_cost[:, :, None] + tau_s * prob.sw_transport_cost[:, None, :]) * q)
        )

        # Objective vector c_rec
        c_rec = np.zeros(n_vars, dtype=float)
        for p in range(P):
            for w in range(W):
                c_rec[n_x + n_e + n_u + p * W + w] = prob.holding_cost[p] + prob.disposal_cost[p]
                for m in range(M):
                    c_rec[(p * W + w) * M + m] = tau_s * prob.wm_transport_cost[w, m]
            for m in range(M):
                c_rec[n_x + p * M + m] = prob.emergency_cost[p]
                c_rec[n_x + n_e + p * M + m] = prob.shortage_penalty[p]

        # RHS b_eq
        supply_pw = np.einsum("k,kpw->pw", avail_s, q) + r
        b_eq = np.concatenate([supply_pw.ravel(), dem_s.ravel()])

        res = linprog(c=c_rec, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
        rec_cost = float(res.fun) if res.success else 1e9
        scen_costs[s] = fixed_cost + ss_cost + pur_cost_s + rec_cost

        if res.success and res.x is not None:
            e_s = res.x[n_x : n_x + n_e].sum()
            u_s = res.x[n_x + n_e : n_x + n_e + n_u].sum()
            I_s = res.x[n_x + n_e + n_u :].sum()
        else:
            e_s, u_s, I_s = 0.0, float(dem_s.sum()), 0.0

        tot_d = float(dem_s.sum())
        fill_rates[s] = 1.0 - (u_s / max(tot_d, 1e-6))
        unmet_totals[s] = u_s
        emg_totals[s] = e_s
        excess_totals[s] = I_s

    probs = test_scenarios.probabilities
    return OutOfSampleEvaluation(
        policy_name=solution.mode,
        n_test_scenarios=S,
        expected_cost=float(np.sum(probs * scen_costs)),
        std_cost=float(np.std(scen_costs)),
        var_95=compute_var(scen_costs, alpha=0.95),
        cvar_95=compute_cvar(scen_costs, alpha=0.95),
        worst_case_cost=float(np.max(scen_costs)),
        mean_fill_rate=float(np.sum(probs * fill_rates)),
        stockout_rate=float(np.mean(unmet_totals > 1e-3)),
        mean_unmet_demand=float(np.mean(unmet_totals)),
        mean_emergency_units=float(np.mean(emg_totals)),
        mean_excess_inventory=float(np.mean(excess_totals)),
        scenario_costs=scen_costs,
    )
