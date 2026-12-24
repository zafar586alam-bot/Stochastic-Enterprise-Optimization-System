"""Shared sparse MILP builder using SciPy/HiGHS for fast, exact two-stage stochastic & risk optimization."""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from src.optimization.problem_data import (
    OptimizationProblemData,
    OptimizationSolution,
    verify_first_stage_feasibility,
)
from src.scenarios.base import ScenarioSet


def solve_two_stage_milp(
    prob: OptimizationProblemData,
    scenarios: ScenarioSet,
    mode: str = "stochastic_ev",
    cvar_alpha: float = 0.95,
    cvar_lambda: float = 0.0,
    chance_epsilon: Optional[float] = None,
    time_limit: float = 60.0,
) -> OptimizationSolution:
    """Solve the unified two-stage enterprise MILP (EV, CVaR, or Chance-Constrained) via HiGHS.

    Variable layout:
      - y[k]          : K binary supplier selection variables
      - q[k, p, w]    : K*P*W procurement quantities
      - r[p, w]       : P*W safety stock
      - x[s, p, w, m] : S*P*W*M warehouse-to-market shipments
      - e[s, p, m]    : S*P*M emergency procurement
      - u[s, p, m]    : S*P*M unmet demand
      - I[s, p, w]    : S*P*W excess inventory
      - (if cvar_lambda > 0): eta (1), nu[s] (S)
      - (if chance_epsilon is not None): z[s] (S binary violation indicators)
    """
    t0 = time.perf_counter()
    K = len(prob.supplier_ids)
    P = len(prob.product_ids)
    W = len(prob.warehouse_ids)
    M = len(prob.market_ids)
    S = scenarios.n_scenarios

    use_cvar = cvar_lambda > 1e-9
    use_cc = chance_epsilon is not None

    # Offsets
    off_y = 0
    off_q = off_y + K
    off_r = off_q + K * P * W
    off_x = off_r + P * W
    off_e = off_x + S * P * W * M
    off_u = off_e + S * P * M
    off_I = off_u + S * P * M
    n_vars = off_I + S * P * W

    off_eta = n_vars if use_cvar else -1
    off_nu = (off_eta + 1) if use_cvar else -1
    if use_cvar:
        n_vars += 1 + S

    off_z = n_vars if use_cc else -1
    if use_cc:
        n_vars += S

    def idx_q(k: int, p: int, w: int) -> int:
        return off_q + (k * P + p) * W + w

    def idx_r(p: int, w: int) -> int:
        return off_r + p * W + w

    def idx_x(s: int, p: int, w: int, m: int) -> int:
        return off_x + ((s * P + p) * W + w) * M + m

    def idx_e(s: int, p: int, m: int) -> int:
        return off_e + (s * P + p) * M + m

    def idx_u(s: int, p: int, m: int) -> int:
        return off_u + (s * P + p) * M + m

    def idx_I(s: int, p: int, w: int) -> int:
        return off_I + (s * P + p) * W + w

    probs = scenarios.probabilities
    ev_weight = 1.0 - cvar_lambda if use_cvar else 1.0

    # Objective vector c
    c = np.zeros(n_vars, dtype=float)
    # First-stage fixed & safety stock costs (constant across scenarios)
    c[off_y : off_y + K] = ev_weight * prob.fixed_supplier_cost
    for p in range(P):
        for w in range(W):
            c[idx_r(p, w)] = ev_weight * prob.holding_cost[p]

    # Scenario-weighted procurement & recourse costs
    for s in range(S):
        ps = probs[s]
        tau_s = scenarios.transport_cost_multipliers[s]
        rho_s = scenarios.purchase_price_multipliers[s]

        for k in range(K):
            for p in range(P):
                for w in range(W):
                    c[idx_q(k, p, w)] += ev_weight * ps * (
                        rho_s[p] * prob.purchase_cost[k, p] + tau_s * prob.sw_transport_cost[k, w]
                    )

        for p in range(P):
            for w in range(W):
                c[idx_I(s, p, w)] += ev_weight * ps * (prob.holding_cost[p] + prob.disposal_cost[p])
                for m in range(M):
                    c[idx_x(s, p, w, m)] += ev_weight * ps * tau_s * prob.wm_transport_cost[w, m]
            for m in range(M):
                c[idx_e(s, p, m)] += ev_weight * ps * prob.emergency_cost[p]
                c[idx_u(s, p, m)] += ev_weight * ps * prob.shortage_penalty[p]

    if use_cvar:
        c[off_eta] = cvar_lambda
        c[off_nu : off_nu + S] = cvar_lambda * probs / (1.0 - cvar_alpha)

    # Integrality & bounds
    integrality = np.zeros(n_vars, dtype=int)
    integrality[off_y : off_y + K] = 1
    if use_cc:
        integrality[off_z : off_z + S] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[off_y : off_y + K] = 1.0
    if use_cvar:
        lb[off_eta] = -np.inf
    if use_cc:
        ub[off_z : off_z + S] = 1.0

    # Build sparse constraints
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    con_lb: List[float] = []
    con_ub: List[float] = []
    r_idx = 0

    def add_row(entries: List[Tuple[int, float]], low: float, high: float) -> None:
        nonlocal r_idx
        for col, val in entries:
            rows.append(r_idx)
            cols.append(col)
            vals.append(val)
        con_lb.append(low)
        con_ub.append(high)
        r_idx += 1

    # 1. Supplier capacity & MOQ
    for k in range(K):
        cap_entries = [(idx_q(k, p, w), 1.0) for p in range(P) for w in range(W)]
        cap_entries.append((off_y + k, -prob.supplier_capacity[k]))
        add_row(cap_entries, -np.inf, 0.0)

        moq_entries = [(idx_q(k, p, w), 1.0) for p in range(P) for w in range(W)]
        moq_entries.append((off_y + k, -prob.supplier_moq[k]))
        add_row(moq_entries, 0.0, np.inf)

    # 2. Warehouse capacity
    for w in range(W):
        wh_entries = []
        for p in range(P):
            vp = prob.product_volume[p]
            wh_entries.append((idx_r(p, w), vp))
            for k in range(K):
                wh_entries.append((idx_q(k, p, w), vp))
        add_row(wh_entries, -np.inf, prob.warehouse_capacity[w])

    # 3. First-stage budget constraint
    bud_entries = [(off_y + k, prob.fixed_supplier_cost[k]) for k in range(K)]
    for k in range(K):
        for p in range(P):
            for w in range(W):
                bud_entries.append((idx_q(k, p, w), prob.purchase_cost[k, p] + prob.sw_transport_cost[k, w]))
    for p in range(P):
        for w in range(W):
            bud_entries.append((idx_r(p, w), prob.holding_cost[p]))
    add_row(bud_entries, -np.inf, prob.total_budget)

    # 4. Second-stage inventory flow & market demand balance
    for s in range(S):
        avail_s = scenarios.supplier_availability[s]
        dem_s = scenarios.demand_scenarios[s]
        for p in range(P):
            for w in range(W):
                flow_entries = [(idx_r(p, w), -1.0), (idx_I(s, p, w), 1.0)]
                for k in range(K):
                    flow_entries.append((idx_q(k, p, w), -avail_s[k]))
                for m in range(M):
                    flow_entries.append((idx_x(s, p, w, m), 1.0))
                add_row(flow_entries, 0.0, 0.0)

            for m in range(M):
                dem_entries = [(idx_e(s, p, m), 1.0), (idx_u(s, p, m), 1.0)]
                for w in range(W):
                    dem_entries.append((idx_x(s, p, w, m), 1.0))
                add_row(dem_entries, dem_s[p, m], dem_s[p, m])

    # 5. CVaR linearization: nu_s >= L_s - eta  =>  L_s - eta - nu_s <= 0
    if use_cvar:
        for s in range(S):
            tau_s = scenarios.transport_cost_multipliers[s]
            rho_s = scenarios.purchase_price_multipliers[s]
            cvar_entries = [(off_eta, -1.0), (off_nu + s, -1.0)]
            for k in range(K):
                cvar_entries.append((off_y + k, prob.fixed_supplier_cost[k]))
                for p in range(P):
                    for w in range(W):
                        cvar_entries.append(
                            (idx_q(k, p, w), rho_s[p] * prob.purchase_cost[k, p] + tau_s * prob.sw_transport_cost[k, w])
                        )
            for p in range(P):
                for w in range(W):
                    cvar_entries.append((idx_r(p, w), prob.holding_cost[p]))
                    cvar_entries.append((idx_I(s, p, w), prob.holding_cost[p] + prob.disposal_cost[p]))
                    for m in range(M):
                        cvar_entries.append((idx_x(s, p, w, m), tau_s * prob.wm_transport_cost[w, m]))
                for m in range(M):
                    cvar_entries.append((idx_e(s, p, m), prob.emergency_cost[p]))
                    cvar_entries.append((idx_u(s, p, m), prob.shortage_penalty[p]))
            add_row(cvar_entries, -np.inf, 0.0)

    # 6. Chance constraints: sum_{p,m} u_{s,p,m} - M_s * z_s <= (1 - SL_target) * sum D_{s,p,m}
    if use_cc:
        assert chance_epsilon is not None
        for s in range(S):
            total_d_s = float(np.sum(scenarios.demand_scenarios[s]))
            max_allowed_shortage = (1.0 - prob.service_level_target) * total_d_s
            big_m = max(total_d_s, 1.0)
            cc_entries = [(idx_u(s, p, m), 1.0) for p in range(P) for m in range(M)]
            cc_entries.append((off_z + s, -big_m))
            add_row(cc_entries, -np.inf, max_allowed_shortage)

        prob_entries = [(off_z + s, probs[s]) for s in range(S)]
        add_row(prob_entries, -np.inf, float(chance_epsilon))

    A = sparse.csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    constraints = LinearConstraint(A, lb=np.array(con_lb), ub=np.array(con_ub))
    bounds = Bounds(lb=lb, ub=ub)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": time_limit, "mip_rel_gap": 1e-4},
    )

    solve_time = time.perf_counter() - t0
    if not res.success or res.x is None:
        return OptimizationSolution(
            mode=mode,
            status="infeasible" if res.status == 1 else f"error:{res.message}",
            is_feasible=False,
            objective_value=float("inf"),
            expected_cost=float("inf"),
            cvar_95=float("inf"),
            worst_case_cost=float("inf"),
            expected_service_level=0.0,
            budget_utilization=0.0,
            solve_time_sec=solve_time,
            constraint_violations=[res.message],
        )

    sol_x = res.x
    y_val = np.round(sol_x[off_y : off_y + K])
    q_val = np.maximum(0.0, sol_x[off_q : off_q + K * P * W].reshape(K, P, W))
    r_val = np.maximum(0.0, sol_x[off_r : off_r + P * W].reshape(P, W))
    x_val = np.maximum(0.0, sol_x[off_x : off_x + S * P * W * M].reshape(S, P, W, M))
    e_val = np.maximum(0.0, sol_x[off_e : off_e + S * P * M].reshape(S, P, M))
    u_val = np.maximum(0.0, sol_x[off_u : off_u + S * P * M].reshape(S, P, M))
    I_val = np.maximum(0.0, sol_x[off_I : off_I + S * P * W].reshape(S, P, W))

    # Compute exact scenario costs
    scen_costs = np.zeros(S, dtype=float)
    fixed_cost = float(np.sum(prob.fixed_supplier_cost * y_val))
    ss_cost = float(np.sum(prob.holding_cost[:, None] * r_val))
    for s in range(S):
        tau_s = scenarios.transport_cost_multipliers[s]
        rho_s = scenarios.purchase_price_multipliers[s]
        pur_c = float(np.sum((rho_s[None, :, None] * prob.purchase_cost[:, :, None] + tau_s * prob.sw_transport_cost[:, None, :]) * q_val))
        wm_c = float(np.sum(tau_s * prob.wm_transport_cost[None, :, :] * x_val[s]))
        emg_c = float(np.sum(prob.emergency_cost[:, None] * e_val[s]))
        short_c = float(np.sum(prob.shortage_penalty[:, None] * u_val[s]))
        inv_c = float(np.sum((prob.holding_cost[:, None] + prob.disposal_cost[:, None]) * I_val[s]))
        scen_costs[s] = fixed_cost + ss_cost + pur_c + wm_c + emg_c + short_c + inv_c

    exp_cost = float(np.sum(probs * scen_costs))
    sorted_costs = np.sort(scen_costs)
    tail_idx = max(1, int(np.ceil(0.05 * S)))
    cvar_95 = float(np.mean(sorted_costs[-tail_idx:]))
    worst_case = float(np.max(scen_costs))

    total_dem_per_s = np.sum(scenarios.demand_scenarios, axis=(1, 2))
    unmet_per_s = np.sum(u_val, axis=(1, 2))
    fill_rates = 1.0 - np.divide(unmet_per_s, np.maximum(total_dem_per_s, 1e-6))
    exp_sl = float(np.sum(probs * fill_rates))

    spend = float(
        fixed_cost
        + ss_cost
        + np.sum((prob.purchase_cost[:, :, None] + prob.sw_transport_cost[:, None, :]) * q_val)
    )
    violations = verify_first_stage_feasibility(prob, y_val, q_val, r_val)

    return OptimizationSolution(
        mode=mode,
        status="optimal" if res.status == 0 else "feasible",
        is_feasible=len(violations) == 0,
        objective_value=float(res.fun),
        expected_cost=exp_cost,
        cvar_95=cvar_95,
        worst_case_cost=worst_case,
        expected_service_level=exp_sl,
        budget_utilization=spend / prob.total_budget,
        solve_time_sec=solve_time,
        optimality_gap=0.0 if res.status == 0 else None,
        supplier_selected=y_val,
        procurement_qty=q_val,
        safety_stock=r_val,
        scenario_costs=scen_costs,
        scenario_unmet_demand=unmet_per_s,
        constraint_violations=violations,
    )
