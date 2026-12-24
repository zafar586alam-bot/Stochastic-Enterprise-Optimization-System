"""Problem data structures, parameter extraction, and independent constraint verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from src.config import EnterpriseConfig
from src.data.load_data import EnterpriseDataset
from src.data.preprocess import prepare_market_shares


@dataclass
class OptimizationProblemData:
    """Self-contained numerical tensors for the enterprise optimization problem."""

    product_ids: List[str]
    warehouse_ids: List[str]
    supplier_ids: List[str]
    market_ids: List[str]

    # Costs & capacities
    fixed_supplier_cost: np.ndarray        # (K,)
    supplier_capacity: np.ndarray          # (K,)
    supplier_moq: np.ndarray               # (K,)
    warehouse_capacity: np.ndarray         # (W,)
    product_volume: np.ndarray             # (P,)
    purchase_cost: np.ndarray              # (K, P)
    sw_transport_cost: np.ndarray          # (K, W)
    wm_transport_cost: np.ndarray          # (W, M)
    holding_cost: np.ndarray               # (P,)
    shortage_penalty: np.ndarray           # (P,)
    emergency_cost: np.ndarray             # (P,)
    disposal_cost: np.ndarray              # (P,)
    total_budget: float
    service_level_target: float


@dataclass
class OptimizationSolution:
    """Structured output from any optimization solver."""

    mode: str
    status: str  # "optimal", "feasible", "infeasible", "error"
    is_feasible: bool
    objective_value: float
    expected_cost: float
    cvar_95: float
    worst_case_cost: float
    expected_service_level: float
    budget_utilization: float
    solve_time_sec: float
    optimality_gap: Optional[float] = None

    # First-stage decisions
    supplier_selected: np.ndarray = field(default_factory=lambda: np.array([]))   # (K,)
    procurement_qty: np.ndarray = field(default_factory=lambda: np.array([]))     # (K, P, W)
    safety_stock: np.ndarray = field(default_factory=lambda: np.array([]))        # (P, W)

    # Scenario-level cost breakdown
    scenario_costs: np.ndarray = field(default_factory=lambda: np.array([]))      # (S,)
    scenario_unmet_demand: np.ndarray = field(default_factory=lambda: np.array([]))  # (S,)
    constraint_violations: List[str] = field(default_factory=list)


def extract_problem_data(
    dataset: EnterpriseDataset,
    enterprise_cfg: Optional[EnterpriseConfig] = None,
) -> OptimizationProblemData:
    """Convert EnterpriseDataset DataFrames into aligned NumPy arrays."""
    cfg = enterprise_cfg or EnterpriseConfig()

    products = dataset.products.sort_values("product_id").reset_index(drop=True)
    warehouses = dataset.warehouses.sort_values("warehouse_id").reset_index(drop=True)
    suppliers = dataset.suppliers.sort_values("supplier_id").reset_index(drop=True)

    p_ids = products["product_id"].tolist()
    w_ids = warehouses["warehouse_id"].tolist()
    k_ids = suppliers["supplier_id"].tolist()
    m_ids = sorted(dataset.demand_history["market_id"].unique().tolist())

    sp_piv = (
        dataset.supplier_products.pivot(index="supplier_id", columns="product_id", values="unit_purchase_cost")
        .reindex(index=k_ids, columns=p_ids)
        .fillna(products["base_unit_cost"].mean())
        .values.astype(float)
    )

    tc = dataset.transport_costs
    sw_df = tc[(tc["origin_type"] == "supplier") & (tc["dest_type"] == "warehouse")]
    sw_piv = (
        sw_df.pivot(index="origin_id", columns="dest_id", values="transport_cost_per_unit")
        .reindex(index=k_ids, columns=w_ids)
        .fillna(2.5)
        .values.astype(float)
    )

    wm_df = tc[(tc["origin_type"] == "warehouse") & (tc["dest_type"] == "market")]
    wm_piv = (
        wm_df.pivot(index="origin_id", columns="dest_id", values="transport_cost_per_unit")
        .reindex(index=w_ids, columns=m_ids)
        .fillna(3.0)
        .values.astype(float)
    )

    base_cost = products["base_unit_cost"].values.astype(float)
    return OptimizationProblemData(
        product_ids=p_ids,
        warehouse_ids=w_ids,
        supplier_ids=k_ids,
        market_ids=m_ids,
        fixed_supplier_cost=suppliers["fixed_contract_cost"].values.astype(float),
        supplier_capacity=suppliers["max_capacity_units"].values.astype(float),
        supplier_moq=suppliers["min_order_qty"].values.astype(float),
        warehouse_capacity=warehouses["capacity_units"].values.astype(float),
        product_volume=products["unit_volume"].values.astype(float),
        purchase_cost=sp_piv,
        sw_transport_cost=sw_piv,
        wm_transport_cost=wm_piv,
        holding_cost=products["holding_cost_per_unit"].values.astype(float),
        shortage_penalty=products["shortage_penalty_per_unit"].values.astype(float),
        emergency_cost=base_cost * cfg.emergency_cost_multiplier,
        disposal_cost=products["disposal_cost_per_unit"].values.astype(float),
        total_budget=float(cfg.total_budget),
        service_level_target=float(cfg.service_level_target),
    )


def verify_first_stage_feasibility(
    prob: OptimizationProblemData,
    y: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    tol: float = 1e-4,
) -> List[str]:
    """Independently verify all first-stage constraints on (y, q, r)."""
    violations: List[str] = []
    if np.any(q < -tol) or np.any(r < -tol):
        violations.append("Negative procurement or safety stock.")

    y_bin = np.round(y)
    if np.any(np.abs(y - y_bin) > 1e-3):
        violations.append("Non-binary supplier selection variable.")

    # Supplier capacity & MOQ
    for k, s_id in enumerate(prob.supplier_ids):
        total_k = float(np.sum(q[k]))
        if total_k > prob.supplier_capacity[k] * y_bin[k] + tol:
            violations.append(f"Supplier {s_id} capacity exceeded ({total_k:.1f} > {prob.supplier_capacity[k] * y_bin[k]:.1f}).")
        if total_k < prob.supplier_moq[k] * y_bin[k] - tol:
            violations.append(f"Supplier {s_id} MOQ violated ({total_k:.1f} < {prob.supplier_moq[k] * y_bin[k]:.1f}).")

    # Warehouse capacity
    for w, w_id in enumerate(prob.warehouse_ids):
        vol = float(np.sum(prob.product_volume * (np.sum(q[:, :, w], axis=0) + r[:, w])))
        if vol > prob.warehouse_capacity[w] + tol:
            violations.append(f"Warehouse {w_id} capacity exceeded ({vol:.1f} > {prob.warehouse_capacity[w]:.1f}).")

    # Budget
    first_stage_spend = float(
        np.sum(prob.fixed_supplier_cost * y_bin)
        + np.sum((prob.purchase_cost[:, :, None] + prob.sw_transport_cost[:, None, :]) * q)
        + np.sum(prob.holding_cost[:, None] * r)
    )
    if first_stage_spend > prob.total_budget + tol:
        violations.append(f"Budget exceeded ({first_stage_spend:.2f} > {prob.total_budget:.2f}).")

    return violations


def point_forecast_to_market_demand(
    dataset: EnterpriseDataset,
    point_forecast: np.ndarray,
    product_ids: List[str],
    market_ids: List[str],
) -> np.ndarray:
    """Aggregate daily point forecast (H, P) to total horizon demand per (P, M)."""
    total_p = np.sum(point_forecast, axis=0)
    shares_df = prepare_market_shares(dataset.demand_history)
    shares = shares_df.reindex(index=product_ids, columns=market_ids).fillna(1.0 / len(market_ids)).values
    return total_p[:, None] * shares
