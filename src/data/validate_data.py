"""Data validation and quality reporting for enterprise datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import pandas as pd


@dataclass
class DataQualityReport:
    """Structured report on dataset schema, completeness, and consistency."""

    is_valid: bool
    n_rows: int
    n_missing_values: int
    n_negative_demands: int
    date_range: str
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    summary_stats: Dict[str, float] = field(default_factory=dict)


def validate_enterprise_dataset(
    products: pd.DataFrame,
    warehouses: pd.DataFrame,
    suppliers: pd.DataFrame,
    demand_history: pd.DataFrame,
) -> DataQualityReport:
    """Validate enterprise dataset tables for schema, missing values, and domain constraints."""
    errors: List[str] = []
    warnings: List[str] = []

    required_product_cols = {"product_id", "base_unit_cost", "holding_cost_per_unit", "shortage_penalty_per_unit"}
    required_warehouse_cols = {"warehouse_id", "capacity_units"}
    required_supplier_cols = {"supplier_id", "reliability_prob", "max_capacity_units"}
    required_demand_cols = {"date", "product_id", "market_id", "demand"}

    for name, df, req in [
        ("products", products, required_product_cols),
        ("warehouses", warehouses, required_warehouse_cols),
        ("suppliers", suppliers, required_supplier_cols),
        ("demand_history", demand_history, required_demand_cols),
    ]:
        missing_cols = req - set(df.columns)
        if missing_cols:
            errors.append(f"Table '{name}' missing required columns: {sorted(missing_cols)}")
        if df.empty:
            errors.append(f"Table '{name}' is empty.")

    n_missing = int(demand_history.isna().sum().sum()) if not demand_history.empty else 0
    if n_missing > 0:
        warnings.append(f"demand_history contains {n_missing} missing values.")

    n_negative = 0
    date_range = "N/A"
    summary_stats: Dict[str, float] = {}

    if not demand_history.empty and "demand" in demand_history.columns:
        n_negative = int((demand_history["demand"] < 0).sum())
        if n_negative > 0:
            errors.append(f"demand_history contains {n_negative} negative demand values.")
        summary_stats = {
            "mean_demand": float(demand_history["demand"].mean()),
            "std_demand": float(demand_history["demand"].std()),
            "min_demand": float(demand_history["demand"].min()),
            "max_demand": float(demand_history["demand"].max()),
            "zero_demand_rate": float((demand_history["demand"] == 0).mean()),
        }

    if not demand_history.empty and "date" in demand_history.columns:
        parsed_dates = pd.to_datetime(demand_history["date"], errors="coerce")
        if parsed_dates.isna().any():
            errors.append("demand_history contains unparseable dates.")
        else:
            date_range = f"{parsed_dates.min().date()} to {parsed_dates.max().date()}"

    if not suppliers.empty and "reliability_prob" in suppliers.columns:
        invalid_rel = ((suppliers["reliability_prob"] <= 0) | (suppliers["reliability_prob"] > 1)).sum()
        if invalid_rel > 0:
            errors.append("suppliers.reliability_prob must be in (0, 1].")

    return DataQualityReport(
        is_valid=len(errors) == 0,
        n_rows=len(demand_history),
        n_missing_values=n_missing,
        n_negative_demands=n_negative,
        date_range=date_range,
        warnings=warnings,
        errors=errors,
        summary_stats=summary_stats,
    )
