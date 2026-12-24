"""Reproducible synthetic enterprise dataset generator.

Generates realistic multi-product, multi-warehouse, multi-supplier, multi-market
enterprise data with correlated seasonal demand, supplier reliability profiles,
lead times, cost structures, and capacity constraints.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.config import EnterpriseConfig, set_global_seed

logger = logging.getLogger("stochopt.data.synthetic")


def generate_synthetic_enterprise_data(
    output_dir: Path,
    cfg: Optional[EnterpriseConfig] = None,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """Generate and save a complete synthetic enterprise dataset.

    Args:
        output_dir: Directory where CSV and metadata files will be saved.
        cfg: Enterprise configuration controlling dimensions and parameters.
        seed: Random seed for reproducibility.

    Returns:
        Dictionary mapping table names to DataFrames.
    """
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    cfg = cfg or EnterpriseConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    product_ids = [f"P{i+1}" for i in range(cfg.n_products)]
    warehouse_ids = [f"W{i+1}" for i in range(cfg.n_warehouses)]
    supplier_ids = [f"S{i+1}" for i in range(cfg.n_suppliers)]
    market_ids = [f"M{i+1}" for i in range(cfg.n_markets)]

    # 1. Products table
    base_unit_cost = rng.uniform(18.0, 85.0, size=cfg.n_products).round(2)
    products_df = pd.DataFrame(
        {
            "product_id": product_ids,
            "product_name": [
                "Industrial Sensor",
                "Control Valve",
                "Power Module",
                "Thermal Unit",
                "Actuator Assembly",
                "Precision Bearing",
                "Hydraulic Pump",
                "Filter Cartridge",
            ][: cfg.n_products]
            if cfg.n_products <= 8
            else [f"Product_{i+1}" for i in range(cfg.n_products)],
            "base_unit_cost": base_unit_cost,
            "selling_price": (base_unit_cost * rng.uniform(1.65, 2.20, size=cfg.n_products)).round(2),
            "holding_cost_per_unit": (base_unit_cost * rng.uniform(0.03, 0.06, size=cfg.n_products)).round(2),
            "shortage_penalty_per_unit": (base_unit_cost * rng.uniform(1.30, 1.90, size=cfg.n_products)).round(2),
            "disposal_cost_per_unit": (base_unit_cost * cfg.disposal_cost_fraction).round(2),
            "unit_volume": rng.uniform(0.5, 2.5, size=cfg.n_products).round(2),
            "base_daily_demand": rng.uniform(25.0, 75.0, size=cfg.n_products).round(1),
        }
    )

    # 2. Warehouses table
    warehouses_df = pd.DataFrame(
        {
            "warehouse_id": warehouse_ids,
            "region": [f"Region_{i+1}" for i in range(cfg.n_warehouses)],
            "capacity_units": rng.integers(1800, 3200, size=cfg.n_warehouses),
            "fixed_operating_cost": rng.uniform(800.0, 1600.0, size=cfg.n_warehouses).round(2),
            "handling_cost_per_unit": rng.uniform(0.8, 1.8, size=cfg.n_warehouses).round(2),
        }
    )

    # 3. Suppliers table (with heterogeneous cost vs reliability trade-off)
    reliability = np.linspace(0.97, 0.84, cfg.n_suppliers)
    cost_factor = np.linspace(1.12, 0.86, cfg.n_suppliers)  # cheaper suppliers are less reliable
    suppliers_df = pd.DataFrame(
        {
            "supplier_id": supplier_ids,
            "supplier_name": [f"Supplier_{chr(65+i)}" for i in range(cfg.n_suppliers)],
            "fixed_contract_cost": rng.uniform(1200.0, 2800.0, size=cfg.n_suppliers).round(2),
            "cost_multiplier": cost_factor.round(3),
            "reliability_prob": reliability.round(3),
            "lead_time_days": rng.integers(2, 7, size=cfg.n_suppliers),
            "min_order_qty": rng.integers(40, 120, size=cfg.n_suppliers),
            "max_capacity_units": rng.integers(2200, 4200, size=cfg.n_suppliers),
        }
    )

    # 4. Supplier-Product unit purchasing costs
    sp_rows = []
    for _, sup in suppliers_df.iterrows():
        for _, prod in products_df.iterrows():
            noise = rng.uniform(0.95, 1.05)
            unit_cost = round(float(prod["base_unit_cost"] * sup["cost_multiplier"] * noise), 2)
            sp_rows.append(
                {
                    "supplier_id": sup["supplier_id"],
                    "product_id": prod["product_id"],
                    "unit_purchase_cost": unit_cost,
                }
            )
    supplier_products_df = pd.DataFrame(sp_rows)

    # 5. Transportation cost matrices (supplier->warehouse and warehouse->market)
    sw_rows = []
    for s_idx, s_id in enumerate(supplier_ids):
        for w_idx, w_id in enumerate(warehouse_ids):
            dist_cost = round(float(1.5 + 0.8 * abs(s_idx - w_idx) + rng.uniform(0.2, 1.2)), 2)
            sw_rows.append(
                {
                    "origin_type": "supplier",
                    "origin_id": s_id,
                    "dest_type": "warehouse",
                    "dest_id": w_id,
                    "transport_cost_per_unit": dist_cost,
                }
            )
    wm_rows = []
    for w_idx, w_id in enumerate(warehouse_ids):
        for m_idx, m_id in enumerate(market_ids):
            dist_cost = round(float(1.8 + 1.1 * abs(w_idx - m_idx) + rng.uniform(0.3, 1.4)), 2)
            wm_rows.append(
                {
                    "origin_type": "warehouse",
                    "origin_id": w_id,
                    "dest_type": "market",
                    "dest_id": m_id,
                    "transport_cost_per_unit": dist_cost,
                }
            )
    transport_df = pd.DataFrame(sw_rows + wm_rows)

    # 6. Correlated multi-product, multi-market daily demand history
    dates = pd.date_range(end=pd.Timestamp("2025-12-31"), periods=cfg.n_history_days, freq="D")
    t = np.arange(cfg.n_history_days, dtype=float)

    # Create a positive-definite product correlation matrix
    raw_corr = rng.uniform(0.15, 0.55, size=(cfg.n_products, cfg.n_products))
    corr_matrix = 0.5 * (raw_corr + raw_corr.T)
    np.fill_diagonal(corr_matrix, 1.0)
    # Ensure PSD
    eigvals, eigvecs = np.linalg.eigh(corr_matrix)
    eigvals = np.maximum(eigvals, 0.1)
    corr_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d_inv = np.diag(1.0 / np.sqrt(np.diag(corr_matrix)))
    corr_matrix = d_inv @ corr_matrix @ d_inv

    # Market share weights
    market_shares = rng.dirichlet(np.ones(cfg.n_markets) * 3.0)

    # Macro price/economic index (AR(1) process)
    macro_index = np.zeros(cfg.n_history_days)
    macro_index[0] = 100.0
    for day in range(1, cfg.n_history_days):
        macro_index[day] = 0.96 * macro_index[day - 1] + 4.0 + rng.normal(0.0, 1.2)

    # Correlated daily shocks across products
    eps = rng.multivariate_normal(mean=np.zeros(cfg.n_products), cov=corr_matrix, size=cfg.n_history_days)

    demand_rows = []
    for day_idx, date in enumerate(dates):
        day_of_week = date.dayofweek
        weekend_factor = 0.85 if day_of_week >= 5 else 1.05
        annual_wave = 1.0 + 0.18 * np.sin(2 * np.pi * t[day_idx] / 365.0)
        trend_factor = 1.0 + 0.08 * (t[day_idx] / max(cfg.n_history_days, 1))
        promo_flag = int(rng.random() < 0.07)
        promo_lift = 1.28 if promo_flag else 1.0
        spike_flag = int(rng.random() < 0.025)
        spike_lift = rng.uniform(1.35, 1.65) if spike_flag else 1.0

        for p_idx, p_id in enumerate(product_ids):
            base_d = float(products_df.loc[p_idx, "base_daily_demand"])
            phase = p_idx * 0.6
            prod_wave = 1.0 + 0.10 * np.cos(2 * np.pi * t[day_idx] / 90.0 + phase)
            latent_mean = base_d * weekend_factor * annual_wave * trend_factor * prod_wave * promo_lift * spike_lift
            # Add correlated lognormal/normal noise
            total_prod_demand = max(0.0, latent_mean * np.exp(0.14 * eps[day_idx, p_idx]))

            for m_idx, m_id in enumerate(market_ids):
                m_noise = rng.normal(1.0, 0.06)
                qty = max(0, int(round(total_prod_demand * market_shares[m_idx] * m_noise)))
                demand_rows.append(
                    {
                        "date": date.strftime("%Y-%m-%d"),
                        "product_id": p_id,
                        "market_id": m_id,
                        "demand": qty,
                        "promo_flag": promo_flag,
                        "macro_index": round(float(macro_index[day_idx]), 2),
                        "unit_price": round(float(products_df.loc[p_idx, "selling_price"] * (0.90 if promo_flag else 1.0)), 2),
                    }
                )

    demand_df = pd.DataFrame(demand_rows)

    # Save all tables
    products_df.to_csv(output_dir / "products.csv", index=False)
    warehouses_df.to_csv(output_dir / "warehouses.csv", index=False)
    suppliers_df.to_csv(output_dir / "suppliers.csv", index=False)
    supplier_products_df.to_csv(output_dir / "supplier_products.csv", index=False)
    transport_df.to_csv(output_dir / "transport_costs.csv", index=False)
    demand_df.to_csv(output_dir / "demand_history.csv", index=False)

    metadata = {
        "seed": seed,
        "data_origin": "synthetic",
        "n_products": cfg.n_products,
        "n_warehouses": cfg.n_warehouses,
        "n_suppliers": cfg.n_suppliers,
        "n_markets": cfg.n_markets,
        "n_history_days": cfg.n_history_days,
        "total_budget": cfg.total_budget,
        "service_level_target": cfg.service_level_target,
    }
    with open(output_dir / "enterprise_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Generated synthetic enterprise dataset at %s (%d demand rows)", output_dir, len(demand_df))
    return {
        "products": products_df,
        "warehouses": warehouses_df,
        "suppliers": suppliers_df,
        "supplier_products": supplier_products_df,
        "transport_costs": transport_df,
        "demand_history": demand_df,
    }
