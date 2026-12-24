"""Unified dataset loader supporting synthetic, local CSV, and external datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import SystemConfig
from src.data.synthetic_generator import generate_synthetic_enterprise_data
from src.data.validate_data import DataQualityReport, validate_enterprise_dataset

logger = logging.getLogger("stochopt.data.load")


@dataclass
class EnterpriseDataset:
    """Container for all enterprise tables and metadata."""

    products: pd.DataFrame
    warehouses: pd.DataFrame
    suppliers: pd.DataFrame
    supplier_products: pd.DataFrame
    transport_costs: pd.DataFrame
    demand_history: pd.DataFrame
    data_origin: str
    quality_report: DataQualityReport


def load_enterprise_dataset(
    cfg: SystemConfig,
    data_dir: Optional[Path] = None,
    force_regenerate: bool = False,
) -> EnterpriseDataset:
    """Load the enterprise dataset from disk, generating synthetic data if needed.

    Args:
        cfg: System configuration.
        data_dir: Optional custom directory containing the enterprise CSVs.
        force_regenerate: If True, regenerate synthetic data even if files exist.

    Returns:
        Validated EnterpriseDataset instance.
    """
    target_dir = Path(data_dir) if data_dir is not None else cfg.paths.synthetic_data_dir
    required_files = [
        "products.csv",
        "warehouses.csv",
        "suppliers.csv",
        "supplier_products.csv",
        "transport_costs.csv",
        "demand_history.csv",
    ]

    files_exist = all((target_dir / fname).exists() for fname in required_files)
    if not files_exist or force_regenerate:
        if data_dir is not None and not force_regenerate:
            raise FileNotFoundError(f"Custom data directory {target_dir} is missing required CSV files.")
        generate_synthetic_enterprise_data(target_dir, cfg=cfg.enterprise, seed=cfg.seed)

    products = pd.read_csv(target_dir / "products.csv")
    warehouses = pd.read_csv(target_dir / "warehouses.csv")
    suppliers = pd.read_csv(target_dir / "suppliers.csv")
    supplier_products = pd.read_csv(target_dir / "supplier_products.csv")
    transport_costs = pd.read_csv(target_dir / "transport_costs.csv")
    demand_history = pd.read_csv(target_dir / "demand_history.csv")

    report = validate_enterprise_dataset(products, warehouses, suppliers, demand_history)
    if not report.is_valid:
        raise ValueError(f"Dataset validation failed: {report.errors}")

    origin = "synthetic" if target_dir == cfg.paths.synthetic_data_dir else f"custom:{target_dir.name}"
    return EnterpriseDataset(
        products=products,
        warehouses=warehouses,
        suppliers=suppliers,
        supplier_products=supplier_products,
        transport_costs=transport_costs,
        demand_history=demand_history,
        data_origin=origin,
        quality_report=report,
    )


def load_custom_demand_csv(csv_path: Path) -> pd.DataFrame:
    """Load and standardize a user-uploaded CSV demand file.

    Supports either long format (date, product_id, demand[, market_id]) or
    wide format (date, P1, P2, ...).
    """
    df = pd.read_csv(csv_path)
    if "date" not in df.columns:
        raise ValueError("Uploaded CSV must contain a 'date' column.")

    if {"product_id", "demand"}.issubset(df.columns):
        out = df.copy()
        if "market_id" not in out.columns:
            out["market_id"] = "M1"
        return out

    # Convert wide format to long format
    value_cols = [c for c in df.columns if c != "date"]
    if not value_cols:
        raise ValueError("Wide CSV must contain at least one product demand column besides 'date'.")
    long_df = df.melt(id_vars=["date"], value_vars=value_cols, var_name="product_id", value_name="demand")
    long_df["market_id"] = "M1"
    return long_df
