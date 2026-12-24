"""Tests for synthetic data generation, validation, and preprocessing."""

from pathlib import Path

from src.config import EnterpriseConfig
from src.data.preprocess import prepare_demand_series, split_time_series
from src.data.synthetic_generator import generate_synthetic_enterprise_data
from src.data.validate_data import validate_enterprise_dataset


def test_synthetic_generation_and_validation(tmp_path: Path) -> None:
    cfg = EnterpriseConfig(n_products=3, n_warehouses=2, n_suppliers=3, n_markets=2, n_history_days=90)
    tables = generate_synthetic_enterprise_data(tmp_path, cfg=cfg, seed=42)

    assert len(tables["products"]) == 3
    assert len(tables["warehouses"]) == 2
    assert len(tables["suppliers"]) == 3
    assert len(tables["demand_history"]) == 90 * 3 * 2

    report = validate_enterprise_dataset(
        tables["products"],
        tables["warehouses"],
        tables["suppliers"],
        tables["demand_history"],
    )
    assert report.is_valid
    assert report.n_negative_demands == 0


def test_chronological_split_no_leakage(tmp_path: Path) -> None:
    cfg = EnterpriseConfig(n_products=3, n_warehouses=2, n_suppliers=2, n_markets=2, n_history_days=100)
    tables = generate_synthetic_enterprise_data(tmp_path, cfg=cfg, seed=7)
    wide = prepare_demand_series(tables["demand_history"])
    split = split_time_series(wide, train_ratio=0.7, val_ratio=0.15)

    assert len(split.train) == 70
    assert len(split.val) == 15
    assert len(split.test) == 15
    assert split.train.index.max() < split.val.index.min()
    assert split.val.index.max() < split.test.index.min()
