"""Tests for Monte Carlo, bootstrap, and CVAE scenario generation."""

from pathlib import Path

import numpy as np

from src.config import EnterpriseConfig, SystemConfig
from src.data.load_data import load_enterprise_dataset
from src.data.preprocess import prepare_demand_series
from src.forecasting.statistical_models import SeasonalNaiveForecaster
from src.scenarios.monte_carlo import MonteCarloEngine
from src.scenarios.scenario_evaluation import evaluate_scenario_quality


def test_all_scenario_generators(tmp_path: Path) -> None:
    cfg = SystemConfig(
        enterprise=EnterpriseConfig(n_products=3, n_warehouses=2, n_suppliers=3, n_markets=2, n_history_days=90, horizon_days=7)
    )
    cfg.paths.root = tmp_path
    cfg.paths.ensure_dirs()
    dataset = load_enterprise_dataset(cfg, force_regenerate=True)
    wide = prepare_demand_series(dataset.demand_history)
    fc = SeasonalNaiveForecaster().fit_predict(wide.iloc[:75], horizon=7)

    mc = MonteCarloEngine(seed=42)
    for method in ["independent", "correlated", "copula", "bootstrap", "cvae"]:
        scens = mc.generate(dataset, wide.iloc[:75], fc, method=method, n_scenarios=30)  # type: ignore[arg-type]
        assert scens.demand_scenarios.shape == (30, 3, 2)
        assert np.all(scens.demand_scenarios >= 0.0)
        assert np.isclose(np.sum(scens.probabilities), 1.0)
        assert np.all((scens.supplier_availability >= 0.0) & (scens.supplier_availability <= 1.0))

        ev = evaluate_scenario_quality(scens, wide.iloc[75:].values)
        assert ev["mean_rel_error"] >= 0.0
