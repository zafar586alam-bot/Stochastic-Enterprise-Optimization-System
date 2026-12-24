"""End-to-end integration test of the complete pipeline on synthetic data."""

from pathlib import Path

from src.config import EnterpriseConfig, SystemConfig
from src.data.load_data import load_enterprise_dataset
from src.data.preprocess import prepare_demand_series, split_time_series
from src.experiments.run_experiments import build_held_out_test_scenarios
from src.forecasting.dl_models import GRUForecaster
from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.deterministic import solve_deterministic
from src.optimization.problem_data import extract_problem_data, point_forecast_to_market_demand
from src.scenarios.monte_carlo import MonteCarloEngine
from src.simulation.enterprise_simulator import evaluate_policy_out_of_sample


def test_end_to_end_pipeline(tmp_path: Path) -> None:
    ent_cfg = EnterpriseConfig(
        n_products=3, n_warehouses=2, n_suppliers=3, n_markets=2, n_history_days=90, horizon_days=7, total_budget=150000.0
    )
    cfg = SystemConfig(enterprise=ent_cfg)
    cfg.paths.root = tmp_path
    cfg.paths.ensure_dirs()

    dataset = load_enterprise_dataset(cfg, force_regenerate=True)
    wide = prepare_demand_series(dataset.demand_history)
    split = split_time_series(wide, train_ratio=0.7, val_ratio=0.15)

    fc = GRUForecaster(context_length=14, hidden_size=16, epochs=5, seed=42).fit_predict(split.train, horizon=7)
    train_scens = MonteCarloEngine(seed=42).generate(dataset, split.train, fc, method="correlated", n_scenarios=30)
    test_scens = build_held_out_test_scenarios(dataset, split.test, horizon=7, n_test_scenarios=30, seed=99)

    prob = extract_problem_data(dataset, ent_cfg)
    det_dem = point_forecast_to_market_demand(dataset, fc.point_forecast, prob.product_ids, prob.market_ids)

    sol_det = solve_deterministic(prob, det_dem)
    sol_cvar = solve_cvar_stochastic(prob, train_scens, alpha=0.95, risk_weight=0.50)

    oos_det = evaluate_policy_out_of_sample(prob, sol_det, test_scens)
    oos_cvar = evaluate_policy_out_of_sample(prob, sol_cvar, test_scens)

    assert sol_det.is_feasible and sol_cvar.is_feasible
    assert oos_det.expected_cost > 0 and oos_cvar.expected_cost > 0
    assert 0.0 <= oos_cvar.mean_fill_rate <= 1.0
