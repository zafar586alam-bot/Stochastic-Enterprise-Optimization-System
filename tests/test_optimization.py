"""Tests for mathematical optimization feasibility, CVaR, chance constraints, and risk metrics."""

from pathlib import Path

import numpy as np

from src.config import EnterpriseConfig, SystemConfig
from src.data.load_data import load_enterprise_dataset
from src.data.preprocess import prepare_demand_series
from src.evaluation.risk_metrics import compute_cvar, compute_var
from src.forecasting.statistical_models import SeasonalNaiveForecaster
from src.optimization.chance_constraints import solve_chance_constrained
from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.deterministic import solve_deterministic
from src.optimization.distributionally_robust import solve_distributionally_robust
from src.optimization.problem_data import extract_problem_data, point_forecast_to_market_demand
from src.optimization.robust import solve_robust
from src.optimization.stochastic import solve_stochastic_ev
from src.scenarios.monte_carlo import MonteCarloEngine


def test_risk_metrics_calculation() -> None:
    losses = np.array([10.0, 20.0, 30.0, 40.0, 100.0])
    var80 = compute_var(losses, alpha=0.80)
    cvar80 = compute_cvar(losses, alpha=0.80)
    assert cvar80 >= var80


def test_all_optimization_modes_feasible(tmp_path: Path) -> None:
    ent_cfg = EnterpriseConfig(
        n_products=3, n_warehouses=2, n_suppliers=3, n_markets=2, n_history_days=90, horizon_days=7, total_budget=150000.0
    )
    cfg = SystemConfig(enterprise=ent_cfg)
    cfg.paths.root = tmp_path
    cfg.paths.ensure_dirs()
    dataset = load_enterprise_dataset(cfg, force_regenerate=True)
    wide = prepare_demand_series(dataset.demand_history)
    fc = SeasonalNaiveForecaster().fit_predict(wide.iloc[:75], horizon=7)
    scens = MonteCarloEngine(seed=42).generate(dataset, wide.iloc[:75], fc, method="correlated", n_scenarios=25)

    prob = extract_problem_data(dataset, ent_cfg)
    det_dem = point_forecast_to_market_demand(dataset, fc.point_forecast, prob.product_ids, prob.market_ids)

    sol_det = solve_deterministic(prob, det_dem)
    sol_ev = solve_stochastic_ev(prob, scens)
    sol_cvar = solve_cvar_stochastic(prob, scens, alpha=0.95, risk_weight=0.50)
    sol_cc = solve_chance_constrained(prob, scens, epsilon=0.10)
    sol_rob = solve_robust(prob, scens, gamma=1.5)
    sol_dro = solve_distributionally_robust(prob, scens, ambiguity_radius=0.15)

    for sol in [sol_det, sol_ev, sol_cvar, sol_cc, sol_rob, sol_dro]:
        assert sol.is_feasible, f"{sol.mode} failed feasibility: {sol.constraint_violations}"
        assert sol.constraint_violations == []
        assert sol.budget_utilization <= 1.0 + 1e-4

    # CVaR optimization should achieve CVaR <= EV's CVaR (within numerical tolerance)
    assert sol_cvar.cvar_95 <= sol_ev.cvar_95 + 1.0
