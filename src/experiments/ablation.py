"""Ablation study evaluating the contribution of each modeling component."""

from __future__ import annotations

import pandas as pd

from src.data.load_data import EnterpriseDataset
from src.forecasting.base import ForecastResult
from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.deterministic import solve_deterministic
from src.optimization.problem_data import OptimizationProblemData, point_forecast_to_market_demand
from src.optimization.stochastic import solve_stochastic_ev
from src.scenarios.base import ScenarioSet
from src.scenarios.monte_carlo import MonteCarloEngine
from src.simulation.enterprise_simulator import evaluate_policy_out_of_sample


def run_ablation_study(
    dataset: EnterpriseDataset,
    prob: OptimizationProblemData,
    history_wide: pd.DataFrame,
    dl_forecast: ForecastResult,
    stat_forecast: ForecastResult,
    test_scenarios: ScenarioSet,
    n_scenarios: int = 150,
    seed: int = 42,
) -> pd.DataFrame:
    """Systematically remove individual system components and measure out-of-sample impact."""
    mc = MonteCarloEngine(seed=seed)

    # Full system: DL Forecast + Correlated Scenarios + CVaR(0.95, lambda=0.5)
    scen_dl_corr = mc.generate(dataset, history_wide, dl_forecast, method="correlated", n_scenarios=n_scenarios)
    sol_full = solve_cvar_stochastic(prob, scen_dl_corr, alpha=0.95, risk_weight=0.50)

    # Ablation 1: Remove CVaR risk penalty (lambda = 0 -> Expected Value only)
    sol_no_cvar = solve_stochastic_ev(prob, scen_dl_corr)

    # Ablation 2: Remove cross-product correlation (Independent sampling)
    scen_dl_indep = mc.generate(dataset, history_wide, dl_forecast, method="independent", n_scenarios=n_scenarios)
    sol_no_corr = solve_cvar_stochastic(prob, scen_dl_indep, alpha=0.95, risk_weight=0.50)

    # Ablation 3: Replace DL forecast with classical Statistical forecast (ARIMA)
    scen_stat_corr = mc.generate(dataset, history_wide, stat_forecast, method="correlated", n_scenarios=n_scenarios)
    sol_no_dl = solve_cvar_stochastic(prob, scen_stat_corr, alpha=0.95, risk_weight=0.50)

    # Ablation 4: Remove scenario generation entirely (Deterministic on DL point forecast)
    det_dem = point_forecast_to_market_demand(dataset, dl_forecast.point_forecast, prob.product_ids, prob.market_ids)
    sol_no_stoch = solve_deterministic(prob, det_dem)

    variants = [
        ("Full_System (DL + Correlated + CVaR)", sol_full),
        ("Ablate_CVaR (DL + Correlated + EV)", sol_no_cvar),
        ("Ablate_Correlation (DL + Independent + CVaR)", sol_no_corr),
        ("Ablate_DL_Forecast (ARIMA + Correlated + CVaR)", sol_no_dl),
        ("Ablate_Stochastic (DL + Deterministic)", sol_no_stoch),
    ]

    rows = []
    for label, sol in variants:
        oos = evaluate_policy_out_of_sample(prob, sol, test_scenarios)
        rows.append(
            {
                "variant": label,
                "is_feasible": sol.is_feasible,
                "oos_expected_cost": round(oos.expected_cost, 2),
                "oos_cvar_95": round(oos.cvar_95, 2),
                "oos_worst_case": round(oos.worst_case_cost, 2),
                "oos_fill_rate_pct": round(oos.mean_fill_rate * 100.0, 2),
                "oos_stockout_rate_pct": round(oos.stockout_rate * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)
