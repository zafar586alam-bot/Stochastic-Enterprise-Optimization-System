"""End-to-end experimental runner for all research questions (Experiments A-G)."""

from __future__ import annotations

import json
import logging
import time
from typing import Dict

import numpy as np
import pandas as pd

from src.config import SystemConfig, load_config, setup_logging
from src.data.load_data import load_enterprise_dataset
from src.data.preprocess import prepare_demand_series, prepare_market_shares, split_time_series
from src.evaluation.optimization_metrics import summarize_optimization_comparison
from src.experiments.ablation import run_ablation_study
from src.experiments.sensitivity import run_budget_sensitivity, run_risk_aversion_sweep
from src.forecasting.dl_models import GRUForecaster, LSTMForecaster, TransformerForecaster
from src.forecasting.evaluation import compute_forecast_metrics
from src.forecasting.ml_models import (
    GradientBoostingForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
)
from src.forecasting.probabilistic_models import DeepEnsembleForecaster, QuantileGRUForecaster
from src.forecasting.statistical_models import (
    ARIMAForecaster,
    ExponentialSmoothingForecaster,
    MovingAverageForecaster,
    SeasonalNaiveForecaster,
)
from src.optimization.chance_constraints import solve_chance_constrained
from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.deterministic import solve_deterministic
from src.optimization.distributionally_robust import solve_distributionally_robust
from src.optimization.problem_data import extract_problem_data, point_forecast_to_market_demand
from src.optimization.robust import solve_robust
from src.optimization.stochastic import solve_stochastic_ev
from src.scenarios.base import ScenarioSet
from src.scenarios.monte_carlo import MonteCarloEngine
from src.scenarios.scenario_evaluation import evaluate_scenario_quality
from src.simulation.enterprise_simulator import evaluate_policy_out_of_sample
from src.simulation.stress_testing import run_stress_tests
from src.visualization.plots import save_research_figures

logger = logging.getLogger("stochopt.experiments")


def build_held_out_test_scenarios(
    dataset,
    test_df: pd.DataFrame,
    horizon: int,
    n_test_scenarios: int = 200,
    seed: int = 999,
) -> ScenarioSet:
    """Construct out-of-sample test scenarios using actual held-out test demand windows + supply/cost shocks."""
    rng = np.random.default_rng(seed)
    vals = test_df.values.astype(float)
    T, P = vals.shape
    prod_ids = list(test_df.columns)
    market_ids = sorted(dataset.demand_history["market_id"].unique().tolist())
    shares_df = prepare_market_shares(dataset.demand_history)
    shares_mat = shares_df.reindex(index=prod_ids, columns=market_ids).fillna(1.0 / len(market_ids)).values

    # Sample rolling horizon blocks from the held-out test period (or bootstrap if test < horizon)
    daily_list = []
    for _ in range(n_test_scenarios):
        if T > horizon:
            start = int(rng.integers(0, T - horizon + 1))
            block = vals[start : start + horizon] * rng.normal(1.0, 0.05, size=(horizon, P))
        else:
            idx = rng.integers(0, T, size=horizon)
            block = vals[idx] * rng.normal(1.0, 0.08, size=(horizon, P))
        daily_list.append(np.maximum(0.0, block))
    daily = np.stack(daily_list, axis=0)
    tot_p = np.sum(daily, axis=1)
    market_noise = rng.normal(1.0, 0.04, size=(n_test_scenarios, P, len(market_ids)))
    demand_spm = np.maximum(0.0, tot_p[:, :, None] * shares_mat[None, :, :] * market_noise)

    rel = dataset.suppliers["reliability_prob"].values.astype(float)
    u_sup = rng.random(size=(n_test_scenarios, len(dataset.suppliers)))
    disrupted_cap = rng.uniform(0.25, 0.65, size=(n_test_scenarios, len(dataset.suppliers)))
    supplier_avail = np.where(u_sup <= rel[None, :], 1.0, disrupted_cap)

    t_shock = rng.random(size=n_test_scenarios) < 0.12
    transport_mult = np.where(t_shock, rng.uniform(1.18, 1.48, size=n_test_scenarios), 1.0)
    price_mult = np.clip(rng.normal(1.0, 0.06, size=(n_test_scenarios, P)), 0.80, 1.35)

    return ScenarioSet(
        method_name="held_out_test",
        demand_scenarios=demand_spm,
        supplier_availability=supplier_avail,
        transport_cost_multipliers=transport_mult,
        purchase_price_multipliers=price_mult,
        probabilities=np.full(n_test_scenarios, 1.0 / n_test_scenarios),
        daily_demand_scenarios=daily,
    )


def run_all_experiments(cfg: SystemConfig | None = None) -> Dict[str, pd.DataFrame]:
    """Execute Experiments A-G and save all tables, figures, and metadata."""
    t_start = time.perf_counter()
    cfg = cfg or load_config()
    setup_logging(cfg.log_level)
    cfg.paths.ensure_dirs()

    logger.info("Loading enterprise dataset...")
    dataset = load_enterprise_dataset(cfg)
    wide_demand = prepare_demand_series(dataset.demand_history)
    split = split_time_series(wide_demand, cfg.forecasting.train_ratio, cfg.forecasting.val_ratio)
    train_val = pd.concat([split.train, split.val])

    horizon = min(cfg.forecasting.forecast_horizon, len(split.test))
    y_test_horizon = split.test.iloc[:horizon].values

    # ------------------------------------------------------------------
    # Experiment A: Forecasting Comparison
    # ------------------------------------------------------------------
    logger.info("Running Experiment A: Forecasting Model Comparison...")
    forecasters = [
        SeasonalNaiveForecaster(),
        MovingAverageForecaster(),
        ExponentialSmoothingForecaster(),
        ARIMAForecaster(),
        RandomForestForecaster(seed=cfg.seed),
        GradientBoostingForecaster(seed=cfg.seed),
        XGBoostForecaster(seed=cfg.seed),
        LSTMForecaster(context_length=cfg.forecasting.context_length, epochs=cfg.forecasting.dl_epochs, seed=cfg.seed),
        GRUForecaster(context_length=cfg.forecasting.context_length, epochs=cfg.forecasting.dl_epochs, seed=cfg.seed),
        TransformerForecaster(context_length=cfg.forecasting.context_length, epochs=cfg.forecasting.dl_epochs, seed=cfg.seed),
        QuantileGRUForecaster(context_length=cfg.forecasting.context_length, epochs=cfg.forecasting.dl_epochs, seed=cfg.seed),
        DeepEnsembleForecaster(n_members=cfg.forecasting.ensemble_size, context_length=cfg.forecasting.context_length, epochs=25, seed=cfg.seed),
    ]

    fc_results = {}
    fc_rows = []
    for model in forecasters:
        res = model.fit_predict(train_val, horizon=horizon)
        fc_results[res.model_name] = res
        fc_rows.append(compute_forecast_metrics(y_test_horizon, res))
    exp_a_df = pd.DataFrame(fc_rows).sort_values("rmse").reset_index(drop=True)
    exp_a_df.to_csv(cfg.paths.tables_dir / "exp_a_forecasting_comparison.csv", index=False)

    # Pick best DL forecast (or DeepEnsemble/GRU) and ARIMA baseline
    dl_fc = fc_results["DeepEnsemble"]
    stat_fc = fc_results["ARIMA"]

    # ------------------------------------------------------------------
    # Experiment C: Scenario Generation Comparison
    # ------------------------------------------------------------------
    logger.info("Running Experiment C: Scenario Generation Comparison...")
    mc = MonteCarloEngine(seed=cfg.seed)
    n_scen = cfg.scenarios.default_n_scenarios
    scen_sets = {}
    scen_rows = []
    for method in ["independent", "correlated", "copula", "bootstrap", "cvae"]:
        ss = mc.generate(dataset, train_val, dl_fc, method=method, n_scenarios=n_scen)  # type: ignore[arg-type]
        scen_sets[method] = ss
        scen_rows.append(evaluate_scenario_quality(ss, split.test.values))
    exp_c_df = pd.DataFrame(scen_rows)
    exp_c_df.to_csv(cfg.paths.tables_dir / "exp_c_scenario_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment B: Optimization Comparison (Out-of-Sample Evaluation)
    # ------------------------------------------------------------------
    logger.info("Running Experiment B: Optimization Mode Comparison...")
    prob = extract_problem_data(dataset, cfg.enterprise)
    train_scens = scen_sets["correlated"]
    test_scens = build_held_out_test_scenarios(dataset, split.test, horizon=horizon, n_test_scenarios=200, seed=cfg.seed + 500)

    det_dem_dl = point_forecast_to_market_demand(dataset, dl_fc.point_forecast, prob.product_ids, prob.market_ids)
    det_dem_stat = point_forecast_to_market_demand(dataset, stat_fc.point_forecast, prob.product_ids, prob.market_ids)

    solutions = {
        "Deterministic (ARIMA)": solve_deterministic(prob, det_dem_stat),
        "Deterministic (DL)": solve_deterministic(prob, det_dem_dl),
        "Stochastic_EV (ARIMA)": solve_stochastic_ev(prob, mc.generate(dataset, train_val, stat_fc, method="correlated", n_scenarios=n_scen)),
        "Stochastic_EV (DL)": solve_stochastic_ev(prob, train_scens),
        "CVaR_95 (DL)": solve_cvar_stochastic(prob, train_scens, alpha=cfg.optimization.cvar_alpha, risk_weight=cfg.optimization.cvar_lambda),
        "ChanceConstrained (eps=0.05)": solve_chance_constrained(prob, train_scens, epsilon=cfg.optimization.chance_epsilon),
        "Robust (Gamma=1.5)": solve_robust(prob, train_scens, gamma=cfg.optimization.robust_gamma),
        "DRO (rho=0.15)": solve_distributionally_robust(prob, train_scens, ambiguity_radius=cfg.optimization.dro_radius),
    }

    opt_rows = []
    for name, sol in solutions.items():
        sol.mode = name
        oos = evaluate_policy_out_of_sample(prob, sol, test_scens)
        opt_rows.append(summarize_optimization_comparison(sol, oos))
    exp_b_df = pd.DataFrame(opt_rows)
    exp_b_df.to_csv(cfg.paths.tables_dir / "exp_b_optimization_comparison.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment D: Risk Analysis & Sensitivity
    # ------------------------------------------------------------------
    logger.info("Running Experiment D: Risk Aversion & Budget Sensitivity...")
    exp_d_risk = run_risk_aversion_sweep(prob, train_scens, test_scens)
    exp_d_risk.to_csv(cfg.paths.tables_dir / "exp_d_risk_pareto.csv", index=False)

    exp_d_budget = run_budget_sensitivity(prob, train_scens, test_scens)
    exp_d_budget.to_csv(cfg.paths.tables_dir / "exp_d_budget_sensitivity.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment E: Distribution Shift & Stress Testing
    # ------------------------------------------------------------------
    logger.info("Running Experiment E: Stress Testing & Distribution Shift...")
    stress_policies = {
        k: solutions[k]
        for k in ["Deterministic (DL)", "Stochastic_EV (DL)", "CVaR_95 (DL)", "Robust (Gamma=1.5)", "DRO (rho=0.15)"]
    }
    exp_e_df = run_stress_tests(prob, stress_policies, test_scens, seed=cfg.seed)
    exp_e_df.to_csv(cfg.paths.tables_dir / "exp_e_stress_testing.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment F: Computational Scalability (Scenario Count Sweep)
    # ------------------------------------------------------------------
    logger.info("Running Experiment F: Computational Scalability...")
    scale_rows = []
    for s_cnt in cfg.scenarios.benchmark_scenario_counts:
        ss = mc.generate(dataset, train_val, dl_fc, method="correlated", n_scenarios=s_cnt)
        sol_ev = solve_stochastic_ev(prob, ss)
        sol_cv = solve_cvar_stochastic(prob, ss, alpha=0.95, risk_weight=0.50)
        oos_cv = evaluate_policy_out_of_sample(prob, sol_cv, test_scens)
        scale_rows.append(
            {
                "n_scenarios": s_cnt,
                "scen_gen_time_sec": round(ss.generation_time_sec, 4),
                "ev_solve_time_sec": round(sol_ev.solve_time_sec, 4),
                "cvar_solve_time_sec": round(sol_cv.solve_time_sec, 4),
                "cvar_oos_expected_cost": round(oos_cv.expected_cost, 2),
                "cvar_oos_cvar_95": round(oos_cv.cvar_95, 2),
            }
        )
    exp_f_df = pd.DataFrame(scale_rows)
    exp_f_df.to_csv(cfg.paths.tables_dir / "exp_f_scalability.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment G: Ablation Study
    # ------------------------------------------------------------------
    logger.info("Running Experiment G: Ablation Study...")
    exp_g_df = run_ablation_study(dataset, prob, train_val, dl_fc, stat_fc, test_scens, n_scenarios=n_scen, seed=cfg.seed)
    exp_g_df.to_csv(cfg.paths.tables_dir / "exp_g_ablation.csv", index=False)

    # Save figures
    save_research_figures(
        figures_dir=cfg.paths.figures_dir,
        exp_a=exp_a_df,
        exp_b=exp_b_df,
        exp_d_risk=exp_d_risk,
        exp_e=exp_e_df,
        exp_f=exp_f_df,
    )

    meta = {
        "total_runtime_sec": round(time.perf_counter() - t_start, 2),
        "seed": cfg.seed,
        "horizon_days": horizon,
        "n_scenarios_default": n_scen,
        "n_test_scenarios": test_scens.n_scenarios,
    }
    with open(cfg.paths.experiment_results_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("All experiments completed in %.2f seconds.", meta["total_runtime_sec"])
    return {
        "exp_a_forecasting": exp_a_df,
        "exp_b_optimization": exp_b_df,
        "exp_c_scenarios": exp_c_df,
        "exp_d_risk": exp_d_risk,
        "exp_d_budget": exp_d_budget,
        "exp_e_stress": exp_e_df,
        "exp_f_scalability": exp_f_df,
        "exp_g_ablation": exp_g_df,
    }


if __name__ == "__main__":
    run_all_experiments()
