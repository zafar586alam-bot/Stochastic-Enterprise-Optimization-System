"""Page 5: Optimization Configuration."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from app.components.state import init_session_state
from src.experiments.run_experiments import build_held_out_test_scenarios
from src.forecasting.statistical_models import SeasonalNaiveForecaster
from src.optimization.chance_constraints import solve_chance_constrained
from src.optimization.cvar import solve_cvar_stochastic
from src.optimization.deterministic import solve_deterministic
from src.optimization.distributionally_robust import solve_distributionally_robust
from src.optimization.problem_data import extract_problem_data, point_forecast_to_market_demand
from src.optimization.robust import solve_robust
from src.optimization.stochastic import solve_stochastic_ev
from src.scenarios.monte_carlo import MonteCarloEngine
from src.simulation.enterprise_simulator import evaluate_policy_out_of_sample

st.set_page_config(page_title="Optimization Configuration", layout="wide")
init_session_state()

st.header("5. Optimization Configuration & Execution")
cfg = st.session_state["cfg"]
ds = st.session_state["dataset"]
split = st.session_state["split"]
train_val = pd.concat([split.train, split.val])

c1, c2, c3 = st.columns(3)
with c1:
    budget = st.number_input("Total Budget ($)", min_value=50000.0, max_value=1000000.0, value=float(cfg.enterprise.total_budget), step=5000.0)
    sl_target = st.slider("Service-Level Target", min_value=0.80, max_value=0.99, value=float(cfg.enterprise.service_level_target), step=0.01)
with c2:
    cvar_alpha = st.slider("CVaR Confidence Level (alpha)", min_value=0.80, max_value=0.99, value=float(cfg.optimization.cvar_alpha), step=0.01)
    cvar_lambda = st.slider("CVaR Risk Weight (lambda)", min_value=0.0, max_value=1.0, value=float(cfg.optimization.cvar_lambda), step=0.05)
with c3:
    cc_eps = st.slider("Chance-Constraint Violation Prob (epsilon)", min_value=0.01, max_value=0.25, value=float(cfg.optimization.chance_epsilon), step=0.01)
    rob_gamma = st.slider("Robust Uncertainty Budget (Gamma)", min_value=0.5, max_value=3.0, value=float(cfg.optimization.robust_gamma), step=0.1)

modes = st.multiselect(
    "Select Optimization Modes to Solve",
    ["Deterministic", "Stochastic_EV", "CVaR", "ChanceConstrained", "Robust", "DRO"],
    default=["Deterministic", "Stochastic_EV", "CVaR", "Robust"],
)

if st.button("Solve Enterprise Optimization Models"):
    cfg.enterprise.total_budget = budget
    cfg.enterprise.service_level_target = sl_target
    prob = extract_problem_data(ds, cfg.enterprise)

    fc_dict = st.session_state["forecasts"]
    active_name = st.session_state["active_forecast_name"]
    horizon = min(cfg.forecasting.forecast_horizon, len(split.test))
    if active_name and active_name in fc_dict:
        fc = fc_dict[active_name]
    else:
        fc = SeasonalNaiveForecaster().fit_predict(train_val, horizon=horizon)

    scens = st.session_state["scenarios"]
    if scens is None:
        scens = MonteCarloEngine(seed=cfg.seed).generate(ds, train_val, fc, method="correlated", n_scenarios=100)
        st.session_state["scenarios"] = scens

    test_scens = build_held_out_test_scenarios(ds, split.test, horizon=horizon, n_test_scenarios=150, seed=cfg.seed + 500)
    det_dem = point_forecast_to_market_demand(ds, fc.point_forecast, prob.product_ids, prob.market_ids)

    sols = {}
    oos_map = {}
    with st.spinner("Solving MILP optimization models with HiGHS..."):
        for m in modes:
            if m == "Deterministic":
                s = solve_deterministic(prob, det_dem)
            elif m == "Stochastic_EV":
                s = solve_stochastic_ev(prob, scens)
            elif m == "CVaR":
                s = solve_cvar_stochastic(prob, scens, alpha=cvar_alpha, risk_weight=cvar_lambda)
            elif m == "ChanceConstrained":
                s = solve_chance_constrained(prob, scens, epsilon=cc_eps)
            elif m == "Robust":
                s = solve_robust(prob, scens, gamma=rob_gamma)
            elif m == "DRO":
                s = solve_distributionally_robust(prob, scens, ambiguity_radius=cfg.optimization.dro_radius)
            else:
                continue
            sols[s.mode] = s
            oos_map[s.mode] = evaluate_policy_out_of_sample(prob, s, test_scens)

    st.session_state["solutions"] = sols
    st.session_state["oos_evals"] = oos_map
    st.session_state["prob_data"] = prob
    st.success(f"Solved {len(sols)} optimization models.")
