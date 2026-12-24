"""Page 4: Scenario Simulation."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from app.components.state import init_session_state
from src.forecasting.statistical_models import SeasonalNaiveForecaster
from src.scenarios.monte_carlo import MonteCarloEngine
from src.scenarios.scenario_evaluation import evaluate_scenario_quality

st.set_page_config(page_title="Scenario Simulation", layout="wide")
init_session_state()

st.header("4. Monte Carlo & Deep Learning Scenario Simulation")
cfg = st.session_state["cfg"]
ds = st.session_state["dataset"]
split = st.session_state["split"]
train_val = pd.concat([split.train, split.val])

c1, c2, c3 = st.columns(3)
with c1:
    method = st.selectbox("Scenario Method", ["correlated", "independent", "copula", "bootstrap", "cvae"])
    n_scen = st.slider("Number of Scenarios", min_value=25, max_value=500, value=150, step=25)
with c2:
    vol_scale = st.slider("Demand Volatility Multiplier", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
    disrupt_prob = st.slider("Supplier Disruption Probability", min_value=0.0, max_value=0.5, value=0.10, step=0.02)
with c3:
    trans_shock = st.slider("Transport Shock Probability", min_value=0.0, max_value=0.5, value=0.12, step=0.02)
    price_vol = st.slider("Purchase Price Volatility", min_value=0.0, max_value=0.25, value=0.06, step=0.01)

if st.button("Generate Scenarios"):
    fc_dict = st.session_state["forecasts"]
    active_name = st.session_state["active_forecast_name"]
    if active_name and active_name in fc_dict:
        fc = fc_dict[active_name]
    else:
        fc = SeasonalNaiveForecaster().fit_predict(train_val, horizon=min(cfg.forecasting.forecast_horizon, len(split.test)))
        st.info("No trained forecast selected; using SeasonalNaive baseline for scenario center.")

    with st.spinner(f"Generating {n_scen} scenarios using {method}..."):
        mc = MonteCarloEngine(seed=cfg.seed)
        scens = mc.generate(
            ds,
            train_val,
            fc,
            method=method,  # type: ignore[arg-type]
            n_scenarios=n_scen,
            disruption_prob_override=disrupt_prob,
            volatility_scale=vol_scale,
            transport_shock_prob=trans_shock,
            price_volatility=price_vol,
        )
        st.session_state["scenarios"] = scens
    st.success(f"Generated {n_scen} scenarios in {scens.generation_time_sec:.3f}s.")

scens = st.session_state["scenarios"]
if scens is not None:
    qual = evaluate_scenario_quality(scens, split.test.values)
    st.subheader("Scenario Quality Diagnostics")
    st.json(qual)

    tot_dem = np.sum(scens.demand_scenarios, axis=(1, 2))
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(tot_dem, nbins=30, title="Total Horizon Demand Distribution Across Scenarios", labels={"value": "Total Demand (Units)"})
        st.plotly_chart(fig_hist, use_container_width=True)
    with c2:
        prod_dem = np.sum(scens.demand_scenarios, axis=2)
        corr_df = pd.DataFrame(np.corrcoef(prod_dem, rowvar=False), index=train_val.columns, columns=train_val.columns)
        fig_corr = px.imshow(corr_df, text_auto=".2f", title="Cross-Product Demand Correlation in Scenarios")
        st.plotly_chart(fig_corr, use_container_width=True)
