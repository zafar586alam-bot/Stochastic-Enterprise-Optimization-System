"""Page 3: Demand Forecasting."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.state import init_session_state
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
    SeasonalNaiveForecaster,
)

st.set_page_config(page_title="Demand Forecasting", layout="wide")
init_session_state()

st.header("3. Demand Forecasting & Uncertainty Estimation")
cfg = st.session_state["cfg"]
split = st.session_state["split"]
train_val = pd.concat([split.train, split.val])
horizon = min(cfg.forecasting.forecast_horizon, len(split.test))

model_choices = [
    "SeasonalNaive",
    "ExponentialSmoothing",
    "ARIMA",
    "RandomForest",
    "GradientBoosting",
    "XGBoost",
    "LSTM",
    "GRU",
    "Transformer",
    "QuantileGRU",
    "DeepEnsemble",
]
selected = st.multiselect("Select Forecasting Models to Train & Compare", model_choices, default=["ARIMA", "XGBoost", "GRU", "DeepEnsemble"])

if st.button("Run Selected Forecasters"):
    factories = {
        "SeasonalNaive": lambda: SeasonalNaiveForecaster(),
        "ExponentialSmoothing": lambda: ExponentialSmoothingForecaster(),
        "ARIMA": lambda: ARIMAForecaster(),
        "RandomForest": lambda: RandomForestForecaster(seed=cfg.seed),
        "GradientBoosting": lambda: GradientBoostingForecaster(seed=cfg.seed),
        "XGBoost": lambda: XGBoostForecaster(seed=cfg.seed),
        "LSTM": lambda: LSTMForecaster(context_length=cfg.forecasting.context_length, epochs=25, seed=cfg.seed),
        "GRU": lambda: GRUForecaster(context_length=cfg.forecasting.context_length, epochs=25, seed=cfg.seed),
        "Transformer": lambda: TransformerForecaster(context_length=cfg.forecasting.context_length, epochs=25, seed=cfg.seed),
        "QuantileGRU": lambda: QuantileGRUForecaster(context_length=cfg.forecasting.context_length, epochs=25, seed=cfg.seed),
        "DeepEnsemble": lambda: DeepEnsembleForecaster(n_members=3, context_length=cfg.forecasting.context_length, epochs=20, seed=cfg.seed),
    }
    with st.spinner("Training forecasting models..."):
        for name in selected:
            res = factories[name]() .fit_predict(train_val, horizon=horizon)
            st.session_state["forecasts"][name] = res
            st.session_state["active_forecast_name"] = name
    st.success(f"Completed {len(selected)} forecasting models.")

forecasts = st.session_state["forecasts"]
if forecasts:
    y_true = split.test.iloc[:horizon].values
    metrics_df = pd.DataFrame([compute_forecast_metrics(y_true, res) for res in forecasts.values()]).sort_values("rmse")
    st.subheader("Forecast Accuracy & Probabilistic Calibration")
    st.dataframe(metrics_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        active_model = st.selectbox("Inspect Model Forecast", list(forecasts.keys()))
        st.session_state["active_forecast_name"] = active_model
    with c2:
        prod_idx = st.selectbox("Inspect Product", range(train_val.shape[1]), format_func=lambda i: str(train_val.columns[i]))

    res = forecasts[active_model]
    fc_dates = split.test.index[:horizon]
    hist_tail = train_val.iloc[-45:, prod_idx]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_tail.index, y=hist_tail.values, name="History", line=dict(color="#64748b")))
    fig.add_trace(go.Scatter(x=fc_dates, y=y_true[:, prod_idx], name="Actual (Test)", line=dict(color="#0f172a", dash="dot")))
    fig.add_trace(go.Scatter(x=fc_dates, y=res.point_forecast[:, prod_idx], name="Point Forecast", line=dict(color="#2563eb")))
    fig.add_trace(
        go.Scatter(
            x=list(fc_dates) + list(fc_dates[::-1]),
            y=list(res.upper_bound[:, prod_idx]) + list(res.lower_bound[::-1, prod_idx]),
            fill="toself",
            fillcolor="rgba(37,99,235,0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="90% Prediction Interval",
        )
    )
    fig.update_layout(title=f"{active_model} Forecast for {train_val.columns[prod_idx]}", xaxis_title="Date", yaxis_title="Demand")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Select models above and click 'Run Selected Forecasters' to generate forecasts.")
