"""Main entry point for the Stochastic Enterprise Decision & Resource Optimization Dashboard."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.state import init_session_state

st.set_page_config(
    page_title="Stochastic Enterprise Optimization",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

st.title("Stochastic Enterprise Decision & Resource Optimization System")
st.caption("Probabilistic Forecasting | Deep Learning | Monte Carlo Simulation | Stochastic & Risk-Aware Optimization")

st.markdown(
    """
Welcome to the **Enterprise Decision & Resource Optimization Platform**.
Use the sidebar to navigate across the 9 analytical modules:

1. **Executive Overview** — High-level KPIs, business scenario, and optimization status.
2. **Data Management** — Inspect synthetic or uploaded CSV datasets, data quality, and capacity tables.
3. **Demand Forecasting** — Compare Classical, ML, Deep Learning (LSTM/GRU/Transformer), and Probabilistic models.
4. **Scenario Simulation** — Generate Monte Carlo, Bootstrap, Copula, and CVAE uncertainty scenarios.
5. **Optimization Configuration** — Configure budget, capacities, service-level targets, and risk parameters.
6. **Optimization Results** — Inspect procurement, supplier selection, warehouse allocation, and safety stock.
7. **Risk Analysis** — Analyze cost distributions, CVaR tail risk, Pareto frontiers, and stress tests.
8. **Research Laboratory** — Explore benchmark experiments (A–G), ablations, and computational scalability.
9. **Executive Recommendations** — Actionable, model-derived business insights and downloadable CSV reports.
"""
)

with st.sidebar:
    st.success("System Initialized (Open-Source HiGHS + PyTorch)")
    ds = st.session_state["dataset"]
    st.metric("Products", len(ds.products))
    st.metric("Warehouses", len(ds.warehouses))
    st.metric("Suppliers", len(ds.suppliers))
    st.metric("Demand History Rows", len(ds.demand_history))
