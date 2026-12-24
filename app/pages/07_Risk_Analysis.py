"""Page 7: Risk Analysis."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components.state import init_session_state, load_saved_table

st.set_page_config(page_title="Risk Analysis", layout="wide")
init_session_state()

st.header("7. Financial & Operational Risk Analysis")
cfg = st.session_state["cfg"]
oos_evals = st.session_state["oos_evals"]

if oos_evals:
    selected = st.selectbox("Select Policy for Cost Distribution", list(oos_evals.keys()))
    ev = oos_evals[selected]

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=ev.scenario_costs, nbinsx=30, name="Out-of-Sample Cost"))
    fig.add_vline(x=ev.expected_cost, line_dash="solid", line_color="blue", annotation_text=f"Mean: ${ev.expected_cost:,.0f}")
    fig.add_vline(x=ev.var_95, line_dash="dash", line_color="orange", annotation_text=f"VaR-95: ${ev.var_95:,.0f}")
    fig.add_vline(x=ev.cvar_95, line_dash="dot", line_color="red", annotation_text=f"CVaR-95: ${ev.cvar_95:,.0f}")
    fig.update_layout(title=f"Out-of-Sample Cost Distribution ({selected})", xaxis_title="Total Cost ($)", yaxis_title="Frequency")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Solve optimization models on Page 5 to view live scenario cost distributions.")

pareto_df = load_saved_table(cfg, "exp_d_risk_pareto.csv")
stress_df = load_saved_table(cfg, "exp_e_stress_testing.csv")

if pareto_df is not None:
    st.subheader("Cost vs. Tail-Risk (CVaR-95) Pareto Frontier")
    fig_p = px.line(pareto_df, x="oos_expected_cost", y="oos_cvar_95", text="cvar_lambda", markers=True)
    fig_p.update_traces(textposition="top right")
    st.plotly_chart(fig_p, use_container_width=True)

if stress_df is not None:
    st.subheader("Stress-Test Results Across Adverse Regimes")
    st.dataframe(stress_df, use_container_width=True)
