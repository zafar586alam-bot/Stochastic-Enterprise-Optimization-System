"""Page 1: Executive Overview."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.express as px
import streamlit as st

from app.components.state import init_session_state, load_saved_table

st.set_page_config(page_title="Executive Overview", layout="wide")
init_session_state()

st.header("1. Executive Overview")
cfg = st.session_state["cfg"]
ds = st.session_state["dataset"]

st.markdown(
    rf"""
**Business Scenario**: Multi-product ({len(ds.products)} products), multi-warehouse ({len(ds.warehouses)} warehouses),
multi-supplier ({len(ds.suppliers)} suppliers), multi-market ({ds.demand_history['market_id'].nunique()} markets)
supply chain operating under uncertain demand, supplier disruptions, and variable purchasing/transport costs.
**Planning Horizon**: {cfg.enterprise.horizon_days} days | **Budget**: \${cfg.enterprise.total_budget:,.0f} |
**Target Service Level**: {cfg.enterprise.service_level_target:.0%}
"""
)

solutions = st.session_state["solutions"]
exp_b = load_saved_table(cfg, "exp_b_optimization_comparison.csv")

if solutions:
    best_name = min(solutions, key=lambda k: solutions[k].expected_cost if solutions[k].is_feasible else float("inf"))
    sol = solutions[best_name]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Policy", best_name)
    c2.metric("Expected Total Cost", f"${sol.expected_cost:,.2f}")
    c3.metric("CVaR (95%)", f"${sol.cvar_95:,.2f}")
    c4.metric("Expected Service Level", f"{sol.expected_service_level:.2%}")
elif exp_b is not None and not exp_b.empty:
    cvar_row = exp_b[exp_b["policy"].str.contains("CVaR", na=False)].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Benchmark Policy", str(cvar_row["policy"]))
    c2.metric("OOS Expected Cost", f"${cvar_row['oos_expected_cost']:,.2f}")
    c3.metric("OOS CVaR (95%)", f"${cvar_row['oos_cvar_95']:,.2f}")
    c4.metric("OOS Fill Rate", f"{cvar_row['oos_fill_rate_pct']:.2f}%")
else:
    st.info("Run optimization on Page 5 or run `python -m src.experiments.run_experiments` to populate live KPIs.")

if exp_b is not None and not exp_b.empty:
    st.subheader("Out-of-Sample Optimization Benchmark")
    fig = px.bar(
        exp_b[exp_b["is_feasible"]],
        x="policy",
        y=["oos_expected_cost", "oos_cvar_95"],
        barmode="group",
        title="Out-of-Sample Expected Cost vs. Tail Risk (CVaR-95)",
    )
    st.plotly_chart(fig, use_container_width=True)
