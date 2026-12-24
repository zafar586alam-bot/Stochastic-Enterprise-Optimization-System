"""Page 6: Optimization Results."""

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
from src.evaluation.optimization_metrics import summarize_optimization_comparison

st.set_page_config(page_title="Optimization Results", layout="wide")
init_session_state()

st.header("6. Optimization Results & Resource Allocation")
solutions = st.session_state["solutions"]
oos_evals = st.session_state["oos_evals"]
prob = st.session_state.get("prob_data")

if not solutions or prob is None:
    st.info("Configure and solve optimization models on Page 5 first.")
    st.stop()

summary_df = pd.DataFrame([summarize_optimization_comparison(sol, oos_evals[name]) for name, sol in solutions.items()])
st.subheader("Policy Comparison (In-Sample & Out-of-Sample)")
st.dataframe(summary_df, use_container_width=True)

selected_policy = st.selectbox("Inspect Decision Details for Policy", list(solutions.keys()))
sol = solutions[selected_policy]

if not sol.is_feasible:
    st.error(f"Policy {selected_policy} is INFEASIBLE: {sol.constraint_violations}")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    sup_df = pd.DataFrame(
        {
            "supplier_id": prob.supplier_ids,
            "selected": sol.supplier_selected.astype(int),
            "total_procured_units": np.sum(sol.procurement_qty, axis=(1, 2)).round(1),
            "capacity": prob.supplier_capacity,
        }
    )
    st.subheader("Supplier Selection & Procurement")
    st.dataframe(sup_df, use_container_width=True)

with c2:
    ss_df = pd.DataFrame(sol.safety_stock.round(1), index=prob.product_ids, columns=prob.warehouse_ids)
    st.subheader("Recommended Safety Stock by Warehouse")
    st.dataframe(ss_df, use_container_width=True)

# Procurement allocation by product & warehouse
proc_pw = np.sum(sol.procurement_qty, axis=0)
proc_df = pd.DataFrame(proc_pw.round(1), index=prob.product_ids, columns=prob.warehouse_ids)
fig = px.imshow(proc_df, text_auto=True, title=f"Total Procurement Allocation (Product x Warehouse) — {selected_policy}")
st.plotly_chart(fig, use_container_width=True)
