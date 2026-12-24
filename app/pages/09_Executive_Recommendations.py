"""Page 9: Executive Recommendations."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from app.components.state import init_session_state, load_saved_table

st.set_page_config(page_title="Executive Recommendations", layout="wide")
init_session_state()

st.header("9. Evidence-Based Executive Recommendations")
cfg = st.session_state["cfg"]
solutions = st.session_state["solutions"]
oos_evals = st.session_state["oos_evals"]
prob = st.session_state.get("prob_data")

if solutions and oos_evals and prob is not None:
    feasible_keys = [k for k, s in solutions.items() if s.is_feasible]
    if feasible_keys:
        best_cost_key = min(feasible_keys, key=lambda k: oos_evals[k].expected_cost)
        best_risk_key = min(feasible_keys, key=lambda k: oos_evals[k].cvar_95)
        sol_r = solutions[best_risk_key]
        ev_r = oos_evals[best_risk_key]

        selected_sups = [prob.supplier_ids[i] for i, v in enumerate(sol_r.supplier_selected) if v > 0.5]
        ss_by_prod = pd.Series(np.sum(sol_r.safety_stock, axis=1), index=prob.product_ids)
        top_ss_prod = str(ss_by_prod.idxmax())
        wh_alloc = pd.Series(np.sum(sol_r.procurement_qty, axis=(0, 1)), index=prob.warehouse_ids)
        top_wh = str(wh_alloc.idxmax())

        st.subheader("Live Decision Recommendations (Derived from Active Optimization Outputs)")
        st.markdown(
            rf"""
- **Lowest Expected Cost Policy**: `{best_cost_key}` achieves an out-of-sample expected cost of **\${oos_evals[best_cost_key].expected_cost:,.2f}** (Fill Rate: **{oos_evals[best_cost_key].mean_fill_rate:.2%}**).
- **Lowest Tail-Risk Policy**: `{best_risk_key}` achieves the lowest CVaR-95 of **\${ev_r.cvar_95:,.2f}** (Worst-case: **\${ev_r.worst_case_cost:,.2f}**).
- **Prioritized Suppliers**: Activate **{', '.join(selected_sups)}** based on joint cost-reliability optimization.
- **Safety Stock Priority**: Allocate the largest safety-stock buffer to **{top_ss_prod}** (**{ss_by_prod[top_ss_prod]:.1f} units** total across warehouses).
- **Primary Warehouse Hub**: Route the largest procurement volume through **{top_wh}** (**{wh_alloc[top_wh]:.1f} units**).
- **Emergency Reserve**: Maintain capacity for an average of **{ev_r.mean_emergency_units:.1f} emergency units** during demand spikes/disruptions.
"""
        )

        rec_df = pd.DataFrame(
            {
                "product_id": prob.product_ids,
                "recommended_safety_stock": np.sum(sol_r.safety_stock, axis=1).round(2),
                "total_procured_units": np.sum(sol_r.procurement_qty, axis=(0, 2)).round(2),
            }
        )
        st.download_button(
            "Download Actionable Procurement & Safety Stock Plan (CSV)",
            rec_df.to_csv(index=False),
            file_name="executive_procurement_plan.csv",
            mime="text/csv",
        )
else:
    exp_b = load_saved_table(cfg, "exp_b_optimization_comparison.csv")
    if exp_b is not None and not exp_b.empty:
        st.subheader("Recommendations from Benchmark Experiments")
        best_ev = exp_b.loc[exp_b["oos_expected_cost"].idxmin()]
        best_cvar = exp_b.loc[exp_b["oos_cvar_95"].idxmin()]
        st.markdown(
            rf"""
- **Cost-Optimal Policy**: `{best_ev['policy']}` with OOS expected cost **\${best_ev['oos_expected_cost']:,.2f}** and fill rate **{best_ev['oos_fill_rate_pct']:.2f}%**.
- **Risk-Optimal Policy**: `{best_cvar['policy']}` with OOS CVaR-95 **\${best_cvar['oos_cvar_95']:,.2f}** and fill rate **{best_cvar['oos_fill_rate_pct']:.2f}%**.
"""
        )
        st.download_button(
            "Download Benchmark Comparison Report (CSV)",
            exp_b.to_csv(index=False),
            file_name="benchmark_recommendations.csv",
            mime="text/csv",
        )
    else:
        st.info("Run optimization on Page 5 or experiments on Page 8 to generate evidence-based recommendations.")
