"""Page 8: Research Laboratory."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.state import init_session_state, load_saved_table
from src.experiments.run_experiments import run_all_experiments

st.set_page_config(page_title="Research Laboratory", layout="wide")
init_session_state()

st.header("8. Research Laboratory (Experiments A–G)")
cfg = st.session_state["cfg"]

if st.button("Run Complete Research Experiment Suite (Experiments A–G)"):
    with st.spinner("Running all 7 research experiments (this may take ~30–60s on CPU)..."):
        run_all_experiments(cfg)
    st.success("All research experiments completed and saved to reports/tables/.")

tabs = st.tabs([
    "Exp A: Forecasting",
    "Exp B: Optimization",
    "Exp C: Scenarios",
    "Exp D: Risk Pareto",
    "Exp E: Stress Testing",
    "Exp F: Scalability",
    "Exp G: Ablation",
])

filenames = [
    "exp_a_forecasting_comparison.csv",
    "exp_b_optimization_comparison.csv",
    "exp_c_scenario_comparison.csv",
    "exp_d_risk_pareto.csv",
    "exp_e_stress_testing.csv",
    "exp_f_scalability.csv",
    "exp_g_ablation.csv",
]

for tab, fname in zip(tabs, filenames):
    with tab:
        df = load_saved_table(cfg, fname)
        if df is not None:
            st.dataframe(df, use_container_width=True)
            st.download_button(f"Download {fname}", df.to_csv(index=False), file_name=fname, mime="text/csv")
        else:
            st.info(f"Table `{fname}` not yet generated. Click the button above to run experiments.")
