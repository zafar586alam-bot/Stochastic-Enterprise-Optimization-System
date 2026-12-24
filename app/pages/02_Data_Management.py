"""Page 2: Data Management."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.express as px
import streamlit as st

from app.components.state import get_dataset, init_session_state
from src.data.load_data import load_custom_demand_csv
from src.data.preprocess import prepare_demand_series, split_time_series

st.set_page_config(page_title="Data Management", layout="wide")
init_session_state()

st.header("2. Data Management & Quality Inspection")
cfg = st.session_state["cfg"]

col1, col2 = st.columns([1, 2])
with col1:
    if st.button("Regenerate Synthetic Enterprise Dataset"):
        st.cache_data.clear()
        ds = get_dataset(cfg, force_regenerate=True)
        st.session_state["dataset"] = ds
        st.session_state["wide_demand"] = prepare_demand_series(ds.demand_history)
        st.session_state["split"] = split_time_series(
            st.session_state["wide_demand"], cfg.forecasting.train_ratio, cfg.forecasting.val_ratio
        )
        st.success("Regenerated synthetic dataset.")

with col2:
    uploaded = st.file_uploader("Upload Custom Demand CSV (date, product_id, demand)", type=["csv"])
    if uploaded is not None:
        tmp_path = cfg.paths.raw_data_dir / uploaded.name
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_bytes(uploaded.getvalue())
        custom_df = load_custom_demand_csv(tmp_path)
        st.session_state["wide_demand"] = prepare_demand_series(custom_df)
        st.session_state["split"] = split_time_series(
            st.session_state["wide_demand"], cfg.forecasting.train_ratio, cfg.forecasting.val_ratio
        )
        st.success(f"Loaded custom demand series from {uploaded.name} ({len(custom_df)} rows).")

ds = st.session_state["dataset"]
qr = ds.quality_report
c1, c2, c3, c4 = st.columns(4)
c1.metric("Data Origin", ds.data_origin)
c2.metric("Valid Schema", "Yes" if qr.is_valid else "No")
c3.metric("Missing Values", qr.n_missing_values)
c4.metric("Date Range", qr.date_range)

wide = st.session_state["wide_demand"]
fig = px.line(wide, title="Historical Daily Demand by Product")
st.plotly_chart(fig, use_container_width=True)

tab1, tab2, tab3 = st.tabs(["Products", "Warehouses", "Suppliers"])
with tab1:
    st.dataframe(ds.products, use_container_width=True)
with tab2:
    st.dataframe(ds.warehouses, use_container_width=True)
with tab3:
    st.dataframe(ds.suppliers, use_container_width=True)
