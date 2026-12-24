"""Shared Streamlit components and session state helpers."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.config import SystemConfig, load_config
from src.data.load_data import EnterpriseDataset, load_enterprise_dataset
from src.data.preprocess import prepare_demand_series, split_time_series


@st.cache_resource
def get_config() -> SystemConfig:
    return load_config()


@st.cache_data
def get_dataset(_cfg: SystemConfig, force_regenerate: bool = False) -> EnterpriseDataset:
    return load_enterprise_dataset(_cfg, force_regenerate=force_regenerate)


def init_session_state() -> None:
    """Initialize shared session state keys."""
    cfg = get_config()
    if "cfg" not in st.session_state:
        st.session_state["cfg"] = cfg
    if "dataset" not in st.session_state:
        st.session_state["dataset"] = get_dataset(cfg)
    if "wide_demand" not in st.session_state:
        st.session_state["wide_demand"] = prepare_demand_series(st.session_state["dataset"].demand_history)
    if "split" not in st.session_state:
        st.session_state["split"] = split_time_series(
            st.session_state["wide_demand"],
            cfg.forecasting.train_ratio,
            cfg.forecasting.val_ratio,
        )
    if "forecasts" not in st.session_state:
        st.session_state["forecasts"] = {}
    if "active_forecast_name" not in st.session_state:
        st.session_state["active_forecast_name"] = None
    if "scenarios" not in st.session_state:
        st.session_state["scenarios"] = None
    if "solutions" not in st.session_state:
        st.session_state["solutions"] = {}
    if "oos_evals" not in st.session_state:
        st.session_state["oos_evals"] = {}


def load_saved_table(cfg: SystemConfig, filename: str) -> pd.DataFrame | None:
    """Load a pre-computed experiment CSV table if available."""
    path = cfg.paths.tables_dir / filename
    if path.exists():
        return pd.read_csv(path)
    return None
