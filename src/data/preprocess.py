"""Preprocessing and chronological train/validation/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd


@dataclass
class ChronologicalSplit:
    """Chronological train/validation/test split of multivariate demand series."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def prepare_demand_series(demand_history: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily demand by date and product_id into a wide DataFrame.

    Args:
        demand_history: Long-format DataFrame with columns ['date', 'product_id', 'demand'].

    Returns:
        Wide DataFrame indexed by sorted DatetimeIndex with one column per product_id.
    """
    df = demand_history.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["demand"] = df["demand"].clip(lower=0).ffill().fillna(0.0)
    wide = (
        df.groupby(["date", "product_id"])["demand"]
        .sum()
        .unstack("product_id")
        .sort_index()
        .fillna(0.0)
    )
    return wide


def prepare_market_shares(demand_history: pd.DataFrame) -> pd.DataFrame:
    """Compute empirical demand share per (product_id, market_id)."""
    grouped = demand_history.groupby(["product_id", "market_id"])["demand"].sum().unstack("market_id").fillna(0.0)
    row_sums = grouped.sum(axis=1).replace(0.0, 1.0)
    return grouped.div(row_sums, axis=0)


def split_time_series(
    wide_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> ChronologicalSplit:
    """Split a time-indexed DataFrame chronologically without data leakage."""
    n = len(wide_df)
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))
    val_end = min(val_end, n - 1) if n > 2 else n

    return ChronologicalSplit(
        train=wide_df.iloc[:train_end].copy(),
        val=wide_df.iloc[train_end:val_end].copy(),
        test=wide_df.iloc[val_end:].copy(),
    )


def get_covariates_daily(demand_history: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return daily aggregated exogenous covariates (promo_flag, macro_index) alongside wide demand."""
    df = demand_history.copy()
    df["date"] = pd.to_datetime(df["date"])
    wide = prepare_demand_series(df)
    covs = (
        df.groupby("date")
        .agg(
            promo_flag=("promo_flag", "max") if "promo_flag" in df.columns else ("demand", lambda s: 0),
            macro_index=("macro_index", "mean") if "macro_index" in df.columns else ("demand", lambda s: 100.0),
        )
        .sort_index()
        .reindex(wide.index)
        .ffill()
        .bfill()
    )
    return wide, covs
