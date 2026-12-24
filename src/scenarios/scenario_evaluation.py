"""Scenario quality evaluation against realized or historical demand."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats

from src.scenarios.base import ScenarioSet


def evaluate_scenario_quality(
    scenario_set: ScenarioSet,
    reference_daily: np.ndarray,
) -> Dict[str, float]:
    """Evaluate generated daily demand scenarios against a reference (T, P) series.

    Measures mean/std preservation, cross-product correlation preservation,
    KS distributional similarity, and 95th-percentile tail representation.
    """
    if scenario_set.daily_demand_scenarios is None:
        raise ValueError("daily_demand_scenarios is required for scenario evaluation.")

    gen = scenario_set.daily_demand_scenarios  # (S, H, P)
    gen_flat = gen.reshape(-1, gen.shape[-1])  # (S*H, P)
    ref = np.asarray(reference_daily, dtype=float)

    mean_rel_err = float(
        np.mean(np.abs(np.mean(gen_flat, axis=0) - np.mean(ref, axis=0)) / np.maximum(np.mean(ref, axis=0), 1e-3))
    )
    std_ratio = float(
        np.mean(np.std(gen_flat, axis=0) / np.maximum(np.std(ref, axis=0), 1e-3))
    )

    corr_gen = np.nan_to_num(np.corrcoef(gen_flat, rowvar=False), nan=0.0)
    corr_ref = np.nan_to_num(np.corrcoef(ref, rowvar=False), nan=0.0)
    corr_frobenius_err = float(np.linalg.norm(corr_gen - corr_ref, ord="fro"))

    ks_stats = [
        stats.ks_2samp(ref[:, p], gen_flat[:, p]).statistic
        for p in range(ref.shape[1])
    ]
    mean_ks = float(np.mean(ks_stats))

    ref_q95 = np.quantile(ref, 0.95, axis=0)
    gen_q95 = np.quantile(gen_flat, 0.95, axis=0)
    tail_q95_ratio = float(np.mean(gen_q95 / np.maximum(ref_q95, 1e-3)))

    return {
        "method": scenario_set.method_name,
        "n_scenarios": scenario_set.n_scenarios,
        "mean_rel_error": round(mean_rel_err, 4),
        "std_ratio": round(std_ratio, 4),
        "corr_frobenius_error": round(corr_frobenius_err, 4),
        "mean_ks_statistic": round(mean_ks, 4),
        "tail_q95_ratio": round(tail_q95_ratio, 4),
        "generation_time_sec": round(scenario_set.generation_time_sec, 4),
    }
