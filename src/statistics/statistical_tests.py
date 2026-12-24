"""Statistical hypothesis tests for forecasting and optimization comparisons."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats


def diebold_mariano_test(errors_a: np.ndarray, errors_b: np.ndarray, h: int = 1) -> Dict[str, float]:
    """Two-sided Diebold-Mariano test comparing squared forecast errors of model A vs model B.

    Negative DM statistic means Model A has lower squared error than Model B.
    """
    e_a = np.asarray(errors_a, dtype=float)
    e_b = np.asarray(errors_b, dtype=float)
    d = e_a ** 2 - e_b ** 2
    n = len(d)
    if n < 5:
        return {"dm_stat": 0.0, "p_value": 1.0}
    mean_d = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    if var_d <= 1e-12:
        return {"dm_stat": 0.0, "p_value": 1.0}
    dm_stat = mean_d / np.sqrt(var_d / n)
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_stat), df=n - 1)))
    return {"dm_stat": float(dm_stat), "p_value": p_val}


def paired_wilcoxon_test(sample_a: np.ndarray, sample_b: np.ndarray) -> Dict[str, float]:
    """Non-parametric paired Wilcoxon signed-rank test on out-of-sample costs or errors."""
    a = np.asarray(sample_a, dtype=float)
    b = np.asarray(sample_b, dtype=float)
    diff = a - b
    if np.allclose(diff, 0.0):
        return {"statistic": 0.0, "p_value": 1.0}
    stat, p_val = stats.wilcoxon(a, b)
    return {"statistic": float(stat), "p_value": float(p_val)}


def ks_similarity_test(real_sample: np.ndarray, synthetic_sample: np.ndarray) -> Dict[str, float]:
    """Two-sample Kolmogorov-Smirnov test for distributional similarity."""
    stat, p_val = stats.ks_2samp(np.asarray(real_sample, dtype=float), np.asarray(synthetic_sample, dtype=float))
    return {"ks_statistic": float(stat), "p_value": float(p_val)}
