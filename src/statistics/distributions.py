"""Probability distributions, MLE parameter estimation, Bayesian updating, and bootstrap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats


@dataclass
class DistributionFit:
    """Result of maximum likelihood distribution fitting."""

    name: str
    params: Tuple[float, ...]
    aic: float
    ks_stat: float
    ks_pvalue: float
    mean: float
    std: float


def fit_distributions(data: np.ndarray) -> List[DistributionFit]:
    """Fit Normal, Lognormal, Exponential, and Poisson (via discrete MLE) to 1D data."""
    arr = np.asarray(data, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5:
        raise ValueError("Need at least 5 finite observations to fit distributions.")

    results: List[DistributionFit] = []
    pos_arr = np.maximum(arr, 1e-6)

    # 1. Normal
    mu, sigma = stats.norm.fit(arr)
    sigma = max(float(sigma), 1e-6)
    mu = float(mu)
    ll_norm = float(np.sum(stats.norm.logpdf(arr, loc=mu, scale=sigma)))
    ks_s, ks_p = stats.kstest(arr, stats.norm(loc=mu, scale=sigma).cdf)
    results.append(
        DistributionFit("normal", (mu, sigma), 2 * 2 - 2 * ll_norm, float(ks_s), float(ks_p), mu, sigma)
    )

    # 2. Lognormal (fixed loc=0 for positive demand)
    shape, loc, scale = stats.lognorm.fit(pos_arr, floc=0)
    ll_log = float(np.sum(stats.lognorm.logpdf(pos_arr, s=shape, loc=loc, scale=scale)))
    ks_s, ks_p = stats.kstest(pos_arr, stats.lognorm(s=shape, loc=loc, scale=scale).cdf)
    m_log, v_log = stats.lognorm.stats(shape, loc=loc, scale=scale, moments="mv")
    results.append(
        DistributionFit(
            "lognormal",
            (float(shape), float(loc), float(scale)),
            2 * 2 - 2 * ll_log,
            float(ks_s),
            float(ks_p),
            float(m_log),
            float(np.sqrt(v_log)),
        )
    )

    # 3. Exponential
    loc_e, scale_e = stats.expon.fit(pos_arr, floc=0)
    scale_e = max(float(scale_e), 1e-6)
    ll_exp = float(np.sum(stats.expon.logpdf(pos_arr, loc=loc_e, scale=scale_e)))
    ks_s, ks_p = stats.kstest(pos_arr, stats.expon(loc=loc_e, scale=scale_e).cdf)
    results.append(
        DistributionFit(
            "exponential",
            (float(loc_e), scale_e),
            2 * 1 - 2 * ll_exp,
            float(ks_s),
            float(ks_p),
            scale_e,
            scale_e,
        )
    )

    # 4. Poisson (MLE lambda = sample mean)
    int_arr = np.maximum(np.round(arr), 0).astype(int)
    lam = max(float(np.mean(int_arr)), 1e-6)
    ll_pois = float(np.sum(stats.poisson.logpmf(int_arr, mu=lam)))
    ks_s, ks_p = stats.kstest(int_arr, stats.poisson(mu=lam).cdf)
    results.append(
        DistributionFit("poisson", (lam,), 2 * 1 - 2 * ll_pois, float(ks_s), float(ks_p), lam, float(np.sqrt(lam)))
    )

    results.sort(key=lambda r: r.aic)
    return results


def fit_best_distribution(data: np.ndarray) -> DistributionFit:
    """Return the distribution with the lowest AIC."""
    return fit_distributions(data)[0]


def bayesian_normal_update(
    prior_mean: float,
    prior_std: float,
    observations: np.ndarray,
    obs_std: float,
) -> Dict[str, float]:
    """Conjugate Normal-Normal Bayesian posterior update for uncertain demand mean."""
    n = len(observations)
    if n == 0:
        return {"posterior_mean": prior_mean, "posterior_std": prior_std}
    prior_prec = 1.0 / (prior_std ** 2)
    obs_prec = n / (obs_std ** 2)
    post_var = 1.0 / (prior_prec + obs_prec)
    post_mean = post_var * (prior_prec * prior_mean + obs_prec * float(np.mean(observations)))
    return {"posterior_mean": float(post_mean), "posterior_std": float(np.sqrt(post_var))}


def bootstrap_mean_ci(
    data: np.ndarray,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap mean and (1 - alpha) confidence interval."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(data, dtype=float)
    means = np.empty(n_bootstrap, dtype=float)
    n = len(arr)
    for i in range(n_bootstrap):
        sample = rng.choice(arr, size=n, replace=True)
        means[i] = np.mean(sample)
    lower = float(np.quantile(means, alpha / 2.0))
    upper = float(np.quantile(means, 1.0 - alpha / 2.0))
    return float(np.mean(arr)), lower, upper
