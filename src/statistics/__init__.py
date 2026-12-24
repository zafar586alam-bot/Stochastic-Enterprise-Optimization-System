"""Statistical analysis, distribution fitting, diagnostics, and hypothesis testing."""

from src.statistics.diagnostics import decompose_series, test_stationarity
from src.statistics.distributions import (
    DistributionFit,
    bayesian_normal_update,
    bootstrap_mean_ci,
    fit_best_distribution,
    fit_distributions,
)
from src.statistics.statistical_tests import (
    diebold_mariano_test,
    ks_similarity_test,
    paired_wilcoxon_test,
)

__all__ = [
    "DistributionFit",
    "fit_distributions",
    "fit_best_distribution",
    "bayesian_normal_update",
    "bootstrap_mean_ci",
    "decompose_series",
    "test_stationarity",
    "diebold_mariano_test",
    "ks_similarity_test",
    "paired_wilcoxon_test",
]
