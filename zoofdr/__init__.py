"""zoofdr: factor-adjusted robust multiple testing for the anomaly zoo."""

from .huber import adaptive_huber_mean, huber_regression, robust_covariance
from .multitest import apply_procedure, benjamini_hochberg, fdp_and_power
from .teststats import (
    StatResult,
    farm_latent,
    farm_observed,
    huber_t,
    naive_t,
    ols_alpha_t,
    pca_adjusted_t,
    sa_farm_latent,
)

__all__ = [
    "adaptive_huber_mean",
    "huber_regression",
    "robust_covariance",
    "apply_procedure",
    "benjamini_hochberg",
    "fdp_and_power",
    "StatResult",
    "farm_latent",
    "farm_observed",
    "huber_t",
    "naive_t",
    "ols_alpha_t",
    "pca_adjusted_t",
    "sa_farm_latent",
]
__version__ = "0.1.0"
