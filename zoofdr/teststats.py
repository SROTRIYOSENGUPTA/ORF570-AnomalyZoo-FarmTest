"""Per-hypothesis test statistics for ``H0_j: alpha_j = 0``.

Every function takes a (n, p) panel ``X`` -- n periods of returns on p
assets/anomalies -- and returns a :class:`StatResult` whose ``T`` is
asymptotically N(0, 1) under the null. The statistics differ in two
orthogonal ways, which is the 2 x 2 ablation the project studies:

================  ===========================  =============================
                  no factor adjustment         factor adjustment
================  ===========================  =============================
non-robust        ``naive_t``                  ``pca_adjusted_t`` (latent),
                                               ``ols_alpha_t`` (observed)
robust (Huber)    ``huber_t``                  ``farm_latent`` (FarmTest),
                                               ``farm_observed``
================  ===========================  =============================

Latent-factor model (Fan, Ke, Sun & Zhou, 2019):
``X_t = mu + B f_t + eps_t``. With an asset-pricing reading,
``mu = alpha + B lambda`` and ``alpha`` sparse; the cross-sectional Huber
regression of ``mu_hat`` on ``B_hat`` recovers ``lambda + f_bar`` while
ignoring the few large ``alpha_j``, and
``T_j = sqrt(n) (mu_hat_j - b_j' f_bar_hat) / sigma_eps_j``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .factors import eigenvalue_ratio_k, pca_loadings
from .huber import adaptive_huber_mean, huber_regression, huber_sandwich_variance, robust_covariance
from .skew import bootstrap_quantile_skewness_var, hall_transform, james_stein, moment_skewness, quantile_skewness

__all__ = [
    "StatResult",
    "naive_t",
    "huber_t",
    "ols_alpha_t",
    "farm_observed",
    "pca_adjusted_t",
    "sa_farm_latent",
    "farm_latent",
    "residual_variance",
]


@dataclass
class StatResult:
    T: np.ndarray
    estimate: np.ndarray
    se: np.ndarray
    method: str
    extras: dict = field(default_factory=dict)


def _check(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D (n, p) array")
    if not np.isfinite(X).all():
        raise ValueError("X contains missing or non-finite values; use a balanced panel")
    return X


def residual_variance(R: np.ndarray, n_params: int) -> np.ndarray:
    """Degrees-of-freedom corrected variance of residuals, column-wise.

    Used by the least-squares statistics and by ``farm_latent(scale=
    "residual")``. Note that a Huber estimate of ``E[r^2]`` would *not* be a
    valid substitute: it estimates a truncated moment, is biased downward
    under heavy tails and inflates the FDR (``scripts/run_simulation.py
    --variance-ablation``). The valid robust scale is the sandwich variance
    of the Huber estimator actually used (``huber_sandwich_variance``).
    """
    n = R.shape[0]
    return np.maximum((R**2).sum(0) / max(n - n_params, 1), 1e-300)


def naive_t(X: np.ndarray) -> StatResult:
    """Sample-mean t-statistic; ignores both dependence and heavy tails."""
    X = _check(X)
    n = X.shape[0]
    mu = X.mean(0)
    se = X.std(0, ddof=1) / np.sqrt(n)
    return StatResult(mu / se, mu, se, "naive")


def huber_t(X: np.ndarray) -> StatResult:
    """Robust mean t-statistic without any factor adjustment."""
    X = _check(X)
    n = X.shape[0]
    mu, tau = adaptive_huber_mean(X, return_tau=True)
    se = np.sqrt(huber_sandwich_variance(X - mu, tau, 1) / n)
    return StatResult(mu / se, mu, se, "huber")


def _design(F: np.ndarray, n: int) -> np.ndarray:
    F = np.asarray(F, dtype=float)
    if F.ndim == 1:
        F = F[:, None]
    if F.shape[0] != n:
        raise ValueError("factor panel F must have the same number of rows as X")
    return np.column_stack([np.ones(n), F])


def ols_alpha_t(X: np.ndarray, F: np.ndarray) -> StatResult:
    """Time-series OLS intercept t-statistic against observed factors."""
    X = _check(X)
    n = X.shape[0]
    Z = _design(F, n)
    beta = np.linalg.lstsq(Z, X, rcond=None)[0]
    resid = X - Z @ beta
    dof = n - Z.shape[1]
    s2 = (resid**2).sum(0) / dof
    c00 = np.linalg.inv(Z.T @ Z)[0, 0]
    se = np.sqrt(s2 * c00)
    return StatResult(beta[0] / se, beta[0], se, "ols-observed", {"betas": beta[1:]})


def farm_observed(X: np.ndarray, F: np.ndarray) -> StatResult:
    """Robust (adaptive Huber) intercept t-statistic against observed factors."""
    X = _check(X)
    n = X.shape[0]
    Z = _design(F, n)
    beta, tau = huber_regression(X, Z, return_tau=True)
    resid = X - Z @ beta
    s2 = huber_sandwich_variance(resid, tau, Z.shape[1])
    c00 = np.linalg.inv(Z.T @ Z)[0, 0]
    se = np.sqrt(s2 * c00)
    return StatResult(beta[0] / se, beta[0], se, "farm-observed", {"betas": beta[1:]})


def _factor_adjust(
    X: np.ndarray,
    mu: np.ndarray,
    Sigma: np.ndarray,
    K: int | None,
    kmax: int,
    robust: bool,
    method: str,
    scale: str = "residual",
) -> StatResult:
    n, p = X.shape
    B, eigvals = pca_loadings(Sigma, kmax)
    K_hat = eigenvalue_ratio_k(eigvals, kmax) if K is None else int(K)
    B = B[:, :K_hat]
    Xc = X - mu
    # demeaned factor realisations from cross-sectional regressions
    g = np.linalg.lstsq(B, Xc.T, rcond=None)[0].T if K_hat > 0 else np.zeros((n, 0))

    if robust and scale == "sandwich":
        # De-factor the data, then take a Huber mean of each de-factored
        # series: Y_j = alpha_j + b_j'(lambda + f_bar) + eps_j. Its sandwich
        # variance is the variance of *this* estimator, so the Huber
        # efficiency gain under outliers is not thrown away.
        Y = X - g @ B.T
        loc, tau = adaptive_huber_mean(Y, return_tau=True)
        fbar = huber_regression(loc, B) if K_hat > 0 else np.zeros(0)
        alpha = loc - B @ fbar
        var = huber_sandwich_variance(Y - loc, tau, K_hat + 1)
    else:
        # Cross-sectional regression of the means on the loadings recovers
        # lambda + f_bar; Huber loss keeps the sparse large alphas from
        # contaminating it.
        if K_hat > 0:
            fbar = huber_regression(mu, B) if robust else np.linalg.lstsq(B, mu, rcond=None)[0]
        else:
            fbar = np.zeros(0)
        alpha = mu - B @ fbar
        var = residual_variance(Xc - g @ B.T, K_hat + 1)

    # Errors in the estimated loadings are multiplied by the factor mean
    # (risk premium) when forming alpha = mu - B f_bar, which inflates
    # Var(alpha_hat_j) by (1 + f_bar' S_f^{-1} f_bar) -- the latent-factor
    # analogue of the time-series-regression intercept variance. It is ~1
    # when factors have no premium (FarmTest's setting) and matters for
    # asset-pricing data.
    if K_hat > 0:
        S_f = np.atleast_2d(np.cov(g, rowvar=False))
        inflation = 1.0 + float(fbar @ np.linalg.solve(S_f, fbar))
    else:
        inflation = 1.0
    se = np.sqrt(inflation * var / n)
    pos = np.clip(eigvals, 0, None)
    return StatResult(
        alpha / se,
        alpha,
        se,
        method,
        {
            "K": K_hat,
            "se_inflation": inflation,
            "eigvals": eigvals,
            "fbar": fbar,
            "loadings": B,
            "factor_realisations": g,
            "explained_share": float(pos[:K_hat].sum() / pos.sum()) if K_hat else 0.0,
        },
    )


def pca_adjusted_t(X: np.ndarray, K: int | None = None, kmax: int = 10) -> StatResult:
    """Non-robust factor-adjusted statistic: sample mean, sample covariance, OLS."""
    X = _check(X)
    mu = X.mean(0)
    Sigma = np.cov(X, rowvar=False)
    return _factor_adjust(X, mu, Sigma, K, kmax, robust=False, method="pca-adjusted")


def farm_latent(
    X: np.ndarray,
    K: int | None = None,
    kmax: int = 10,
    cov_method: str = "shrink",
    scale: str = "sandwich",
) -> StatResult:
    """FarmTest statistic: robust mean, robust covariance, robust f-bar.

    ``cov_method="shrink"`` (element-wise truncation) is the default: in the
    simulation study it recovers the true number of factors in every
    replication, while the element-wise Huber covariance misses it in up to
    45% of heavy-tailed replications at n = 120.

    ``scale="sandwich"`` (default) de-factors the data and uses the Huber
    sandwich variance -- efficient under outliers. ``scale="residual"`` uses
    the FarmTest-style Huber mean of the raw data with the plain residual
    variance -- conservative under outliers, less biased under strong skew.
    """
    X = _check(X)
    mu = adaptive_huber_mean(X)
    Sigma = robust_covariance(X, mu, method=cov_method)
    if scale not in ("sandwich", "residual"):
        raise ValueError(f"unknown scale {scale!r}")
    return _factor_adjust(X, mu, Sigma, K, kmax, robust=True, method="farm-latent", scale=scale)


def sa_farm_latent(
    X: np.ndarray,
    K: int | None = None,
    kmax: int = 10,
    cov_method: str = "shrink",
    delta: float = 0.15,
    n_boot: int = 100,
    rng: np.random.Generator | None = None,
) -> StatResult:
    """SA-FarmTest: skew-adaptive factor-adjusted robust test (this project).

    Starts from FarmTest (de-factored Huber mean, sandwich scale). For each
    asset it then asks whether the de-factored noise is genuinely asymmetric,
    using a detector that symmetric heavy tails and outliers cannot fool:

    1. octile skewness of the de-factored residuals, James-Stein shrunk
       across assets with bootstrap sampling variances;
    2. if ``|shrunk octile skewness| > delta`` the asset is *flagged*: its
       Huber statistic, which would test a pseudo-location rather than the
       mean, is replaced by the de-factored *mean* statistic, passed
       through Hall's monotone skewness correction with a moment skewness
       that is itself James-Stein shrunk across assets;
    3. unflagged assets keep the efficient Huber statistic.

    Under symmetric noise nothing is flagged and the test reduces exactly to
    FarmTest. ``delta = 0.15`` was chosen on the simulation grid; the study
    reports the flag rates and the sensitivity.
    """
    X = _check(X)
    n, p = X.shape
    base = farm_latent(X, K=K, kmax=kmax, cov_method=cov_method, scale="sandwich")
    B = base.extras["loadings"]
    g = base.extras["factor_realisations"]
    K_hat = base.extras["K"]
    Y = X - g @ B.T  # de-factored series

    # mean-based factor-adjusted statistic on the de-factored data
    ybar = Y.mean(0)
    if K_hat > 0:
        fbar = huber_regression(ybar, B)
        S_f = np.atleast_2d(np.cov(g, rowvar=False))
        inflation = 1.0 + float(fbar @ np.linalg.solve(S_f, fbar))
    else:
        fbar = np.zeros(0)
        inflation = 1.0
    alpha_mean = ybar - B @ fbar
    resid = Y - ybar
    se_mean = np.sqrt(inflation * residual_variance(resid, K_hat + 1) / n)
    T_mean = alpha_mean / se_mean

    # robust asymmetry detector
    rng = np.random.default_rng(0) if rng is None else rng
    q = quantile_skewness(resid)
    q_shrunk, w_q = james_stein(q, bootstrap_quantile_skewness_var(resid, n_boot=n_boot, rng=rng))
    flag = np.abs(q_shrunk) > delta

    gamma, gamma_var = moment_skewness(resid)
    gamma_shrunk, w_g = james_stein(gamma, gamma_var)
    T_corrected = hall_transform(T_mean, gamma_shrunk, n)

    T = np.where(flag, T_corrected, base.T)
    estimate = np.where(flag, alpha_mean, base.estimate)
    se = np.where(flag, se_mean, base.se)
    extras = dict(base.extras)
    extras.update(
        flagged=flag,
        n_flagged=int(flag.sum()),
        octile_skew=q,
        octile_skew_shrunk=q_shrunk,
        js_weight_octile=w_q,
        moment_skew_shrunk=gamma_shrunk,
        js_weight_moment=w_g,
        T_huber=base.T,
        T_mean_hall=T_corrected,
    )
    return StatResult(T, estimate, se, "sa-farm-latent", extras)
