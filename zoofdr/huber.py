"""Robust (Huber-type) estimators used by the factor-adjusted tests.

All estimators are vectorised over columns so that a (n, p) panel is handled
in a single call. Three building blocks are provided:

* ``adaptive_huber_mean`` -- Huber M-estimator of location whose
  robustification parameter is chosen by the tuning-free principle of
  Wang, Zheng, Zhou & Zhou (2021): ``tau`` solves
  ``sum_i min(r_i^2, tau^2) / tau^2 = z`` with ``z = log(n * p)``.
  For light-tailed data this gives ``tau ~ sigma * sqrt(n / log(np))``,
  the rate required by FarmTest (Fan, Ke, Sun & Zhou, 2019).
* ``huber_regression`` -- adaptive Huber regression (Sun, Zhou & Fan, 2020)
  by iteratively re-weighted least squares, batched over many responses that
  share one design matrix.
* ``robust_covariance`` -- element-wise Huber estimator of the covariance
  matrix (the FarmTest default) and the cheaper element-wise truncation
  ("shrinkage principle") estimator of Fan, Wang & Zhu (2021).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "tuning_free_tau",
    "huber_location",
    "adaptive_huber_mean",
    "huber_regression",
    "robust_covariance",
    "mad_scale",
    "huber_sandwich_variance",
]


def mad_scale(X: np.ndarray, axis: int = 0) -> np.ndarray:
    """Normal-consistent median absolute deviation."""
    X = np.asarray(X, dtype=float)
    med = np.median(X, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(X - med), axis=axis)


def tuning_free_tau(R: np.ndarray, z: float, n_iter: int = 60) -> np.ndarray:
    """Solve ``sum_i min(r_i^2, tau^2) / tau^2 = z`` column-wise by bisection.

    ``g(tau) = sum_i min(r_i^2, tau^2) / tau^2`` decreases from ``n`` (as
    ``tau -> 0``) to 0, so a unique root exists whenever ``0 < z < n``.
    """
    R = np.asarray(R, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    n = R.shape[0]
    if not 0 < z < n:
        raise ValueError(f"z must lie in (0, n); got z={z}, n={n}")
    R2 = R**2
    hi = np.sqrt(np.maximum(R2.sum(0) / z, 1e-300))  # g(hi) <= z
    lo = hi * 1e-8
    log_lo, log_hi = np.log(lo), np.log(hi)
    for _ in range(n_iter):
        mid = 0.5 * (log_lo + log_hi)
        tau2 = np.exp(2 * mid)
        g = np.minimum(R2, tau2).sum(0) / tau2
        too_small = g > z  # tau too small -> move up
        log_lo = np.where(too_small, mid, log_lo)
        log_hi = np.where(too_small, log_hi, mid)
    return np.exp(0.5 * (log_lo + log_hi))


def huber_location(
    X: np.ndarray, tau, m0: np.ndarray | None = None, max_iter: int = 200, tol: float = 1e-10
) -> np.ndarray:
    """Column-wise Huber M-estimator of location for a fixed ``tau``.

    Solves ``sum_i psi_tau(x_i - m) = 0`` with Newton steps, which are exact
    on each linear piece of the Huber score and converge in a few iterations.
    """
    X = np.asarray(X, dtype=float)
    squeeze = X.ndim == 1
    if squeeze:
        X = X[:, None]
    tau = np.broadcast_to(np.asarray(tau, dtype=float), (X.shape[1],))
    m = np.median(X, axis=0) if m0 is None else np.array(m0, dtype=float, copy=True)
    for _ in range(max_iter):
        r = X - m
        psi = np.clip(r, -tau, tau)
        inside = (np.abs(r) <= tau).sum(0)
        step = psi.sum(0) / np.maximum(inside, 1)
        m = m + step
        if np.max(np.abs(step)) < tol * (1.0 + np.max(np.abs(m))):
            break
    return m[0] if squeeze else m


def adaptive_huber_mean(
    X: np.ndarray, z: float | None = None, n_alt: int = 5, return_tau: bool = False
):
    """Tuning-free adaptive Huber mean, column-wise.

    Alternates between solving for ``tau`` given residuals and the Huber
    location given ``tau``. ``z`` defaults to ``log(n * p)`` so that the
    deviation bound holds uniformly over the ``p`` columns.
    """
    X = np.asarray(X, dtype=float)
    squeeze = X.ndim == 1
    if squeeze:
        X = X[:, None]
    n, p = X.shape
    if z is None:
        z = float(np.log(n * p)) if n * p > 1 else 1.0
    z = min(z, n - 1.0)
    m = np.median(X, axis=0)
    tau = None
    for _ in range(n_alt):
        tau = tuning_free_tau(X - m, z)
        m = huber_location(X, tau, m0=m)
    if squeeze:
        m, tau = m[0], tau[0]
    return (m, tau) if return_tau else m


def huber_regression(
    y: np.ndarray,
    Z: np.ndarray,
    z: float | None = None,
    n_alt: int = 4,
    max_iter: int = 100,
    tol: float = 1e-9,
    return_tau: bool = False,
):
    """Adaptive Huber regression of each column of ``y`` on design ``Z``.

    Parameters
    ----------
    y : (n,) or (n, p) responses.
    Z : (n, k) design shared by every response (include a column of ones for
        an intercept).
    z : tuning-free constant; defaults to ``log(n * p)``.

    Returns
    -------
    beta : (k,) or (k, p) coefficients; optionally the per-response ``tau``.
    """
    y = np.asarray(y, dtype=float)
    Z = np.asarray(Z, dtype=float)
    squeeze = y.ndim == 1
    if squeeze:
        y = y[:, None]
    n, p = y.shape
    if z is None:
        z = float(np.log(max(n * p, 2)))
    z = min(z, n - 1.0)

    beta = np.linalg.lstsq(Z, y, rcond=None)[0]  # (k, p) OLS start
    tau = None
    for _ in range(n_alt):
        tau = tuning_free_tau(y - Z @ beta, z)
        for _ in range(max_iter):
            r = y - Z @ beta
            absr = np.abs(r)
            w = np.where(absr <= tau, 1.0, tau / np.maximum(absr, 1e-300))  # (n, p)
            ZtWZ = np.einsum("ik,ip,il->pkl", Z, w, Z)
            ZtWy = np.einsum("ik,ip,ip->pk", Z, w, y)
            new = np.linalg.solve(ZtWZ, ZtWy[..., None])[..., 0].T  # (k, p)
            delta = np.max(np.abs(new - beta))
            beta = new
            if delta < tol * (1.0 + np.max(np.abs(beta))):
                break
    if squeeze:
        beta, tau = beta[:, 0], tau[0]
    return (beta, tau) if return_tau else beta


def robust_covariance(
    X: np.ndarray,
    mu: np.ndarray | None = None,
    method: str = "huber",
    chunk: int = 64,
) -> np.ndarray:
    """Robust covariance estimate of the columns of ``X``.

    ``method="huber"``: element-wise Huber estimate of the second moments
    ``E[X_j X_k]`` with ``tau_jk = s_j s_k sqrt(n / log(p^2))`` (``s`` the MAD
    scale), minus ``mu mu^T``. This is the estimator analysed in FarmTest.

    ``method="shrink"``: centre each column at ``mu``, truncate entries at
    ``s_j (n / log p)^{1/4}`` and take the sample covariance of the truncated
    data (Fan, Wang & Zhu, 2021). ``O(n p^2)`` via one matrix product.

    ``method="sample"``: ordinary sample covariance (non-robust baseline).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if method == "sample":
        return np.cov(X, rowvar=False, bias=False)
    if mu is None:
        mu = adaptive_huber_mean(X)
    s = mad_scale(X)
    s = np.where(s > 0, s, X.std(0) + 1e-12)

    if method == "shrink":
        level = s * (n / max(np.log(p), 1.0)) ** 0.25
        Xc = np.clip(X - mu, -level, level)
        return Xc.T @ Xc / n

    if method != "huber":
        raise ValueError(f"unknown covariance method {method!r}")

    scale_fac = np.sqrt(n / max(np.log(p * p), 1.0))
    second = np.empty((p, p))
    for start in range(0, p, chunk):
        stop = min(start + chunk, p)
        prod = X[:, start:stop, None] * X[:, None, :]  # (n, c, p)
        tau = (s[start:stop, None] * s[None, :]) * scale_fac  # (c, p)
        c = stop - start
        flat = prod.reshape(n, c * p)
        m0 = flat.mean(0)
        second[start:stop] = huber_location(flat, tau.reshape(-1), m0=m0).reshape(c, p)
    second = 0.5 * (second + second.T)
    return second - np.outer(mu, mu)


def huber_sandwich_variance(R: np.ndarray, tau, n_params: int = 1) -> np.ndarray:
    """Sandwich estimate of the error variance relevant to a Huber M-estimator.

    For residuals ``r`` at robustification level ``tau`` the asymptotic
    variance of the Huber location estimate is ``E psi(r)^2 / (E psi'(r))^2 / n``.
    This returns ``mean(psi^2) / mean(1{|r| <= tau})^2`` with a small-sample
    degrees-of-freedom correction, so that ``se = sqrt(value / n)`` (times the
    design factor for regressions).
    """
    R = np.asarray(R, dtype=float)
    if R.ndim == 1:
        R = R[:, None]
    n = R.shape[0]
    tau = np.broadcast_to(np.asarray(tau, dtype=float), (R.shape[1],))
    psi = np.clip(R, -tau, tau)
    slope = np.maximum((np.abs(R) <= tau).mean(0), 1.0 / n)
    return (psi**2).mean(0) / slope**2 * n / max(n - n_params, 1)
