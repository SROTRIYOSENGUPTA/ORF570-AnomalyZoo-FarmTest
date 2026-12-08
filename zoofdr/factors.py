"""Latent-factor utilities: number of factors and loading estimates."""

from __future__ import annotations

import numpy as np

__all__ = ["sorted_eigh", "eigenvalue_ratio_k", "pca_loadings"]


def sorted_eigh(S: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigen-decomposition of a symmetric matrix, eigenvalues descending."""
    S = 0.5 * (S + S.T)
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order]


def eigenvalue_ratio_k(eigvals: np.ndarray, kmax: int = 10) -> int:
    """Eigenvalue-ratio estimator of the number of factors.

    ``K_hat = argmax_{1 <= k <= kmax} lambda_k / lambda_{k+1}``
    (Lam & Yao, 2012; Ahn & Horenstein, 2013). Only positive eigenvalues
    are used, which matters for indefinite element-wise robust estimates.
    """
    lam = np.asarray(eigvals, dtype=float)
    lam = lam[lam > 1e-12 * max(lam[0], 1e-300)]
    kmax = int(min(kmax, lam.size - 1))
    if kmax < 1:
        return 0
    ratios = lam[:kmax] / lam[1 : kmax + 1]
    return int(np.argmax(ratios) + 1)


def pca_loadings(S: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Loadings ``B = [sqrt(l_1) v_1, ..., sqrt(l_K) v_K]`` and all eigenvalues."""
    vals, vecs = sorted_eigh(S)
    if K <= 0:
        return np.zeros((S.shape[0], 0)), vals
    B = vecs[:, :K] * np.sqrt(np.maximum(vals[:K], 0.0))
    return B, vals
