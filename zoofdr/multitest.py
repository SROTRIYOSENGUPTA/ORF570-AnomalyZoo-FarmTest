"""Multiple-testing procedures and error-rate bookkeeping."""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "two_sided_pvalues",
    "storey_pi0",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "bonferroni",
    "holm",
    "t_threshold",
    "apply_procedure",
    "fdp_and_power",
    "PROCEDURES",
]


def two_sided_pvalues(T: np.ndarray) -> np.ndarray:
    """Normal-approximation two-sided p-values for statistics ``T``."""
    return 2.0 * stats.norm.sf(np.abs(np.asarray(T, dtype=float)))


def storey_pi0(p: np.ndarray, lam: float = 0.5) -> float:
    """Storey (2002) estimate of the null proportion, capped at 1."""
    p = np.asarray(p, dtype=float)
    return float(min(1.0, np.mean(p > lam) / (1.0 - lam)))


def _step_up(p: np.ndarray, alpha_eff: float) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    thresholds = alpha_eff * np.arange(1, m + 1) / m
    below = p[order] <= thresholds
    reject = np.zeros(m, dtype=bool)
    if below.any():
        k = np.max(np.nonzero(below)[0])
        reject[order[: k + 1]] = True
    return reject


def benjamini_hochberg(p: np.ndarray, alpha: float = 0.05, pi0: float = 1.0) -> np.ndarray:
    """BH step-up; ``pi0 < 1`` gives the adaptive (Storey-BH) version."""
    return _step_up(p, alpha / max(pi0, 1e-12))


def benjamini_yekutieli(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """BY step-up, valid under arbitrary dependence."""
    m = np.asarray(p).size
    c_m = np.sum(1.0 / np.arange(1, m + 1))
    return _step_up(p, alpha / c_m)


def bonferroni(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p <= alpha / p.size


def holm(p: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p)
    reject = np.zeros(m, dtype=bool)
    for rank, idx in enumerate(order):
        if p[idx] <= alpha / (m - rank):
            reject[idx] = True
        else:
            break
    return reject


def t_threshold(T: np.ndarray, cutoff: float = 3.0) -> np.ndarray:
    """Harvey, Liu & Zhu (2016) style hurdle: reject when ``|t| > cutoff``."""
    return np.abs(np.asarray(T, dtype=float)) > cutoff


PROCEDURES = ("BH", "Storey-BH", "BY", "Bonferroni", "Holm", "|t|>3")


def apply_procedure(name: str, T: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Dispatch a named procedure on test statistics ``T``."""
    p = two_sided_pvalues(T)
    if name == "BH":
        return benjamini_hochberg(p, alpha)
    if name == "Storey-BH":
        return benjamini_hochberg(p, alpha, pi0=storey_pi0(p))
    if name == "BY":
        return benjamini_yekutieli(p, alpha)
    if name == "Bonferroni":
        return bonferroni(p, alpha)
    if name == "Holm":
        return holm(p, alpha)
    if name == "|t|>3":
        return t_threshold(T, 3.0)
    raise ValueError(f"unknown procedure {name!r}")


def fdp_and_power(reject: np.ndarray, is_nonnull: np.ndarray) -> tuple[float, float]:
    """False discovery proportion and true positive rate of one rejection set."""
    reject = np.asarray(reject, dtype=bool)
    is_nonnull = np.asarray(is_nonnull, dtype=bool)
    R = reject.sum()
    V = (reject & ~is_nonnull).sum()
    fdp = V / max(R, 1)
    n1 = is_nonnull.sum()
    power = (reject & is_nonnull).sum() / n1 if n1 else np.nan
    return float(fdp), float(power)
