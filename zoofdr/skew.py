"""Skewness diagnostics and corrections used by SA-FarmTest.

Why a skewness module is needed
-------------------------------
After the common factors are removed, what is left of each anomaly's return
is its idiosyncratic noise. If that noise is strongly skewed, two separate
things go wrong with a robust (Huber) test of ``H0: mean = 0``:

1. *Estimand mismatch.* The Huber M-estimator targets a pseudo-location that
   differs from the mean under asymmetry, so the test effectively checks
   the wrong null hypothesis. No variance correction can fix this; only a
   mean-based statistic is unbiased for the mean.
2. *Finite-sample skewness of the t-statistic.* Even a mean-based studentised
   statistic has a skewed sampling distribution, with error of order
   ``gamma / sqrt(n)`` (Hall, 1992). Normal p-values are wrong exactly in the
   far tail where BH operates.

Detecting asymmetry robustly is the crux. Moment skewness is useless here:
under symmetric heavy tails or gross outliers its sampling noise is enormous.
Quantile skewness is insensitive to the tails by construction. We use the
*octile* skewness (1/8 and 7/8 quantiles), which ignores the outer 12.5% on
each side yet is about twice as sensitive to genuine asymmetry as Bowley's
quartile version, and we stabilise each asset's estimate by James-Stein
shrinkage across the p assets.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "quantile_skewness",
    "bootstrap_quantile_skewness_var",
    "moment_skewness",
    "james_stein",
    "hall_transform",
]


def quantile_skewness(R: np.ndarray, lower: float = 0.125) -> np.ndarray:
    """Column-wise quantile skewness ``(q_{1-l} + q_l - 2 q_{1/2}) / (q_{1-l} - q_l)``.

    ``lower=0.25`` is Bowley's coefficient; ``lower=0.125`` (default) is the
    octile version. Bounded in [-1, 1] and zero for any symmetric law.
    """
    R = np.asarray(R, dtype=float)
    lo, med, hi = np.quantile(R, [lower, 0.5, 1.0 - lower], axis=0)
    return (hi + lo - 2.0 * med) / np.maximum(hi - lo, 1e-12)


def bootstrap_quantile_skewness_var(
    R: np.ndarray, lower: float = 0.125, n_boot: int = 100, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Bootstrap variance of ``quantile_skewness`` (rows resampled jointly)."""
    R = np.asarray(R, dtype=float)
    rng = np.random.default_rng(0) if rng is None else rng
    n = R.shape[0]
    draws = np.stack([quantile_skewness(R[rng.integers(0, n, n)], lower) for _ in range(n_boot)])
    return draws.var(0, ddof=1)


def moment_skewness(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample skewness and its influence-function variance, column-wise.

    The influence function of the skewness functional is
    ``z^3 - g - 3z - 1.5 g (z^2 - 1)`` for standardised ``z``.
    """
    R = np.asarray(R, dtype=float)
    n = R.shape[0]
    sd = R.std(0)
    z = (R - R.mean(0)) / np.where(sd > 0, sd, 1.0)
    g = (z**3).mean(0)
    infl = z**3 - g - 3.0 * z - 1.5 * g * (z**2 - 1.0)
    return g, (infl**2).mean(0) / n


def james_stein(est: np.ndarray, var: np.ndarray) -> tuple[np.ndarray, float]:
    """Positive-part James-Stein shrinkage toward the cross-sectional median.

    Weight ``w = (1 - mean(var) / var_cs(est))_+``: when the spread of the
    estimates across assets is no bigger than their sampling noise, all of it
    is treated as noise and every asset gets the pooled value.
    """
    est = np.asarray(est, dtype=float)
    centre = float(np.median(est))
    spread = float(np.var(est))
    w = float(np.clip(1.0 - np.mean(var) / max(spread, 1e-12), 0.0, 1.0))
    return centre + w * (est - centre), w


def hall_transform(T: np.ndarray, gamma: np.ndarray, n: int) -> np.ndarray:
    """Hall's (1992) monotone skewness-removing transformation of a t-statistic.

    ``g(T) = T + a/6 + (a/3) T^2 + (a^2/27) T^3`` with ``a = gamma / sqrt(n)``.
    ``g'(T) = (1 + a T / 3)^2 >= 0`` so the map is monotone, and ``g(T)`` is
    N(0, 1) up to ``O(1/n)`` rather than ``O(1/sqrt(n))`` -- the one-term
    Edgeworth (Johnson, 1978) correction made monotone.
    """
    a = np.asarray(gamma, dtype=float) / np.sqrt(n)
    T = np.asarray(T, dtype=float)
    return T + a / 6.0 + (a / 3.0) * T**2 + (a**2 / 27.0) * T**3
