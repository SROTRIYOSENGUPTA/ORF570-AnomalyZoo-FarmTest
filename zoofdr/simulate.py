"""Data-generating processes for the simulation study.

Two designs, both with ``K`` pervasive factors and a sparse set of
non-null assets:

* ``"dependence"`` (FarmTest design): ``X_t = mu + B f_t + eps_t`` with
  ``E f_t = 0``. All methods test the same hypothesis ``mu_j = 0``; factor
  adjustment matters because the common shocks make test statistics
  strongly dependent and add noise.
* ``"pricing"`` (asset-pricing design): ``X_t = alpha + B (lambda + f_t) +
  eps_t``. The hypothesis is ``alpha_j = 0`` but the raw mean is
  ``alpha_j + b_j' lambda`` -- factor premia masquerade as anomalies.
  Observed-factor methods receive ``F_t = lambda + f_t``, optionally only its
  first ``k_observed`` columns (an omitted-factor misspecification).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOISES = ("gaussian", "t3", "lognormal", "contaminated", "mixed")


def draw_noise(rng: np.random.Generator, kind: str, size: tuple[int, int]) -> np.ndarray:
    """Unit-variance, mean-zero idiosyncratic noise."""
    if kind == "gaussian":
        return rng.standard_normal(size)
    if kind == "t3":
        # Student t with 3 dof has variance 3: heavy tails, finite variance.
        return rng.standard_t(3, size) / np.sqrt(3.0)
    if kind == "lognormal":
        # Centred log-normal: strongly right-skewed and heavy-tailed.
        s = 1.0
        mean = np.exp(s**2 / 2)
        sd = np.sqrt((np.exp(s**2) - 1) * np.exp(s**2))
        return (np.exp(s * rng.standard_normal(size)) - mean) / sd
    if kind == "contaminated":
        # Gross-error model: 2% of entries come from a component 10x wider
        # (data errors, jumps). Rescaled to unit variance overall.
        wide = rng.random(size) < 0.02
        z = rng.standard_normal(size) * np.where(wide, 10.0, 1.0)
        return z / np.sqrt(0.98 + 0.02 * 100.0)
    if kind == "mixed":
        # Heterogeneous panel: each asset is right-skewed, left-skewed or
        # symmetric-with-outliers (one third each), as real anomalies are.
        n, p = size
        group = rng.integers(0, 3, p)
        out = np.empty(size)
        for g, base, sign in ((0, "lognormal", 1.0), (1, "lognormal", -1.0), (2, "contaminated", 1.0)):
            cols = group == g
            out[:, cols] = sign * draw_noise(rng, base, (n, int(cols.sum())))
        return out
    raise ValueError(f"unknown noise {kind!r}")


@dataclass
class SimData:
    X: np.ndarray            # (n, p) returns
    F_full: np.ndarray       # (n, K) all true factor realisations (incl. premia)
    nonnull: np.ndarray      # (p,) bool, which hypotheses are false
    signal: np.ndarray       # (p,) true tested parameter (mu or alpha)


def simulate(
    n: int,
    p: int,
    design: str = "dependence",
    noise: str = "gaussian",
    K: int = 3,
    pi1: float = 0.05,
    effect: float = 0.35,
    loading_scale: float = 1.0,
    premia: tuple[float, ...] = (0.5, 0.3, 0.2),
    rng: np.random.Generator | None = None,
) -> SimData:
    rng = np.random.default_rng() if rng is None else rng
    B = rng.uniform(-loading_scale, loading_scale, size=(p, K)) * np.sqrt(3.0)  # unit-variance entries
    f = rng.standard_normal((n, K))
    eps = draw_noise(rng, noise, (n, p))

    n1 = int(round(pi1 * p))
    nonnull = np.zeros(p, dtype=bool)
    nonnull[rng.choice(p, n1, replace=False)] = True
    signs = rng.choice([-1.0, 1.0], size=p)
    signal = np.where(nonnull, effect * signs, 0.0)

    if design == "dependence":
        X = signal + f @ B.T + eps
        F_full = f
    elif design == "pricing":
        lam = np.zeros(K)
        lam[: min(K, len(premia))] = premia[:K]
        F_full = lam + f
        X = signal + F_full @ B.T + eps
    else:
        raise ValueError(f"unknown design {design!r}")
    return SimData(X=X, F_full=F_full, nonnull=nonnull, signal=signal)
