"""Monte Carlo study: FDR, FDP variability and power of each test.

Usage
-----
    uv run python scripts/run_simulation.py --reps 200
    uv run python scripts/run_simulation.py --variance-ablation --reps 100
    uv run python scripts/run_simulation.py --delta-sensitivity --reps 100

Writes ``results/simulation/reps.csv`` (one row per rep x method) and
``results/simulation/summary.csv`` (FDR = mean FDP, sd of FDP, power).
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoofdr.factors import pca_loadings  # noqa: E402
from zoofdr.huber import adaptive_huber_mean, huber_regression, robust_covariance  # noqa: E402
from zoofdr.multitest import apply_procedure, fdp_and_power  # noqa: E402
from zoofdr.simulate import NOISES, simulate  # noqa: E402
from zoofdr.teststats import (  # noqa: E402
    farm_latent,
    farm_observed,
    huber_t,
    naive_t,
    ols_alpha_t,
    pca_adjusted_t,
    sa_farm_latent,
)

ALPHA = 0.05
SHAPES = [(120, 200), (360, 400)]
DESIGNS = ["dependence", "pricing"]


def methods_for(d, design):
    """(label, statistic-thunk, procedure) triples evaluated on one dataset."""
    X = d.X
    cache = {}

    def get(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    naive = lambda: get("naive", lambda: naive_t(X))  # noqa: E731
    out = [
        ("naive + BH", naive, "BH"),
        ("naive + BY", naive, "BY"),
        ("naive + |t|>3", naive, "|t|>3"),
        ("huber + BH", lambda: get("huber", lambda: huber_t(X)), "BH"),
        ("PCA-adjusted + BH", lambda: get("pca", lambda: pca_adjusted_t(X)), "BH"),
        ("FarmTest (latent) + BH", lambda: get("farm", lambda: farm_latent(X, cov_method="shrink")), "BH"),
        ("SA-FarmTest (skew-adaptive) + BH", lambda: get("sa", lambda: sa_farm_latent(X)), "BH"),
        ("FarmTest (latent, Huber cov) + BH", lambda: get("farm_h", lambda: farm_latent(X, cov_method="huber")), "BH"),
        ("FarmTest (latent, residual scale) + BH",
         lambda: get("farm_r", lambda: farm_latent(X, scale="residual")), "BH"),
        ("OLS observed (all factors) + BH", lambda: get("ols", lambda: ols_alpha_t(X, d.F_full)), "BH"),
        ("Farm observed (all factors) + BH", lambda: get("fobs", lambda: farm_observed(X, d.F_full)), "BH"),
    ]
    if design == "pricing":
        out.append(
            ("OLS observed (1 of 3 factors) + BH", lambda: get("ols1", lambda: ols_alpha_t(X, d.F_full[:, :1])), "BH")
        )
    return out


def run_config(args):
    design, noise, n, p, reps, seed = args
    rows = []
    for r in range(reps):
        rng = np.random.default_rng([seed, r, DESIGNS.index(design), NOISES.index(noise), n, p])
        d = simulate(n, p, design=design, noise=noise, rng=rng)
        for label, stat, proc in methods_for(d, design):
            res = stat()
            rej = apply_procedure(proc, res.T, ALPHA)
            fdp, power = fdp_and_power(rej, d.nonnull)
            null_T = res.T[~d.nonnull]
            rows.append(
                dict(
                    design=design, noise=noise, n=n, p=p, rep=r, method=label,
                    fdp=fdp, power=power, n_rej=int(rej.sum()),
                    K_hat=res.extras.get("K", np.nan),
                    flag_rate=res.extras["n_flagged"] / d.X.shape[1] if "n_flagged" in res.extras else np.nan,
                    null_T_mean=float(null_T.mean()), null_T_sd=float(null_T.std()),
                )
            )
    return rows


# --- SA-FarmTest threshold sensitivity ---------------------------------------------

DELTAS = (0.05, 0.10, 0.15, 0.20, 0.30)


def run_delta_sensitivity(args):
    """Everything in SA-FarmTest except the final switch is independent of
    delta, so compute it once per dataset and apply every threshold."""
    design, noise, n, p, reps, seed = args
    rows = []
    for r in range(reps):
        rng = np.random.default_rng([seed, 77, r, DESIGNS.index(design), NOISES.index(noise), n, p])
        d = simulate(n, p, design=design, noise=noise, rng=rng)
        res = sa_farm_latent(d.X)
        q = np.abs(res.extras["octile_skew_shrunk"])
        for delta in DELTAS:
            flag = q > delta
            T = np.where(flag, res.extras["T_mean_hall"], res.extras["T_huber"])
            fdp, power = fdp_and_power(apply_procedure("BH", T, ALPHA), d.nonnull)
            rows.append(dict(design=design, noise=noise, n=n, p=p, rep=r, delta=delta, fdp=fdp, power=power,
                             flag_rate=float(flag.mean()), null_T_sd=float(T[~d.nonnull].std())))
    return rows


DELTA_NOISES = ("t3", "contaminated", "lognormal", "mixed")


# --- variance-estimator ablation -------------------------------------------------

def _latent_T(X, var_mode, K=3):
    if var_mode == "residual variance":
        return farm_latent(X, K=K, scale="residual").T
    if var_mode == "de-factored Huber sandwich (default)":
        return farm_latent(X, K=K, scale="sandwich").T
    n, p = X.shape
    mu = adaptive_huber_mean(X)
    S = robust_covariance(X, mu, "shrink")
    B, _ = pca_loadings(S, K)
    a = mu - B @ huber_regression(mu, B)
    if var_mode == "Sigma_jj - |b_j|^2":
        v = np.maximum(np.diag(S) - (B**2).sum(1), 0.05 * np.diag(S))
    else:
        Xc = X - mu
        E = Xc - np.linalg.lstsq(B, Xc.T, rcond=None)[0].T @ B.T
        v = adaptive_huber_mean(E**2)  # "Huber 2nd moment of residuals"
    return a / np.sqrt(v / n)


def run_variance_ablation(args):
    noise, n, p, reps, seed = args
    rows = []
    for r in range(reps):
        d = simulate(n, p, "dependence", noise, rng=np.random.default_rng([seed, 99, r, NOISES.index(noise), n, p]))
        for mode in ["Sigma_jj - |b_j|^2", "Huber 2nd moment of residuals", "residual variance",
                     "de-factored Huber sandwich (default)"]:
            T = _latent_T(d.X, mode)
            fdp, power = fdp_and_power(apply_procedure("BH", T), d.nonnull)
            rows.append(dict(noise=noise, n=n, p=p, rep=r, variance=mode, fdp=fdp, power=power,
                             null_T_sd=float(T[~d.nonnull].std())))
    return rows


def summarise(df, keys):
    g = df.groupby(keys, sort=False)
    out = g.agg(
        FDR=("fdp", "mean"),
        FDP_sd=("fdp", "std"),
        FDP_q90=("fdp", lambda x: np.quantile(x, 0.9)),
        power=("power", "mean"),
        null_T_sd=("null_T_sd", "mean"),
        reps=("fdp", "size"),
    ).reset_index()
    out["FDR_se"] = out["FDP_sd"] / np.sqrt(out["reps"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=570)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--variance-ablation", action="store_true")
    ap.add_argument("--delta-sensitivity", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "simulation")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    with ProcessPoolExecutor(a.workers) as ex:
        if a.delta_sensitivity:
            jobs = [("pricing", nz, n, p, a.reps, a.seed) for nz in DELTA_NOISES for (n, p) in SHAPES]
            rows = list(itertools.chain.from_iterable(ex.map(run_delta_sensitivity, jobs)))
            df = pd.DataFrame(rows)
            df.to_csv(a.out / "delta_sensitivity_reps.csv.gz", index=False)
            s = summarise(df, ["design", "noise", "n", "p", "delta"])
            s = s.merge(df.groupby(["design", "noise", "n", "p", "delta"]).flag_rate.mean().reset_index(), how="left")
            s.to_csv(a.out / "delta_sensitivity_summary.csv", index=False)
        elif a.variance_ablation:
            jobs = [(nz, n, p, a.reps, a.seed) for nz in NOISES for (n, p) in SHAPES]
            rows = list(itertools.chain.from_iterable(ex.map(run_variance_ablation, jobs)))
            df = pd.DataFrame(rows)
            df.to_csv(a.out / "variance_ablation_reps.csv", index=False)
            s = summarise(df.assign(), ["noise", "n", "p", "variance"])
            s.to_csv(a.out / "variance_ablation_summary.csv", index=False)
        else:
            jobs = [(ds, nz, n, p, a.reps, a.seed) for ds in DESIGNS for nz in NOISES for (n, p) in SHAPES]
            rows = list(itertools.chain.from_iterable(ex.map(run_config, jobs)))
            df = pd.DataFrame(rows)
            df.to_csv(a.out / "reps.csv.gz", index=False)
            s = summarise(df, ["design", "noise", "n", "p", "method"])
            k = df.dropna(subset=["K_hat"]).groupby(["design", "noise", "n", "p", "method"]).K_hat.agg(
                lambda x: float(np.mean(x == 3)))
            s = s.merge(k.rename("P(K_hat=3)").reset_index(), how="left")
            fr = df.dropna(subset=["flag_rate"]).groupby(["design", "noise", "n", "p", "method"]).flag_rate.mean()
            s = s.merge(fr.reset_index(), how="left")
            s.to_csv(a.out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(s.round(3).to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
