"""Empirical study on the Chen-Zimmermann anomaly zoo.

Three analyses, all written to ``results/empirical/``:

1. ``full``    -- 1975-2025 balanced panel: discoveries by statistic x
                  procedure, per-signal statistics, K sensitivity, tail
                  diagnostics.
2. ``holdout`` -- discover on 1975-2004, then check whether each method's
                  discoveries still earn returns / FF6 alpha in 2005-2025.
3. ``rolling`` -- 120-month windows (n = 120 < p): discoveries over time.

Usage: ``uv run python scripts/run_empirical.py [--cov huber|shrink]``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoofdr.data import balanced_panel, load_anomalies, load_french_factors  # noqa: E402
from zoofdr.multitest import PROCEDURES, apply_procedure  # noqa: E402
from zoofdr.teststats import (  # noqa: E402
    farm_latent,
    farm_observed,
    huber_t,
    naive_t,
    ols_alpha_t,
    pca_adjusted_t,
    sa_farm_latent,
)

FF6 = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]
ALPHA = 0.05
OUT = ROOT / "results" / "empirical"


def compute_stats(X: np.ndarray, F: pd.DataFrame, cov: str, K: int | None = None) -> dict:
    F6 = F[FF6].to_numpy()
    capm = F[["Mkt-RF"]].to_numpy()
    return {
        "naive mean": naive_t(X),
        "Huber mean": huber_t(X),
        "OLS alpha: CAPM": ols_alpha_t(X, capm),
        "OLS alpha: FF6": ols_alpha_t(X, F6),
        "Farm observed: FF6": farm_observed(X, F6),
        "PCA-adjusted (latent)": pca_adjusted_t(X, K=K),
        "FarmTest (latent)": farm_latent(X, K=K, cov_method=cov),
        "FarmTest (residual scale)": farm_latent(X, K=K, cov_method=cov, scale="residual"),
        "SA-FarmTest": sa_farm_latent(X, K=K, cov_method=cov),
    }


def window(wide, fac, start, end):
    panel = balanced_panel(wide, start, end)
    idx = panel.index.intersection(fac.index)
    return panel.loc[idx], fac.loc[idx]


def full_sample(wide, doc, fac, cov):
    panel, F = window(wide, fac, "1975-01", "2025-12")
    X = panel.to_numpy()
    n, p = X.shape
    res = compute_stats(X, F, cov)

    counts = pd.DataFrame(
        {proc: {m: int(apply_procedure(proc, r.T, ALPHA).sum()) for m, r in res.items()} for proc in PROCEDURES}
    )
    counts.index.name = "statistic"
    counts.to_csv(OUT / "full_discoveries.csv")

    meta = doc.set_index("Acronym").reindex(panel.columns)
    per = pd.DataFrame(index=panel.columns)
    per.index.name = "signal"
    per["category"] = meta["Cat.Economic"].values
    per["data"] = meta["Cat.Data"].values
    per["pub_year"] = meta["Year"].values
    per["mean_pct"] = X.mean(0)
    per["skew"] = stats.skew(X)
    per["excess_kurtosis"] = stats.kurtosis(X)
    for m, r in res.items():
        per[f"T[{m}]"] = r.T
        per[f"BH[{m}]"] = apply_procedure("BH", r.T, ALPHA)
    per.to_csv(OUT / "full_per_signal.csv")

    lat = res["FarmTest (latent)"]
    sa = res["SA-FarmTest"]
    per["octile_skew_resid"] = sa.extras["octile_skew"]
    per["octile_skew_shrunk"] = sa.extras["octile_skew_shrunk"]
    per["SA_flagged"] = sa.extras["flagged"]
    per.to_csv(OUT / "full_per_signal.csv")
    k_rows = []
    for K in range(0, 11):
        rl = farm_latent(X, K=K, cov_method=cov)
        rp = pca_adjusted_t(X, K=K)
        k_rows.append(
            dict(K=K, farm_BH=int(apply_procedure("BH", rl.T).sum()), pca_BH=int(apply_procedure("BH", rp.T).sum()),
                 farm_inflation=rl.extras.get("se_inflation", 1.0), explained_share=rl.extras["explained_share"])
        )
    pd.DataFrame(k_rows).to_csv(OUT / "full_K_sensitivity.csv", index=False)

    summary = dict(
        n=n, p=p, start=str(panel.index[0]), end=str(panel.index[-1]),
        K_hat_farm=lat.extras["K"], K_hat_pca=res["PCA-adjusted (latent)"].extras["K"],
        se_inflation_farm=lat.extras.get("se_inflation"),
        explained_share_farm=lat.extras["explained_share"],
        top_eigvals_farm=[float(v) for v in lat.extras["eigvals"][:12]],
        top_eigvals_sample=[float(v) for v in res["PCA-adjusted (latent)"].extras["eigvals"][:12]],
        median_excess_kurtosis=float(np.median(per["excess_kurtosis"])),
        share_kurtosis_gt_3=float(np.mean(per["excess_kurtosis"] > 3)),
        median_abs_skew=float(np.median(np.abs(per["skew"]))),
        sa_n_flagged=sa.extras["n_flagged"],
        sa_flagged=[str(x) for x in per.index[per["SA_flagged"]]],
        sa_js_weight_octile=sa.extras["js_weight_octile"],
        median_abs_octile_skew_resid=float(np.median(np.abs(sa.extras["octile_skew"]))),
        cov_method=cov,
    )
    with open(OUT / "full_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print("full sample", summary["n"], "x", summary["p"], "K_hat", summary["K_hat_farm"])
    print(counts.to_string())
    return panel


def stationary_bootstrap_idx(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary-bootstrap resample of 0..n-1."""
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    for t in range(1, n):
        idx[t] = rng.integers(n) if rng.random() < 1.0 / mean_block else (idx[t - 1] + 1) % n
    return idx


def sharpe(x: np.ndarray) -> float:
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12))


def bootstrap_sharpe_diff(a: np.ndarray, b: np.ndarray, reps: int = 5000, block: float = 6.0, seed: int = 570):
    """Two-sided stationary-bootstrap test of Sharpe(a) - Sharpe(b) on paired months."""
    rng = np.random.default_rng(seed)
    obs = sharpe(a) - sharpe(b)
    diffs = np.empty(reps)
    for r in range(reps):
        i = stationary_bootstrap_idx(len(a), block, rng)
        diffs[r] = sharpe(a[i]) - sharpe(b[i])
    centred = diffs - diffs.mean()
    pval = float(np.mean(np.abs(centred) >= abs(obs)))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return obs, float(lo), float(hi), pval


def holdout(wide, fac, cov, disc=("1975-01", "2004-12"), hold=("2005-01", "2025-12")):
    full = balanced_panel(wide, disc[0], hold[1]).columns
    Pd, Fd = window(wide[full], fac, *disc)
    Ph, Fh = window(wide[full], fac, *hold)
    Xd, Xh = Pd.to_numpy(), Ph.to_numpy()
    res = compute_stats(Xd, Fd, cov)
    h_mean = naive_t(Xh)
    h_ff6 = ols_alpha_t(Xh, Fh[FF6].to_numpy())

    rows = []
    ports = {}
    for m, r in res.items():
        for proc in ("BH", "BY", "|t|>3"):
            D = apply_procedure(proc, r.T, ALPHA)
            sign = np.sign(r.T)
            row = dict(statistic=m, procedure=proc, discoveries=int(D.sum()), p=int(D.size))
            for lab, h in (("mean", h_mean), ("FF6 alpha", h_ff6)):
                signed_t = sign * h.T
                rep = signed_t > 1.96
                row[f"replicate[{lab}] | discovered"] = float(rep[D].mean()) if D.any() else np.nan
                row[f"replicate[{lab}] | not discovered"] = float(rep[~D].mean()) if (~D).any() else np.nan
                row[f"same sign[{lab}] | discovered"] = float((signed_t[D] > 0).mean()) if D.any() else np.nan
            # equal-weight, discovery-signed portfolio of discovered anomalies in the holdout
            if D.any():
                port = (Xh[:, D] * sign[D]).mean(1)
                if proc == "BH":
                    ports[m] = port
                row["holdout EW sd %/mo"] = float(port.std(ddof=1))
                row["holdout EW mean %/mo"] = float(port.mean())
                row["holdout EW Sharpe (ann.)"] = float(port.mean() / port.std(ddof=1) * np.sqrt(12))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "holdout.csv", index=False)
    pd.DataFrame(ports, index=Ph.index.astype(str)).to_csv(OUT / "holdout_portfolios.csv")

    # all-anomaly benchmark: every signal, signed by its discovery-period mean
    all_port = (Xh * np.sign(naive_t(Xd).T)).mean(1)
    tests = []
    for a_name in ("SA-FarmTest", "FarmTest (latent)", "PCA-adjusted (latent)"):
        for b_name, b in [("naive mean", ports["naive mean"]), ("OLS alpha: FF6", ports["OLS alpha: FF6"]),
                          ("all anomalies", all_port)]:
            obs, lo, hi, pval = bootstrap_sharpe_diff(ports[a_name], b)
            tests.append(dict(portfolio=a_name, versus=b_name, sharpe_diff=obs, ci_lo=lo, ci_hi=hi, p_value=pval,
                              mean_diff_pct=float(ports[a_name].mean() - b.mean())))
    tests = pd.DataFrame(tests)
    tests.to_csv(OUT / "holdout_sharpe_tests.csv", index=False)

    # rank agreement between discovery statistic and holdout outcome
    rk = pd.DataFrame(
        {m: {"spearman(T_disc, t_hold mean)": stats.spearmanr(r.T, h_mean.T).statistic,
             "spearman(T_disc, t_hold FF6)": stats.spearmanr(r.T, h_ff6.T).statistic} for m, r in res.items()}
    ).T
    rk.to_csv(OUT / "holdout_rank_agreement.csv")
    base = dict(p=int(Xd.shape[1]), n_disc=int(Xd.shape[0]), n_hold=int(Xh.shape[0]),
                holdout_share_mean_t_gt_1_96=float(np.mean(np.sign(naive_t(Xd).T) * h_mean.T > 1.96)),
                holdout_share_ff6_t_gt_1_96=float(np.mean(np.sign(naive_t(Xd).T) * h_ff6.T > 1.96)),
                K_hat_disc=res["FarmTest (latent)"].extras["K"])
    with open(OUT / "holdout_summary.json", "w") as fh:
        json.dump(base, fh, indent=2)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(df.round(3).to_string(index=False))
        print(rk.round(3))
        print(tests.round(3).to_string(index=False))
    print(base)


def holdout_splits(wide, fac, cov, last_disc_years=(1994, 1999, 2004, 2009)):
    """Repeat the holdout exercise for several discovery/holdout split years."""
    rows = []
    for y in last_disc_years:
        disc, hold = ("1975-01", f"{y}-12"), (f"{y + 1}-01", "2025-12")
        cols = balanced_panel(wide, disc[0], hold[1]).columns
        Pd, Fd = window(wide[cols], fac, *disc)
        Ph, _ = window(wide[cols], fac, *hold)
        Xd, Xh = Pd.to_numpy(), Ph.to_numpy()
        res = compute_stats(Xd, Fd, cov)
        h_mean = naive_t(Xh)
        ports = {}
        for m, r in res.items():
            D = apply_procedure("BH", r.T, ALPHA)
            sign = np.sign(r.T)
            if D.any():
                ports[m] = (Xh[:, D] * sign[D]).mean(1)
            rep = sign * h_mean.T > 1.96
            rows.append(dict(split=y, p=Xd.shape[1], n_disc=Xd.shape[0], n_hold=Xh.shape[0], statistic=m,
                             discoveries=int(D.sum()),
                             replicate_disc=float(rep[D].mean()) if D.any() else np.nan,
                             replicate_not=float(rep[~D].mean()) if (~D).any() else np.nan,
                             holdout_sharpe=sharpe(ports[m]) if m in ports else np.nan,
                             holdout_mean=float(ports[m].mean()) if m in ports else np.nan))
        for m in ("SA-FarmTest", "FarmTest (latent)", "PCA-adjusted (latent)"):
            if m in ports and "naive mean" in ports:
                obs, lo, hi, pval = bootstrap_sharpe_diff(ports[m], ports["naive mean"], reps=2000)
                rows.append(dict(split=y, statistic=m, versus="naive mean", sharpe_diff=obs,
                                 ci_lo=lo, ci_hi=hi, p_value=pval))
    df = pd.DataFrame(rows)
    tests = df[df["versus"].notna()][["split", "statistic", "versus", "sharpe_diff", "ci_lo", "ci_hi", "p_value"]]
    tests.to_csv(OUT / "holdout_splits_sharpe_tests.csv", index=False)
    df = df[df["versus"].isna()].drop(columns=["versus", "sharpe_diff", "ci_lo", "ci_hi", "p_value"])
    df.to_csv(OUT / "holdout_splits.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.round(3).to_string(index=False))
        print(tests.round(3).to_string(index=False))


def rolling(wide, fac, cov, length=120, step=12):
    starts = pd.period_range("1975-01", "2025-12", freq="M")
    rows = []
    for i in range(0, len(starts) - length + 1, step):
        s, e = starts[i], starts[i + length - 1]
        P, F = window(wide, fac, str(s), str(e))
        if P.shape[0] < length:
            continue
        X = P.to_numpy()
        res = compute_stats(X, F, cov)
        row = dict(start=str(s), end=str(e), n=X.shape[0], p=X.shape[1], K_hat=res["FarmTest (latent)"].extras["K"],
                   SA_flagged=res["SA-FarmTest"].extras["n_flagged"])
        for m, r in res.items():
            row[m] = int(apply_procedure("BH", r.T, ALPHA).sum())
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rolling.csv", index=False)
    with pd.option_context("display.width", 250):
        print(df.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cov", default="shrink", choices=["huber", "shrink"],
                    help="robust covariance estimator for FarmTest (default chosen from the simulation study)")
    ap.add_argument("--only", choices=["full", "holdout", "splits", "rolling"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    wide, doc = load_anomalies()
    fac = load_french_factors()
    if a.only in (None, "full"):
        full_sample(wide, doc, fac, a.cov)
    if a.only in (None, "holdout"):
        holdout(wide, fac, a.cov)
    if a.only in (None, "splits"):
        holdout_splits(wide, fac, a.cov)
    if a.only in (None, "rolling"):
        rolling(wide, fac, a.cov)


if __name__ == "__main__":
    main()
