"""Render every figure in ``figures/`` from the CSV/JSON results.

Usage: ``uv run python scripts/make_figures.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"

# Fixed categorical order (validated palette); a method keeps its colour in every figure.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

SIM_METHODS = {
    "naive + BH": PALETTE[0],
    "huber + BH": PALETTE[3],
    "PCA-adjusted + BH": PALETTE[2],
    "FarmTest (latent) + BH": PALETTE[1],
    "OLS observed (all factors) + BH": PALETTE[6],
    "OLS observed (1 of 3 factors) + BH": PALETTE[4],
    "FarmTest (latent, residual scale) + BH": PALETTE[5],
    "SA-FarmTest (skew-adaptive) + BH": PALETTE[7],
}
EMP_METHODS = {
    "naive mean": PALETTE[0],
    "Huber mean": PALETTE[3],
    "OLS alpha: CAPM": PALETTE[4],
    "OLS alpha: FF6": PALETTE[6],
    "PCA-adjusted (latent)": PALETTE[2],
    "FarmTest (latent)": PALETTE[1],
}


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
    })


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def sim_metric_grid(summary: pd.DataFrame, design: str, metric: str, ref: float | None, fname: str, xlabel: str):
    noises = ["gaussian", "t3", "contaminated", "lognormal", "mixed"]
    shapes = [(120, 200), (360, 400)]
    methods = [m for m in SIM_METHODS if m in set(summary[summary.design == design].method)]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), sharey=True)
    for ax, noise in zip(axes, noises):
        sub = summary[(summary.design == design) & (summary.noise == noise)]
        y = np.arange(len(methods))[::-1]
        for k, (n, p) in enumerate(shapes):
            s = sub[(sub.n == n) & (sub.p == p)].set_index("method").reindex(methods)
            marker = "o" if k == 0 else "D"
            fill = [SURFACE if k == 0 else SIM_METHODS[m] for m in methods]
            ax.scatter(s[metric], y + (0.15 if k == 0 else -0.15), s=42, marker=marker,
                       c=fill, edgecolors=[SIM_METHODS[m] for m in methods], linewidths=1.8, zorder=3,
                       label=f"n={n}, p={p}")
            if metric == "FDR":
                ax.errorbar(s[metric], y + (0.15 if k == 0 else -0.15), xerr=1.96 * s["FDR_se"], fmt="none",
                            ecolor=INK2, elinewidth=0.8, zorder=2)
        if ref is not None:
            ax.axvline(ref, color=INK2, lw=1, ls="--")
        ax.set_title(f"{noise} noise")
        ax.set_xlabel(xlabel)
        ax.set_yticks(np.arange(len(methods))[::-1])
        ax.set_yticklabels(methods)
        if metric == "FDR":
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xlim(-0.005, 1.05)
            ax.set_xticks([0, 0.05, 0.1, 0.5, 1.0])
            ax.set_xticklabels(["0", ".05", ".1", ".5", "1"])
        else:
            ax.set_xlim(-0.02, 1.02)
    from matplotlib.lines import Line2D
    size_handles = [
        Line2D([], [], marker="o", ls="", mfc=SURFACE, mec=INK2, mew=1.8, ms=7, label="n=120, p=200 (open)"),
        Line2D([], [], marker="D", ls="", mfc=INK2, mec=INK2, ms=6, label="n=360, p=400 (filled)"),
    ]
    axes[0].legend(handles=size_handles, loc="lower left", bbox_to_anchor=(0, -0.42), ncol=2)
    fig.suptitle(f"{'Dependence' if design == 'dependence' else 'Asset-pricing'} design: {xlabel}",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, fname)


def fdp_dispersion(reps: pd.DataFrame):
    methods = ["naive + BH", "huber + BH", "PCA-adjusted + BH", "FarmTest (latent) + BH",
               "SA-FarmTest (skew-adaptive) + BH"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.4), sharey=True)
    for ax, noise in zip(axes, ["gaussian", "t3", "contaminated", "lognormal", "mixed"]):
        sub = reps[(reps.design == "dependence") & (reps.noise == noise) & (reps.n == 120) & (reps.p == 200)]
        data = [sub[sub.method == m].fdp.to_numpy() for m in methods]
        bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=True,
                        flierprops=dict(marker="o", markersize=3, markeredgecolor=INK2, alpha=0.5),
                        medianprops=dict(color=INK, lw=1.5))
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor(SIM_METHODS[m])
            patch.set_alpha(0.55)
            patch.set_edgecolor(SIM_METHODS[m])
        ax.axvline(0.05, color=INK2, lw=1, ls="--")
        ax.set_yticks(range(1, len(methods) + 1))
        ax.set_yticklabels(methods)
        ax.set_title(f"{noise} noise")
        ax.set_xlabel("false discovery proportion (per replication)")
    fig.suptitle("FDP is far more variable without factor adjustment (dependence design, n=120, p=200)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_fdp_dispersion.png")


def variance_ablation(v: pd.DataFrame):
    modes = list(dict.fromkeys(v.variance))
    colors = [PALETTE[7], PALETTE[3], PALETTE[0], PALETTE[1]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    short = {"gaussian": "Gauss", "t3": "t3", "lognormal": "lognorm", "contaminated": "contam.", "mixed": "mixed"}
    labels = [f"{short[r.noise]}\n{r.n}x{r.p}" for r in v.drop_duplicates(["noise", "n", "p"]).itertuples()]
    x = np.arange(len(labels))
    w = 0.2
    for ax, metric, ref, xl in [(axes[0], "null_T_sd", 1.0, "SD of null test statistics"),
                                (axes[1], "FDR", 0.05, "FDR (BH at 5%)")]:
        for k, (mode, c) in enumerate(zip(modes, colors)):
            s = v[v.variance == mode]
            ax.bar(x + (k - 1.5) * w, s[metric], width=w - 0.03, color=c, label=mode)
        ax.axhline(ref, color=INK2, lw=1, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylabel(xl)
        ax.grid(axis="x", visible=False)
        if metric == "null_T_sd":
            ax.set_ylim(0.85, max(1.5, v[metric].max() + 0.05))
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Ablation: how the idiosyncratic variance is estimated decides FDR calibration",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_variance_ablation.png")


def delta_sensitivity(d: pd.DataFrame):
    cells = [("lognormal", PALETTE[7]), ("mixed", PALETTE[1]), ("contaminated", PALETTE[2]), ("t3", PALETTE[0])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, metric, ref, lab in [(axes[0], "FDR", 0.05, "FDR (BH 5%)"), (axes[1], "power", None, "power"),
                                 (axes[2], "flag_rate", None, "share of assets flagged")]:
        for noise, c in cells:
            for (n, p), ls in [((120, 200), "--"), ((360, 400), "-")]:
                s = d[(d.design == "pricing") & (d.noise == noise) & (d.n == n)].sort_values("delta")
                ax.plot(s.delta, s[metric], ls, color=c, marker="o", ms=4, lw=1.6,
                        label=f"{noise}, n={n}" if metric == "FDR" else None)
        if ref is not None:
            ax.axhline(ref, color=INK2, lw=1, ls=":")
        ax.axvline(0.15, color=INK2, lw=0.8)
        ax.set_xlabel("threshold delta on |shrunk octile skewness|")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("SA-FarmTest threshold sensitivity, asset-pricing design (solid n=360, dashed n=120, default 0.15)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig10_delta_sensitivity.png")


def skew_diagnostic(per: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.axvspan(-0.15, 0.15, color=GRID, alpha=0.6, lw=0)
    ax.scatter(per["octile_skew_resid"], per["skew"], s=22, color=PALETTE[0], edgecolors=SURFACE, linewidths=1,
               zorder=3, label="anomaly residuals (raw octile skew)")
    ax.scatter(per["octile_skew_shrunk"], per["skew"], s=10, color=PALETTE[1], zorder=3,
               label="after James-Stein shrinkage")
    ax.axvline(0.52, color=PALETTE[7], lw=1.5, ls="--")
    ax.text(0.50, ax.get_ylim()[1] * 0.85, "simulated skewed noise\n(log-normal), octile 0.52", color=INK2,
            fontsize=7.5, ha="right")
    ax.text(0.0, ax.get_ylim()[0] * 0.9, "no-switch band |q| < 0.15", color=INK2, fontsize=7.5, ha="center")
    ax.set_xlim(-0.3, 0.6)
    ax.set_xlabel("octile skewness of de-factored residuals")
    ax.set_ylabel("moment skewness of raw returns")
    ax.set_title("Anomaly skewness lives in the tails, not the body")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig9_skew_diagnostic.png")


def tails_and_scree(per: pd.DataFrame, summ: dict):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    ax.hist(per["excess_kurtosis"].clip(upper=40), bins=30, color=PALETTE[0], edgecolor=SURFACE, linewidth=1.5)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_xlabel("excess kurtosis of monthly long-short return (clipped at 40)")
    ax.set_ylabel("number of anomalies")
    ax.set_title(f"Heavy tails: median {summ['median_excess_kurtosis']:.1f}, "
                 f"{100 * summ['share_kurtosis_gt_3']:.0f}% above 3")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    e_r = np.array(summ["top_eigvals_farm"])
    e_s = np.array(summ["top_eigvals_sample"])
    k = np.arange(1, len(e_r) + 1)
    ax.plot(k, e_s, "-o", color=PALETTE[2], ms=5, label="sample covariance")
    ax.plot(k, e_r, "-D", color=PALETTE[1], ms=5, label=f"robust covariance ({summ['cov_method']})")
    ax.axvline(summ["K_hat_farm"] + 0.5, color=INK2, lw=1, ls="--")
    ax.text(summ["K_hat_farm"] + 0.6, ax.get_ylim()[1] * 0.9, f"eigenvalue-ratio K = {summ['K_hat_farm']}",
            color=INK2, fontsize=8)
    ax.set_yscale("log")
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("eigenvalue (log scale)")
    ax.set_title("Factor structure of the anomaly zoo, 1975-2025")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig5_tails_and_scree.png")


def t_scatter(per: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    x, y = per["T[naive mean]"], per["T[FarmTest (latent)]"]
    bx, by = per["BH[naive mean]"], per["BH[FarmTest (latent)]"]
    groups = [
        ("both discover", bx & by, PALETTE[0]),
        ("naive only (explained by latent factors)", bx & ~by, PALETTE[1]),
        ("FarmTest only", ~bx & by, PALETTE[2]),
        ("neither", ~bx & ~by, "#a3a29b"),
    ]
    for lab, mask, c in groups:
        ax.scatter(x[mask], y[mask], s=26, color=c, edgecolors=SURFACE, linewidths=1.2, label=f"{lab} ({mask.sum()})",
                   zorder=3)
    lim = [min(x.min(), y.min()) - 0.5, max(x.max(), y.max()) + 0.5]
    ax.plot(lim, lim, color=GRID, lw=1, zorder=1)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(0, color=INK2, lw=0.8)
    offsets = [(8, 6), (8, -10), (-40, -12), (8, 0)]
    for (_, r), off in zip(per.assign(gap=(x - y)).sort_values("gap", ascending=False).head(4).iterrows(), offsets):
        ax.annotate(r.name, (r["T[naive mean]"], r["T[FarmTest (latent)]"]), fontsize=7, color=INK2,
                    xytext=off, textcoords="offset points",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel("naive t-statistic (mean return)")
    ax.set_ylabel("FarmTest statistic (alpha vs latent factors)")
    ax.set_title("Which anomalies are explained by the zoo's own factors?")
    ax.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig6_naive_vs_farmtest.png")


def holdout_figure(splits: pd.DataFrame, tests: pd.DataFrame):
    methods = [m for m in EMP_METHODS if m in set(splits.statistic)]
    years = sorted(splits.split.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    w = 0.8 / len(methods)
    x = np.arange(len(years))
    for k, m in enumerate(methods):
        s = splits[splits.statistic == m].set_index("split").reindex(years)
        lift = s.replicate_disc - s.replicate_not
        axes[0].bar(x + (k - (len(methods) - 1) / 2) * w, lift, width=w - 0.02, color=EMP_METHODS[m], label=m)
        axes[1].plot(x, s.holdout_sharpe, "-o", color=EMP_METHODS[m], ms=5, label=m)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].set_ylabel("replication rate: discovered minus not")
    axes[0].set_title("Do a method's discoveries keep working out of sample?")
    axes[1].set_ylabel("annualised Sharpe, holdout")
    axes[1].set_title("Equal-weight portfolio of each method's discoveries")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"discover to {y}\nhold {y + 1}-2025" for y in years], fontsize=7.5)
    axes[0].grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig7_holdout.png")


def rolling_figure(roll: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = pd.PeriodIndex(roll["end"], freq="M").to_timestamp()
    for m in ["naive mean", "OLS alpha: CAPM", "OLS alpha: FF6", "PCA-adjusted (latent)", "FarmTest (latent)"]:
        ax.plot(x, roll[m] / roll["p"], color=EMP_METHODS[m], label=m)
    ax.set_ylabel("share of anomalies discovered (BH 5%)")
    ax.set_xlabel("end of 120-month window (p > n in every window)")
    ax.set_title("Discoveries in rolling 10-year windows collapse after 2000")
    ax.set_ylim(0, 1)
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    fig.tight_layout()
    save(fig, "fig8_rolling.png")


def main():
    style()
    sim = RES / "simulation"
    if (sim / "summary.csv").exists():
        s = pd.read_csv(sim / "summary.csv")
        for design in ("dependence", "pricing"):
            sim_metric_grid(s, design, "FDR", 0.05, f"fig1_{design}_fdr.png", "FDR (mean FDP)")
            sim_metric_grid(s, design, "power", None, f"fig2_{design}_power.png", "power")
        fdp_dispersion(pd.read_csv(sim / "reps.csv.gz"))
    if (sim / "delta_sensitivity_summary.csv").exists():
        delta_sensitivity(pd.read_csv(sim / "delta_sensitivity_summary.csv"))
    if (sim / "variance_ablation_summary.csv").exists():
        variance_ablation(pd.read_csv(sim / "variance_ablation_summary.csv"))
    emp = RES / "empirical"
    if (emp / "full_per_signal.csv").exists():
        per = pd.read_csv(emp / "full_per_signal.csv", index_col=0)
        for c in [c for c in per.columns if c.startswith("BH[")]:
            per[c] = per[c].astype(bool)
        summ = json.loads((emp / "full_summary.json").read_text())
        tails_and_scree(per, summ)
        if "octile_skew_resid" in per.columns:
            skew_diagnostic(per)
        t_scatter(per)
    if (emp / "holdout_splits.csv").exists():
        holdout_figure(pd.read_csv(emp / "holdout_splits.csv"), pd.read_csv(emp / "holdout_splits_sharpe_tests.csv"))
    if (emp / "rolling.csv").exists():
        rolling_figure(pd.read_csv(emp / "rolling.csv"))


if __name__ == "__main__":
    sys.exit(main())
