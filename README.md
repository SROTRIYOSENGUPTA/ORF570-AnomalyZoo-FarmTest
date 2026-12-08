# Which Anomalies Survive? Factor-Adjusted Robust Multiple Testing on the Equity Anomaly Zoo

**ORF 570: Statistical Machine Learning. Course project, Princeton University.**

Finance research has published hundreds of return predictors ("anomalies").
Testing all of them at once is a large-scale multiple-testing problem with
two features that break textbook procedures:

1. **Strong dependence.** Anomaly returns share a few common factors, so the
   test statistics are highly correlated. The Benjamini–Hochberg procedure
   still controls the FDR on average under positive dependence, but the
   realised false discovery *proportion* becomes very unstable, and power is
   lost to common noise.
2. **Heavy tails.** 71% of the anomaly long-short portfolios studied here have
   excess kurtosis above 3. Sample means and covariances are fragile.

This project implements **FarmTest** (factor-adjusted robust multiple
testing; Fan, Ke, Sun & Zhou, 2019) from scratch. It combines tuning-free
adaptive Huber estimation with latent-factor adjustment. The project then
studies the method in a controlled simulation and on the 212 predictors of
the Chen–Zimmermann *Open Source Asset Pricing* release, with a strict
discovery → holdout evaluation.

The full write-up, with every number and figure, is in
**[REPORT.md](REPORT.md)**.

## Research questions

| # | Question | Where |
|---|---|---|
| RQ1 | Under factor dependence and heavy tails, which tests control FDR, keep FDP stable, and keep power? | simulation, §4 |
| RQ2 | Which ingredient matters: robustness, factor adjustment, or both? (2×2 ablation) | simulation + empirical |
| RQ3 | How many published anomalies have alpha relative to (a) nothing, (b) CAPM/FF6, (c) the zoo's own latent factors? | empirical, §5.1 |
| RQ4 | Do a method's discoveries *keep working* out of sample? | holdout, §5.2 |
| RQ5 | How does the discovery rate evolve in high-dimensional rolling windows (n = 120 < p ≈ 200)? | rolling, §5.3 |

## Method in one paragraph

Model the T × p panel of anomaly returns as `X_t = α + B(λ + f_t) + ε_t`,
with sparse α. The steps:
1. Estimate a robust covariance by element-wise truncation and take
   loadings `B̂` from its top-K eigenvectors, with K from the
   eigenvalue-ratio estimator.
2. De-factor the data with cross-sectional regressions on `B̂`.
3. Estimate each de-factored mean with a **tuning-free adaptive Huber**
   M-estimator, where τ solves Σ min(r², τ²)/τ² = log(np).
4. Recover `λ + f̄` by a **Huber cross-sectional regression** of those means
   on `B̂`, so the few large alphas do not contaminate it.
5. Test `T_j = (m̂_j − b̂_j′ f̂) / se_j` with Benjamini–Hochberg.

The simulation study shows two calibration details are essential:
- `se_j` must be the **Huber sandwich variance** of the de-factored series.
  Huber second moments, or `Σ̂_jj − ‖b̂_j‖²`, over-disperse the null and
  multiply the FDR, while the plain residual variance is valid but wastes
  all the power robustness buys.
- `se_j` needs a **`(1 + f̂′S_f⁻¹f̂)` correction** for loading-estimation
  error when factors earn premia.

## Headline results

| | |
|---|---|
| Simulation, priced factors | naive BH: **95% FDR**; omitting 2 of 3 observed factors: 77–94% FDR; FarmTest: 5–9% |
| Simulation, gross outliers, n = 120 | power **0.99** (FarmTest) vs 0.77 (least-squares factor adjustment) vs 0.12 (naive) |
| Anomaly zoo, 1975–2025 | alpha vs latent factors: **90 / 158** (naive means 119, FF6 alphas 123) |
| Discover 1975–2004 → hold out 2005–2025 | FarmTest-selected portfolio Sharpe **+0.64 over naive** (bootstrap *p* = 0.012), from lower volatility |
| Known failure mode | strongly skewed noise: every latent-adjusted test over-rejects at n ≤ 360 |

## Repository layout

```
zoofdr/                  library (numpy/scipy only)
  huber.py               adaptive Huber mean, Huber regression, robust covariance
  factors.py             eigenvalue-ratio K, PCA loadings
  teststats.py           naive / Huber / OLS-alpha / Farm-observed / PCA-adjusted / FarmTest statistics
  multitest.py           BH, Storey-BH, BY, Bonferroni, Holm, |t|>3, FDP/power
  simulate.py            dependence and asset-pricing data-generating processes
  data.py                Open Source Asset Pricing + Ken French factor loaders (cached in data/)
scripts/
  run_simulation.py      Monte Carlo study (+ --variance-ablation)
  run_empirical.py       full-sample, holdout, split-robustness, rolling analyses
  make_figures.py        every figure in figures/
results/                 CSV/JSON outputs that the report cites
figures/                 PNG figures
tests/                   pytest suite (21 tests)
```

## Reproducing

```bash
uv sync --dev
uv run pytest -q
uv run python scripts/run_simulation.py --reps 200          # ~10-20 min on 10 cores
uv run python scripts/run_simulation.py --variance-ablation --reps 100
uv run python scripts/run_empirical.py                      # downloads data on first run
uv run python scripts/make_figures.py
```

The anomaly returns come from the `openassetpricing` package (Chen &
Zimmermann), and the Fama–French factors come from Kenneth French's data
library. Both are downloaded on first use into `data/` and are not
committed.

## Data and licence notes

The raw data belong to their providers. This repository contains only
code, derived summary statistics (`results/`) and figures.
