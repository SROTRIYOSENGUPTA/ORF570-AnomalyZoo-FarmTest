# Which Anomalies Survive? Factor-Adjusted Robust Multiple Testing on the Equity Anomaly Zoo

*ORF 570: Statistical Machine Learning. Course project report.*

## Abstract

Testing hundreds of published stock-return predictors at once is a
large-scale multiple-testing problem under **strong cross-sectional
dependence** and **heavy tails**. We implement factor-adjusted robust
multiple testing (FarmTest; Fan, Ke, Sun & Zhou, 2019) from first
principles: tuning-free adaptive Huber estimation, a truncation-based
robust covariance, eigenvalue-ratio factor selection, and a Huber
cross-sectional regression for the factor mean. We evaluate it in a
Monte Carlo study (2 designs × 4 noise laws × 2 sizes, 200 replications)
and on the anomaly long-short portfolios of the Chen–Zimmermann *Open
Source Asset Pricing* release (1975–2025).

**(i) Calibration and power.** In finite samples the method holds its
nominal FDR only if the scale is the *sandwich variance of the Huber
estimator applied to de-factored data*, and if the standard error carries a
`(1 + f̄′S_f⁻¹f̄)` correction when factors earn premia. Huber estimates of
second moments over-disperse the null statistics (SD up to 1.5) and
multiply the FDR. With both fixes, FarmTest controls FDR at 4–9% under
Gaussian, t₃ and gross-outlier noise. Its power under outliers is 0.99,
against 0.77 for least-squares factor adjustment and 0.12 for naive tests.
When factors are priced, naive tests have an FDR of 95%.
**(ii) Discoveries.** Against the zoo's own four latent factors, 90 of 158
anomalies keep a significant alpha (BH, 5%), compared with 119 by naive
mean tests and 123 by Fama–French-6 alphas. Momentum and value variants are
the main casualties. **(iii) Replication.** In a discovery → holdout
design, latent-factor-adjusted discoveries replicate more often than the
anomalies they reject in every split year. Their equal-weight portfolio
earns a significantly higher holdout Sharpe ratio than naive or FF6
selections (+0.64 vs naive, bootstrap *p* = 0.012, 2005–2025 holdout). The
source is lower volatility, not higher mean return. **Limitation:** under
strongly skewed noise every latent-factor method, robust or not,
over-rejects at these sample sizes.

---

## 1. Problem

For anomalies *j = 1..p* observed over months *t = 1..n*, let `X_tj` be
the monthly return of the anomaly's long-short portfolio. We test

```
H0_j : α_j = 0,    j = 1, ..., p,     with   X_t = α + B(λ + f_t) + ε_t,
```

where `B` (p × K) are loadings on K pervasive factors, `λ` is the factor risk
premium, `f_t` are mean-zero factor shocks, and `α` is sparse. Two
textbook approaches each fail on one front:

* **Naive mean tests + BH** test `E X_j = α_j + b_j′λ`. Factor premia
  masquerade as alpha, and the common shocks `B f_t` make the statistics
  strongly dependent. BH's FDR is still controlled in expectation under
  positive dependence, but the *realised* FDP becomes very dispersed and
  power is lost to common noise (Fan, Han & Gu, 2012).
* **Observed-factor alphas (CAPM / FF6)** fix both problems only if the
  factor list is right. Fifty years of anomaly research suggest it is not.

FarmTest takes the factors from the data. It also estimates everything with
Huber-type losses, because the panel is heavy-tailed: 71% of the anomalies
have excess kurtosis above 3, the median is 4.6 and the 90th percentile is
13 (Figure 5, left).

## 2. Method

All estimators are implemented in `zoofdr/` with numpy and scipy only.

**Tuning-free adaptive Huber mean.** For each column, alternate between the
Huber M-estimate of location and the robustification parameter τ that
solves `Σ_i min(r_i², τ²)/τ² = z`, with `z = log(np)` (Wang, Zheng, Zhou &
Zhou, 2021). For light tails this gives `τ ≈ σ √(n / log(np))`, the rate
used in FarmTest's theory. The location solve uses exact Newton steps on
the piecewise-linear Huber score.

**Robust covariance.** The default is element-wise truncation of centred
data at `s_j (n/log p)^{1/4}` (s = MAD scale), followed by the sample
covariance (the shrinkage principle of Fan, Wang & Zhu, 2021). The
alternative is element-wise Huber estimates of `E[X_j X_k]` with
`τ_jk = s_j s_k √(n / log p²)`. Its eigen-structure is noisier: it recovers
the true K in only 55–90% of heavy-tailed replications at n = 120, against
100% for truncation, and its FDR suffers accordingly (§4.1).

**Number of factors.** `K̂ = argmax_k λ_k/λ_{k+1}` over k ≤ 10, the
eigenvalue-ratio estimator (Lam & Yao, 2012; Ahn & Horenstein, 2013).

**Factor adjustment and test statistic.**
1. Take loadings `B̂ = [√λ_1 v_1, …, √λ_K v_K]` from the robust covariance.
2. Recover demeaned factor realisations `ĝ_t` by cross-sectional least
   squares of `X_t − μ̂` on `B̂`.
3. De-factor the data: `Y_t = X_t − B̂ĝ_t`, so `Y_tj ≈ α_j + b_j′(λ + f̄) + ε_tj`.
4. Take a tuning-free Huber mean `m̂_j` of each de-factored series.
5. Recover `λ + f̄` by a **Huber regression of m̂ on B̂ across anomalies**.
   Because α is sparse, the few large alphas fall in the Huber loss's
   linear region and do not pull the estimate.
6. Form

```
T_j = (m̂_j − b̂_j′ f̂) / se_j,
se_j² = (1 + f̂′ S_g⁻¹ f̂) · [ mean ψ_τ(r_j)² / (mean 1{|r_j| ≤ τ})² ] / n,
```

where `r_j = Y_j − m̂_j`. Then apply Benjamini–Hochberg at 5%.

**Two calibration details, both established by simulation.**

1. *Scale: use the sandwich of the estimator actually used.* There are
   three tempting alternatives, and all fail (Figure 4,
   `variance_ablation_summary.csv`):
   - `Σ̂_jj − ‖b̂_j‖²` subtracts two biased quantities. Because the
     idiosyncratic variance is a small part of the total, this amplifies
     the relative error. Null SD 1.02–1.29.
   - A Huber estimate of `E[r²]` estimates a truncated moment and is biased
     downward under heavy tails. Null SD up to 1.53, FDR up to 0.61.
   - The plain residual variance is valid but *conservative* under
     outliers (null SD 0.94). It includes the outliers that the Huber mean
     ignores, so robustness buys no power.

   The sandwich `E ψ² / (E ψ′)²` is the asymptotic variance of the Huber
   location estimate itself. Applied to *de-factored* data, so that the
   estimator and its variance refer to the same series, it gives null SD
   1.007–1.022 under Gaussian, t₃ and contaminated noise. (Applying it to a
   Huber mean of the raw, factor-laden series gives null SD ≈ 1.24 under
   contamination, because that estimator's variance is not the residual
   sandwich.)
2. *Premium inflation.* FarmTest's setting has `E f_t = 0`, so `f̄ =
   O_p(n^{-1/2})`. With priced factors, `f̂ ≈ λ` is O(1), and the error in
   `b̂_j` (itself `O_p(n^{-1/2})`) is multiplied by it when forming `α̂_j`.
   The result is the familiar intercept-variance factor
   `1 + λ′Σ_f⁻¹λ` from time-series regressions. Without it the null SD was
   ≈ 1.17 in the pricing design. On the anomaly data the factor is 1.12
   (K̂ = 4).

`farm_latent(scale="residual")` keeps the FarmTest-paper form (Huber mean
of the raw data, residual variance) as a conservative variant. Both are
reported.

**Comparison statistics (2 × 2 ablation).**

|  | no factor adjustment | observed factors | latent factors |
|---|---|---|---|
| least squares | naive mean *t* | OLS alpha (CAPM, FF6) | PCA-adjusted |
| Huber | Huber mean (sandwich) | Farm-observed (Huber regression, sandwich) | **FarmTest** |

Procedures: BH, Storey-BH, Benjamini–Yekutieli (valid under arbitrary
dependence), Bonferroni, Holm, and the |t| > 3 hurdle of Harvey, Liu &
Zhu (2016).

## 3. Data

* **Anomalies:** long-short portfolios of the 212 predictors in the
  Chen & Zimmermann (2022) Open Source Asset Pricing release, constructed
  as in each original paper (`op` implementation), monthly, in percent.
  They are already signed so that the original paper's predicted direction
  is long. We use balanced panels: 158 signals with complete data over
  1975-01 to 2025-12 (n = 612). Rolling windows use every signal that is
  complete within the window (p = 162–210).
* **Observed factors:** Fama–French five factors plus momentum (FF6), from
  Kenneth French's data library.

## 4. Simulation study

**Design** (`zoofdr/simulate.py`, `scripts/run_simulation.py`). K = 3
factors with loadings `U(−√3, √3)`, 5% non-nulls with effect ±0.35
(unit-variance noise), BH at 5%, and 200 replications per cell. Sizes are
(n, p) = (120, 200) and (360, 400), so p > n in both. Four noise laws:
- Gaussian;
- t₃ (heavy tails, finite variance);
- centred log-normal (skewness ≈ 6);
- contaminated: 2% of entries drawn from a 10×-wider component, a
  gross-error model for data errors and jumps.

The **dependence design** (`E f = 0`) is FarmTest's setting: every method
tests the same hypothesis and only dependence differs. The **pricing
design** adds premia `λ = (0.5, 0.3, 0.2)` and tests α. Observed-factor
methods receive either all three factors or only the first, to mimic an
omitted factor. Full tables: `results/simulation/summary.csv`; figures 1–4.

### 4.1 Results

**FDR (mean FDP), BH 5%.** Each cell shows n = 120 / n = 360.

| method | Gauss | t₃ | contaminated | log-normal |
|---|---|---|---|---|
| *dependence design* | | | | |
| naive | .051 / .033 | .027 / .032 | .022 / .027 | .055 / .049 |
| PCA-adjusted (least squares) | .069 / .052 | .044 / .046 | .031 / .027 | .283 / .158 |
| **FarmTest** | .068 / .052 | .046 / .049 | .056 / .043 | .563 / .294 |
| FarmTest, residual scale | .069 / .052 | .039 / .045 | .025 / .022 | .288 / .160 |
| *pricing design* | | | | |
| naive | .947 / .949 | .947 / .949 | .947 / .949 | .947 / .949 |
| OLS alpha, 1 of 3 factors | .771 / .943 | .766 / .945 | .785 / .944 | .771 / .944 |
| OLS alpha, all factors | .055 / .050 | .046 / .041 | .038 / .032 | .244 / .117 |
| PCA-adjusted | .055 / .054 | .054 / .043 | .045 / .032 | .248 / .119 |
| **FarmTest** | .069 / .054 | .062 / .048 | .092 / .056 | .493 / .217 |
| FarmTest, Huber covariance | .121 / .067 | .146 / .066 | .196 / .103 | .532 / .228 |

**Power, n = 120** (at n = 360 every factor-adjusted method is at 0.98–1.00).

| method | dep. Gauss | dep. t₃ | dep. contam. | pricing t₃ | pricing contam. |
|---|---|---|---|---|---|
| naive | 0.12 | 0.12 | 0.12 | 0.62 | 0.64 |
| Huber mean (no factors) | 0.12 | 0.12 | 0.15 | 0.62 | 0.65 |
| PCA-adjusted (least squares) | 0.75 | 0.80 | 0.77 | 0.62 | 0.64 |
| FarmTest, residual scale | 0.75 | 0.80 | 0.76 | 0.61 | 0.61 |
| **FarmTest** | 0.75 | **0.89** | **0.99** | **0.70** | **0.94** |

**FDP variability** (dependence design, Gaussian, n = 120): the SD of the
realised FDP is 0.175 for naive + BH against 0.084 for FarmTest (Figure 3).
Naive BH controls the *average* FDP, but any single application can be far
off.

### 4.2 What the simulation says

1. **Factor adjustment is the first-order effect.** In the dependence
   design it raises power from 0.12 to 0.75 at n = 120 and halves the FDP
   dispersion. In the pricing design it is the difference between 95%
   false discoveries and nominal control. Leaving out two of three
   observed factors is almost as bad as using none (FDR 0.77–0.94).
   Latent factors need no factor list.
2. **Robustness alone does nothing; robustness after factor adjustment
   pays.** Huber means without factor adjustment have the same power as
   naive tests, because common-factor noise dominates. Once the factors
   are removed, the idiosyncratic tails dominate the noise, and the
   sandwich-scaled Huber test gains 0.09 power under t₃ and 0.22–0.30
   under gross outliers, at the same FDR.
3. **How the scale is estimated decides whether FDR is controlled**
   (§2, Figure 4). This is easy to get wrong and is the main practical
   lesson of the project.
4. **Covariance choice matters through K̂.** Element-wise Huber covariance
   mis-estimates K often enough under heavy tails to push the FDR to
   0.12–0.20. Truncation recovers K̂ = 3 in 100% of replications in every
   cell.
5. **Failure mode: strong skewness.** Under log-normal noise every
   latent-adjusted method over-rejects. PCA-adjusted least squares reaches
   0.28 at n = 120, and FarmTest reaches 0.56. Factor removal leaves noise
   that is entirely the skewed component. The t-statistic then has a
   skewed finite-sample distribution, and the Huber estimate targets a
   pseudo-location that, under a homogeneous null, is shifted in the same
   direction for every asset. The bias shrinks with n (0.29 at n = 360).
   Naive tests escape only because Gaussian factor noise swamps the skew.
   The anomaly data are far less skewed (median |skew| 0.66, versus ≈ 6
   here), but the residual-scale variant is the safer choice if strong
   skew is suspected.


## 5. Empirical results

### 5.1 How many anomalies have alpha? (1975–2025, n = 612, p = 158)

`results/empirical/full_discoveries.csv`:

| statistic | BH | Storey-BH | BY | Bonferroni | \|t\|>3 |
|---|---|---|---|---|---|
| naive mean | 119 | 152 | 96 | 69 | 86 |
| Huber mean | 119 | 151 | 99 | 69 | 88 |
| OLS alpha: CAPM | 129 | 149 | 114 | 93 | 110 |
| OLS alpha: FF6 | 123 | 142 | 105 | 77 | 98 |
| Farm observed: FF6 | 123 | 141 | 105 | 77 | 98 |
| PCA-adjusted (latent) | 95 | 113 | 76 | 62 | 71 |
| **FarmTest (latent)** | **90** | **115** | **67** | **54** | **65** |
| FarmTest, residual scale | 88 | 112 | 68 | 54 | 65 |

* The zoo has a clear **four-factor structure** (Figure 5, right): the
  eigenvalue ratio picks K̂ = 4, and the first four eigenvalues explain 60%
  of robust variance. FF6 explains far less of the zoo than its own factors
  do: **FF6 alphas are *more* numerous than raw means** (123 vs 119),
  because many anomalies are hedges against FF6 factors.
* **Who is explained by the latent factors** (naive-significant,
  FarmTest-insignificant; Figure 6, orange): 44 signals. Nearly the whole
  momentum family is among them (Mom6m, Mom12m, IndMom, MomOffSeason,
  MomVol, …), along with classic value (BM, EP, BMdec), payout yields, and
  investment/asset-growth variants (InvGrowth, grcapx, DelCOA). These are
  the anomalies that *are* the zoo's common factors. Their mean return is
  a factor premium rather than an alpha relative to the other anomalies.
* **Who survives with the largest alphas:** DivSeason, AnnouncementReturn,
  roaq, DivYieldST, STreversal, Cash and NetDebtPrice. These are
  event-driven, short-horizon and profitability signals with little
  common-factor exposure.
* **Negative alphas.** Eight anomalies have *significantly negative*
  FarmTest alphas, among them Size, Illiquidity, VolMkt, Leverage and
  MomRev. They load heavily on priced latent factors but earn less than
  those loadings imply.
* **Robustness changes little here.** Huber vs least squares moves counts
  by at most a few signals (naive 119 vs Huber 119; PCA 95 vs FarmTest 90).
  With n = 612 and no gross errors in the data, CLT averaging is strong.
  The simulation shows that robustness matters for short windows and
  outliers (§4).
* **Sensitivity to K** (`full_K_sensitivity.csv`): discoveries are 130
  (K = 1), 121 (K = 2), 100 (K = 3), 90 (K = 4), and 79–94 for K = 5–10.
  Most of the reduction comes from the second to fourth factors, and the
  count is stable beyond K̂.

### 5.2 Do discoveries keep working? (discover 1975–2004, hold out 2005–2025)

We run every test on 1975–2004 only (n = 360, p = 158), then measure each
anomaly in 2005–2025 (n = 252). *Replication* means a holdout *t* > 1.96
in the discovery-period direction. Only **28%** of all 158 anomalies
replicate on raw returns, which is consistent with post-publication decay
(McLean & Pontiff, 2016).

| statistic (BH 5%) | # disc. | replicate \| disc. | replicate \| not disc. | holdout EW mean %/mo | holdout EW sd %/mo | holdout Sharpe |
|---|---|---|---|---|---|---|
| naive mean | 127 | 0.30 | 0.23 | 0.26 | 0.75 | 1.18 |
| Huber mean | 129 | 0.31 | 0.17 | 0.26 | 0.75 | 1.21 |
| OLS alpha: CAPM | 133 | 0.29 | 0.24 | 0.27 | 0.91 | 1.02 |
| OLS alpha: FF6 | 111 | 0.26 | **0.28** | 0.21 | 0.72 | 1.01 |
| PCA-adjusted (latent) | 96 | **0.38** | 0.15 | 0.28 | 0.47 | **2.08** |
| FarmTest (latent) | 98 | 0.34 | 0.18 | 0.26 | 0.50 | 1.82 |
| FarmTest, residual scale | 92 | 0.35 | 0.18 | 0.28 | 0.51 | 1.90 |

Stationary-bootstrap tests (mean block length 6 months, 5,000 resamples) of
the holdout Sharpe difference, from `holdout_sharpe_tests.csv`:

| portfolio | vs | ΔSharpe | 95% CI | *p* | Δmean %/mo |
|---|---|---|---|---|---|
| FarmTest | naive | +0.64 | [0.16, 1.18] | 0.012 | +0.00 |
| FarmTest | FF6 alpha | +0.81 | [0.25, 1.43] | 0.009 | +0.05 |
| FarmTest | all anomalies | +0.54 | [0.07, 1.10] | 0.039 | +0.01 |
| PCA-adjusted | naive | +0.90 | [0.44, 1.43] | 0.001 | +0.03 |

Three readings:

1. **The FF6-alpha screen carries no out-of-sample information about raw
   returns.** Rejected anomalies replicate as often as discovered ones
   (0.28 vs 0.26), and the rank correlation between discovery *t* and
   holdout *t* is −0.003. Latent-factor screens have the largest
   replication lift.
2. **The Sharpe gain comes from risk, not return.** Discovered-portfolio
   mean returns are nearly identical across methods (0.21–0.28%/mo).
   Latent-adjusted selection drops the anomalies whose returns are mostly
   common-factor exposure, so the equal-weight portfolio of what remains
   is about 34% less volatile (0.50 vs 0.75 %/mo). That is economically meaningful (it is
   diversifiable alpha), but it is not evidence of larger alphas.
3. **Robust vs non-robust latent adjustment is a wash on these data**
   (FarmTest 1.82, residual-scale FarmTest 1.90, PCA 2.08). The value
   comes from *factor adjustment*. This matches finding 2 of §4.2:
   robustness helps when there are outliers, and the 612-month anomaly
   panel has heavy tails but no gross errors.

**Split robustness** (`holdout_splits*.csv`, Figure 7). We repeat the
exercise with discovery ending in 1994, 1999, 2004 and 2009. Latent-adjusted
discoveries have the highest holdout Sharpe ratio in all four splits.
FarmTest's Sharpe gain over naive is +0.38 (*p* < 0.001), +0.33
(*p* = 0.014), +0.64 (*p* = 0.011) and +0.04 (*p* = 0.86). So the effect
is significant in three of four splits and vanishes for the shortest
holdout (2010–2025). A latent-adjusted screen (FarmTest or PCA) has the
largest replication lift in every split. The FF6 screen's lift is
negative in the two later splits (−0.02 for 2004, −0.00 for 2009).

### 5.3 Rolling high-dimensional windows (n = 120 < p ≈ 200)

In each 10-year window stepped annually, every method's discovery share
falls from 40–70% in windows ending in the 1980s–90s to almost nothing in
the 2016–2025 window (Figure 8). In that window naive finds 2 of 195,
FF6 3, PCA-adjusted 8, CAPM 12, and FarmTest 0. Two observations:

* **The decline is not an artefact of any one model.** It appears in raw
  means, observed-factor alphas and latent alphas alike. This is the
  multiple-testing version of the post-publication and post-decimalisation
  decay of anomaly returns.
* **K̂ falls from 2–4 to 1** after the mid-1990s. With n = 120 the
  eigenvalue ratio favours the single dominant factor. In the latest
  windows CAPM alphas are the *most* numerous discoveries, because the
  market factor alone barely explains long-short anomaly portfolios.

## 6. Limitations

* **Serial correlation.** All standard errors assume serially uncorrelated
  returns. Monthly long-short anomaly returns have small autocorrelation;
  the holdout bootstrap is block-based, but the discovery *t*-statistics
  are not HAC.
* **Skewed noise.** Under strongly skewed innovations (§4.2, point 5),
  every latent-adjusted method over-rejects at n ≤ 360, and the
  sandwich-scaled FarmTest does so most. A skewness-corrected statistic
  (e.g. an Edgeworth or bootstrap calibration) is the natural next step.
* **The latent factors are made of anomalies.** "Alpha relative to the
  zoo's own factors" is a statement about *non-redundancy within the zoo*,
  not about compensation for economic risk. Absorbing a factor (e.g.
  momentum) is not a claim that momentum is not an anomaly.
* **Balanced panels.** Requiring complete data keeps 158 of 212 signals in
  the full sample; signals that start after 1975 are studied only in
  rolling windows. Missing-data-robust covariance estimation (e.g. the
  matrix-completion approach of Giglio, Liao & Xiu, 2021) would use them
  all.
* **One data vintage.** All results use the current Open Source Asset
  Pricing release, and the anomalies themselves were selected by
  publication.

## 7. Relation to prior work

Giglio, Liao & Xiu (2021) study FDR control for thousands of fund and
anomaly alphas with latent factors and matrix completion. This project
differs in three ways:
1. It uses FarmTest's *robust* estimation chain (adaptive Huber means,
   robust covariance, Huber cross-sectional regression).
2. It documents the two finite-sample calibration adjustments in §2.
3. It evaluates methods by out-of-sample replication on the
   Chen–Zimmermann data rather than only by in-sample discovery counts.

Related replication evidence: Harvey, Liu & Zhu (2016) argue for |t| > 3,
Hou, Xue & Zhang (2020) find most anomalies fail to replicate under
value-weighting and microcap filters, and Jensen, Kelly & Pedersen (2023)
find most replicate under a Bayesian hierarchical model. Our holdout results
fall in between. Most published signals stop being individually significant
after 2005, but the ones selected by factor-adjusted tests remain jointly
valuable.

## Figures

| | |
|---|---|
| ![](figures/fig1_dependence_fdr.png) **Fig. 1a** FDR, dependence design | ![](figures/fig1_pricing_fdr.png) **Fig. 1b** FDR, asset-pricing design |
| ![](figures/fig2_dependence_power.png) **Fig. 2a** Power, dependence design | ![](figures/fig2_pricing_power.png) **Fig. 2b** Power, asset-pricing design |
| ![](figures/fig3_fdp_dispersion.png) **Fig. 3** FDP dispersion | ![](figures/fig4_variance_ablation.png) **Fig. 4** Variance-estimator ablation |
| ![](figures/fig5_tails_and_scree.png) **Fig. 5** Tails and factor structure of the zoo | ![](figures/fig6_naive_vs_farmtest.png) **Fig. 6** Naive vs FarmTest statistics |
| ![](figures/fig7_holdout.png) **Fig. 7** Discovery → holdout, four split years | ![](figures/fig8_rolling.png) **Fig. 8** Rolling 10-year windows |

## Reproducing every number

```bash
uv sync --dev && uv run pytest -q
uv run python scripts/run_simulation.py --reps 200
uv run python scripts/run_simulation.py --variance-ablation --reps 100
uv run python scripts/run_empirical.py
uv run python scripts/make_figures.py
```

## References

- Ahn, S. C., & Horenstein, A. R. (2013). Eigenvalue ratio test for the number of factors. *Econometrica*, 81(3), 1203–1227.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *JRSS-B*, 57(1), 289–300.
- Benjamini, Y., & Yekutieli, D. (2001). The control of the false discovery rate in multiple testing under dependency. *Annals of Statistics*, 29(4), 1165–1188.
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance*, 52(1), 57–82.
- Chen, A. Y., & Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical Finance Review*, 11(2), 207–264.
- Fama, E. F., & French, K. R. (2015). A five-factor asset pricing model. *Journal of Financial Economics*, 116(1), 1–22.
- Fan, J., Han, X., & Gu, W. (2012). Estimating false discovery proportion under arbitrary covariance dependence. *JASA*, 107(499), 1019–1035.
- Fan, J., Ke, Y., Sun, Q., & Zhou, W.-X. (2019). FarmTest: Factor-adjusted robust multiple testing with approximate false discovery control. *JASA*, 114(528), 1880–1893.
- Fan, J., Liao, Y., & Mincheva, M. (2013). Large covariance estimation by thresholding principal orthogonal complements. *JRSS-B*, 75(4), 603–680.
- Fan, J., Wang, W., & Zhu, Z. (2021). A shrinkage principle for heavy-tailed data: High-dimensional robust low-rank matrix recovery. *Annals of Statistics*, 49(3), 1239–1266.
- Giglio, S., Liao, Y., & Xiu, D. (2021). Thousands of alpha tests. *Review of Financial Studies*, 34(7), 3456–3496.
- Harvey, C. R., Liu, Y., & Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.
- Hou, K., Xue, C., & Zhang, L. (2020). Replicating anomalies. *Review of Financial Studies*, 33(5), 2019–2133.
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics*, 35(1), 73–101.
- Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance*, 78(5), 2465–2518.
- Lam, C., & Yao, Q. (2012). Factor modeling for high-dimensional time series: Inference for the number of factors. *Annals of Statistics*, 40(2), 694–726.
- McLean, R. D., & Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance*, 71(1), 5–32.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *JASA*, 89(428), 1303–1313.
- Storey, J. D. (2002). A direct approach to false discovery rates. *JRSS-B*, 64(3), 479–498.
- Sun, Q., Zhou, W.-X., & Fan, J. (2020). Adaptive Huber regression. *JASA*, 115(529), 254–265.
- Wang, L., Zheng, C., Zhou, W., & Zhou, W.-X. (2021). A new principle for tuning-free Huber regression. *Statistica Sinica*, 31(4), 2153–2177.
