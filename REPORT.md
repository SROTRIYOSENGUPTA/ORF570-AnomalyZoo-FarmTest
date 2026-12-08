# Which Anomalies Survive? Factor-Adjusted Robust Multiple Testing on the Equity Anomaly Zoo

*ORF 570: Statistical Machine Learning. Course project report.*

## Abstract

Testing hundreds of published stock-return predictors at once is a
large-scale multiple-testing problem under **strong cross-sectional
dependence** and **heavy tails**. We implement factor-adjusted robust
multiple testing (FarmTest; Fan, Ke, Sun & Zhou, 2019) from first
principles: tuning-free adaptive Huber means, robust covariance,
eigenvalue-ratio factor selection, and a Huber cross-sectional regression
for the factor mean. We evaluate it in a Monte Carlo study and on 158–207
anomaly long-short portfolios from the Chen–Zimmermann *Open Source Asset
Pricing* release (1975–2025).

Three results stand out. **(i)** Two calibration details are needed for the
method to hold its nominal FDR in finite samples. First, the scale must be
the residual variance, not a Huber second moment. Second, the standard error
must be inflated by `(1 + f̄′S_f⁻¹f̄)` when factors carry premia. We derive
both and verify them by simulation. **(ii)** Against the zoo's own latent
factors, 88 of 158 anomalies keep a significant alpha (BH, 5%). That compares
with 119 by naive mean tests and 123 by Fama–French-6 alphas; momentum and
value variants are the main casualties. **(iii)** In a strict discovery →
holdout design, anomalies selected by latent-factor-adjusted tests replicate
more often than those they reject, in every split year. The equal-weight
portfolio of these discoveries has a significantly higher holdout Sharpe
ratio than portfolios selected by naive or FF6 tests (+0.72 vs naive,
bootstrap *p* = 0.009, 2005–2025 holdout). The source is lower volatility,
not higher mean return. Robustness (Huber vs least squares) matters in the
simulation but makes no measurable difference on these data; factor
adjustment does.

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
  positive dependence, but the *realised* FDP becomes very dispersed (Fan,
  Han & Gu, 2012).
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

**Robust covariance.** Two options:
- `huber`: element-wise Huber estimates of `E[X_j X_k]`, with
  `τ_jk = s_j s_k √(n / log p²)` (s = MAD scale), minus `μ̂μ̂′`.
- `shrink`: element-wise truncation of centred data at
  `s_j (n/log p)^{1/4}`, followed by the sample covariance (Fan, Wang &
  Zhu, 2021).

**Number of factors.** `K̂ = argmax_k λ_k/λ_{k+1}` over k ≤ 10, the
eigenvalue-ratio estimator (Lam & Yao, 2012; Ahn & Horenstein, 2013).

**Factor adjustment.** `B̂ = [√λ_1 v_1, …, √λ_K v_K]`. The factor mean
`λ + f̄` is recovered by a **Huber regression of μ̂ on B̂ across
anomalies**. Because α is sparse, the few large alphas fall in the Huber
loss's linear region and do not pull the estimate. Then

```
T_j = (μ̂_j − b̂_j′ f̂) / se_j,     se_j² = (1 + f̂′ S_f⁻¹ f̂) · σ̂²_ε,j / n,
```

followed by Benjamini–Hochberg at 5%.

**Two calibration details, both established by simulation (§4.3).**

1. *The scale must not be a Huber second moment.* An element-wise Huber
   variance estimates a truncated second moment and is biased downward
   under heavy tails. Computing `σ̂²_ε,j = Σ̂_jj − ‖b̂_j‖²` makes this worse:
   it subtracts two biased quantities and amplifies the relative error,
   because the idiosyncratic variance is a small part of the total. Either
   way the null statistics are over-dispersed (SD up to 1.2–1.4) and the
   FDR doubles. We therefore estimate location and loadings robustly but
   take `σ̂²_ε,j` as the degrees-of-freedom-corrected variance of the factor
   residuals. That is consistent whenever the fourth moment is finite,
   which is all the CLT for `T_j` needs.
2. *Premium inflation.* FarmTest's setting has `E f_t = 0`, so `f̄ =
   O_p(n^{-1/2})`. With priced factors, `f̂ ≈ λ` is O(1), and the error in
   `b̂_j` (itself `O_p(n^{-1/2})`) is multiplied by it when forming `α̂_j`.
   The result is the familiar intercept-variance factor
   `1 + λ′Σ_f⁻¹λ` from time-series regressions. Without it the null SD was
   ≈ 1.17 in the pricing design. On the anomaly data the factor is 1.12
   (K̂ = 4).

**Comparison statistics (2 × 2 ablation).**

|  | no factor adjustment | observed factors | latent factors |
|---|---|---|---|
| least squares | naive mean *t* | OLS alpha (CAPM, FF6) | PCA-adjusted |
| Huber | Huber mean | Farm-observed (Huber regression) | **FarmTest** |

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

<!-- SIMULATION SECTION -->

## 5. Empirical results

### 5.1 How many anomalies have alpha? (1975–2025, n = 612, p = 158)

`results/empirical/full_discoveries.csv`:

| statistic | BH | Storey-BH | BY | Bonferroni | \|t\|>3 |
|---|---|---|---|---|---|
| naive mean | 119 | 152 | 96 | 69 | 86 |
| Huber mean | 119 | 151 | 99 | 68 | 86 |
| OLS alpha: CAPM | 129 | 149 | 114 | 93 | 110 |
| OLS alpha: FF6 | 123 | 142 | 105 | 77 | 98 |
| Farm observed: FF6 | 123 | 141 | 105 | 77 | 98 |
| PCA-adjusted (latent) | 95 | 113 | 76 | 62 | 71 |
| **FarmTest (latent)** | **88** | **112** | **68** | **54** | **65** |

* The zoo has a clear **four-factor structure** (Figure 5, right): the
  eigenvalue ratio picks K̂ = 4, and the first four eigenvalues explain 60%
  of robust variance. FF6 explains far less of the zoo than its own factors
  do: **FF6 alphas are *more* numerous than raw means** (123 vs 119),
  because many anomalies are hedges against FF6 factors.
* **Who is explained by the latent factors** (naive-significant,
  FarmTest-insignificant; Figure 6, orange): 45 signals. Nearly the whole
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
  by at most a few signals (naive 119 vs Huber 119; PCA 95 vs FarmTest 88).
  With n = 612, CLT averaging is strong; the simulation shows where
  robustness does matter (§4).
* **Sensitivity to K** (`full_K_sensitivity.csv`): discoveries are 130
  (K = 1), 122 (K = 2), 99 (K = 3), 88 (K = 4), and 79–93 for K = 5–10.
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
| Huber mean | 127 | 0.31 | 0.16 | 0.27 | 0.78 | 1.21 |
| OLS alpha: CAPM | 133 | 0.29 | 0.24 | 0.27 | 0.91 | 1.02 |
| OLS alpha: FF6 | 111 | 0.26 | **0.28** | 0.21 | 0.72 | 1.01 |
| PCA-adjusted (latent) | 96 | **0.38** | 0.15 | 0.28 | 0.47 | **2.08** |
| FarmTest (latent) | 92 | 0.35 | 0.18 | 0.28 | 0.51 | 1.90 |

Stationary-bootstrap tests (mean block length 6 months, 5,000 resamples) of
the holdout Sharpe difference, from `holdout_sharpe_tests.csv`:

| portfolio | vs | ΔSharpe | 95% CI | *p* | Δmean %/mo |
|---|---|---|---|---|---|
| FarmTest | naive | +0.72 | [0.23, 1.28] | 0.009 | +0.02 |
| FarmTest | FF6 alpha | +0.89 | [0.30, 1.54] | 0.006 | +0.07 |
| FarmTest | all anomalies | +0.62 | [0.13, 1.17] | 0.018 | +0.03 |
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
   is about 35% less volatile. That is economically meaningful (it is
   diversifiable alpha), but it is not evidence of larger alphas.
3. **Robust vs non-robust latent adjustment is a wash** (FarmTest 1.90 vs
   PCA 2.08; their difference is not significant). The value comes from
   *factor adjustment*.

**Split robustness** (`holdout_splits*.csv`, Figure 7). We repeat the
exercise with discovery ending in 1994, 1999, 2004 and 2009. Latent-adjusted
discoveries have the highest holdout Sharpe ratio in all four splits.
FarmTest's Sharpe gain over naive is +0.34 (*p* < 0.001), +0.32
(*p* = 0.014), +0.72 (*p* = 0.009) and +0.02 (*p* = 0.94). So the effect
is significant in three of four splits and vanishes for the shortest
holdout (2010–2025). A latent-adjusted screen (FarmTest or PCA) has the
largest replication lift in every split. The FF6 screen's lift is
negative in the two later splits (−0.02 for 2004, −0.00 for 2009).

### 5.3 Rolling high-dimensional windows (n = 120 < p ≈ 200)

In each 10-year window stepped annually, every method's discovery share
falls from 40–70% in windows ending in the 1980s–90s to almost nothing in
the 2016–2025 window (Figure 8). In that window naive finds 2 of 195,
FF6 3, CAPM 12, and FarmTest 0. Two observations:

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
* **Skewed noise.** Under strongly skewed innovations (§4), the Huber mean
  estimates a pseudo-location, and with a homogeneous null this shifts
  every null statistic in the same direction. The FDR then exceeds the
  nominal level for every method, robust or not. Larger τ (smaller z)
  reduces but does not remove this.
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
