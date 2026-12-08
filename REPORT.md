# Which Anomalies Survive? Factor-Adjusted Robust Multiple Testing on the Equity Anomaly Zoo

*ORF 570: Statistical Machine Learning. Course project report.*

## Abstract

Testing hundreds of published stock-return predictors at once is a
large-scale multiple-testing problem under **strong cross-sectional
dependence**, **heavy tails** and **skewness**. We implement factor-adjusted
robust multiple testing (FarmTest; Fan, Ke, Sun & Zhou, 2019) from first
principles, adapt it to priced factors, and propose an extension,
**SA-FarmTest (skew-adaptive FarmTest)**, that repairs its failure under
asymmetric noise.

**(i) Making FarmTest work on asset-pricing data.** In finite samples the
method holds its nominal FDR only if the scale is the *sandwich variance of
the Huber estimator applied to de-factored data*, and if the standard error
carries a `(1 + f̄′S_f⁻¹f̄)` correction when factors earn premia. With both,
it controls FDR at 4–9% under Gaussian, t₃ and gross-outlier noise, with
power 0.99 under outliers (0.77 for least squares, 0.12 for naive tests).

**(ii) The skewness problem and SA-FarmTest.** Under skewed noise every
latent-factor test over-rejects, and FarmTest worst (FDR 0.39–0.56 at
n = 120). The cause is twofold: the Huber estimator targets a
pseudo-location rather than the mean, and the t-statistic's sampling
distribution is itself skewed. SA-FarmTest detects asymmetry per asset with
a tail-insensitive octile skewness, James–Stein shrunk across assets. It
routes only the flagged assets to a mean-based statistic with Hall's (1992)
monotone skewness correction. In simulation it is *identical* to FarmTest
under symmetric noise (0% of assets flagged), and it cuts the skewed-noise
FDR to 0.10–0.12 at n = 120 and 0.06–0.07 at n = 360, including in a
heterogeneous panel mixing left-skewed, right-skewed and outlier-prone
assets.

**(iii) Empirical results** on 158 anomaly portfolios from the
Chen–Zimmermann *Open Source Asset Pricing* release, 1975–2025:
- Against the zoo's own four latent factors, 90 anomalies keep a
  significant alpha (naive 119, FF6 123); momentum and value variants are
  the main casualties.
- SA-FarmTest flags none of them. The zoo's sizeable moment skewness
  turns out to be a tail phenomenon on a symmetric body, which certifies
  the FarmTest results.
- In a discovery → holdout design, latent-factor-adjusted discoveries
  replicate more often than rejected anomalies in every split year. Their
  portfolio's holdout Sharpe ratio beats naive selection by 0.64
  (bootstrap *p* = 0.012), through lower volatility rather than higher
  mean return.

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

### 2.1 The proposed extension: skew-adaptive FarmTest (SA-FarmTest)

FarmTest's guarantees assume, in effect, that the idiosyncratic noise is
symmetric. Under asymmetric noise two different problems appear, and they
need different remedies:

* **Estimand mismatch.** The Huber M-estimator targets a *pseudo-location*
  that differs from the mean when the noise is asymmetric. A robust test
  then checks the wrong hypothesis, and no variance correction can repair
  that. Only a mean-based statistic is unbiased for `H0: α = 0`.
* **Skewed sampling distribution.** Even a mean-based studentised statistic
  has `P(T ≤ x) = Φ(x) + n^{-1/2}(γ/6)(2x² + 1)φ(x) + O(n^{-1})`, where γ is
  the noise skewness (Hall, 1992). That error sits in the extreme tail,
  which is exactly where Benjamini–Hochberg makes its decisions.

The remedy for both is to use the mean plus a skewness correction *where,
and only where, the noise is asymmetric*. The difficulty is detection.
Moment skewness cannot tell asymmetry from symmetric heavy tails: under t₃
noise or 2% gross outliers its sampling error is enormous. A
Hausman-type comparison of the mean and the Huber estimate fails as well
(§4.3). SA-FarmTest therefore detects asymmetry from the **body** of the
distribution and borrows strength across assets:

1. Run FarmTest. That gives de-factored series `Y_j`, the Huber statistic
   `T_j^H`, loadings `B̂` and factor realisations.
2. **Detect** asymmetry with the octile skewness of the de-factored
   residuals, `q_j = (Q_{7/8} + Q_{1/8} − 2Q_{1/2}) / (Q_{7/8} − Q_{1/8})`.
   It is zero for any symmetric law, ignores the outer 12.5% on each side
   (so symmetric outliers cannot trigger it), and is about twice as
   sensitive to genuine asymmetry as Bowley's quartile coefficient (quantile
   skewness measures of this family are due to Bowley and Hinkley, 1975).
3. **Shrink** the `q_j` across assets by positive-part James–Stein toward
   their cross-sectional median, using bootstrap sampling variances. When
   cross-asset dispersion is no larger than sampling noise, everything is
   pooled. When assets genuinely differ, which happens with mixed signs of
   skew, each keeps its own estimate.
4. **Switch.** Assets with `|q̃_j| > δ` (δ = 0.15) are *flagged*. For them,
   `T_j^H` is replaced by the de-factored *mean* statistic `T_j^M` (same
   factor adjustment, premium inflation and residual variance), passed
   through **Hall's monotone skewness-removing transformation**:

```
T_j^SA = T_j^M + a_j/6 + (a_j/3)(T_j^M)² + (a_j²/27)(T_j^M)³,     a_j = γ̃_j / √n,
```

   where `γ̃_j` is the asset's moment skewness, James–Stein shrunk with its
   influence-function variance. The map is monotone, since
   `g′(T) = (1 + aT/3)² ≥ 0`, and it removes the `n^{-1/2}` term, leaving
   an `O(n^{-1})` error.
5. Unflagged assets keep `T_j^H`. **Under symmetric noise nothing is
   flagged and SA-FarmTest is exactly FarmTest**; this is verified in the
   simulation (flag rate 0.000 under Gaussian, t₃ and contaminated noise)
   and enforced by a unit test.

Each ingredient is classical: Huber M-estimation, quantile skewness,
James–Stein shrinkage, and Hall's transformation. As far as we know, this
*combination* is new: a cross-sectionally shrunk, tail-insensitive
asymmetry detector that routes each hypothesis to the statistic whose
estimand and sampling distribution are correct for it. It is what lets one
procedure cover symmetric heavy tails, gross outliers and skewness at once.
That claim should be checked against the literature before it is made in
print.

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
(n, p) = (120, 200) and (360, 400), so p > n in both. Five noise laws:
- Gaussian;
- t₃ (heavy tails, finite variance);
- contaminated: 2% of entries drawn from a 10×-wider component, a
  gross-error model;
- centred log-normal (skewness ≈ 6);
- **mixed**, a heterogeneous panel in which each asset is independently
  right-skewed, left-skewed or symmetric-with-outliers (one third each),
  as real anomalies are.

The **dependence design** (`E f = 0`) is FarmTest's setting: every method
tests the same hypothesis and only dependence differs. The **pricing
design** adds premia `λ = (0.5, 0.3, 0.2)` and tests α. Observed-factor
methods receive either all three factors or only the first, to mimic an
omitted factor. Full tables: `results/simulation/*.csv`; figures 1–4 and 10.

### 4.1 Results

**FDR (mean FDP), BH 5%.** Each cell shows n = 120 / n = 360.

| method | Gauss | t₃ | contaminated | log-normal | mixed |
|---|---|---|---|---|---|
| *dependence design* | | | | | |
| naive | .051 / .033 | .027 / .032 | .022 / .027 | .055 / .049 | .036 / .041 |
| PCA-adjusted (least squares) | .069 / .052 | .044 / .046 | .031 / .027 | .283 / .158 | .205 / .115 |
| FarmTest | .068 / .052 | .046 / .049 | .056 / .043 | .563 / .294 | .449 / .221 |
| FarmTest, residual scale | .069 / .052 | .039 / .045 | .025 / .022 | .288 / .160 | .208 / .116 |
| **SA-FarmTest** | .068 / .052 | .046 / .049 | .056 / .043 | **.105 / .073** | **.119 / .067** |
| *pricing design* | | | | | |
| naive | .947 / .949 | .947 / .949 | .947 / .949 | .947 / .949 | .945 / .949 |
| OLS alpha, 1 of 3 factors | .771 / .943 | .766 / .945 | .785 / .944 | .771 / .944 | .769 / .941 |
| OLS alpha, all factors | .055 / .050 | .046 / .041 | .038 / .032 | .244 / .117 | .194 / .090 |
| PCA-adjusted | .055 / .054 | .054 / .043 | .045 / .032 | .248 / .119 | .201 / .091 |
| FarmTest | .069 / .054 | .062 / .048 | .092 / .056 | .493 / .217 | .393 / .174 |
| FarmTest, Huber covariance | .121 / .067 | .146 / .066 | .196 / .103 | .532 / .228 | .444 / .194 |
| **SA-FarmTest** | .069 / .054 | .062 / .048 | .092 / .056 | **.101 / .056** | **.120 / .065** |

**Power, n = 120.** At n = 360 every valid factor-adjusted method is at
0.89–1.00.

| method | dep. Gauss | dep. t₃ | dep. contam. | pricing t₃ | pricing contam. | pricing log-normal | pricing mixed |
|---|---|---|---|---|---|---|---|
| naive | 0.12 | 0.12 | 0.12 | 0.62 | 0.64 | 0.63 | 0.65 |
| Huber mean (no factors) | 0.12 | 0.12 | 0.15 | 0.62 | 0.65 | 0.64 | 0.66 |
| PCA-adjusted (least squares) | 0.75 | 0.80 | 0.77 | 0.62 | 0.64 | 0.67* | 0.67* |
| FarmTest | 0.75 | 0.89 | 0.99 | 0.70 | 0.94 | 0.86* | 0.89* |
| **SA-FarmTest** | 0.75 | **0.89** | **0.99** | **0.70** | **0.94** | 0.59 | 0.72 |

\* Power bought with an FDR of 0.20–0.49 (table above), so not comparable.

**SA-FarmTest's switch** flags 0.000 of assets in every Gaussian, t₃ and
contaminated cell, 1.000 in every log-normal cell, and 0.67–0.69 in the
mixed cells, where the truth is 2/3. Null-statistic SD is 1.00–1.07
throughout.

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
   (§2, Figure 4).
4. **Covariance choice matters through K̂.** Element-wise Huber covariance
   mis-estimates K often enough under heavy tails to push the FDR to
   0.12–0.20. Truncation recovers K̂ = 3 in 100% of replications in every
   cell.
5. **Skewness breaks every latent-factor test, and SA-FarmTest repairs
   it.** Under log-normal or mixed noise, FarmTest's FDR is 0.39–0.56 at
   n = 120. The non-robust alternatives (PCA, residual scale, even OLS
   with the true factors) also reach 0.19–0.29, because factor removal
   leaves pure skewed noise whose t-statistic is skewed. SA-FarmTest cuts
   this to 0.10–0.12 at n = 120 and **0.056–0.073 at n = 360**, while
   giving up nothing at all under symmetric noise. The price under skew is
   power (0.59–0.80 at n = 120). That is the honest cost of testing the
   mean rather than a pseudo-location.
6. **The threshold barely matters.** Over δ ∈ {0.05, 0.10, 0.15, 0.20}
   the FDR is flat in every cell (Figure 10, `delta_sensitivity_summary.csv`).
   Only δ = 0.30 is too lax for the mixed panel at n = 120 (FDR 0.24).
   Under symmetric noise the shrunk octile skewness is so close to zero
   that no δ in the range flags anything.

### 4.3 Detector designs that failed

Two simpler detectors were tried first and rejected; both failures are
instructive.
- **Moment skewness with James–Stein shrinkage.** Under t₃ and contaminated
  noise its sampling error is so large that shrinkage cannot tame it.
  Assets were switched at random, and the FDR rose to 0.10–0.20 in cells
  where FarmTest was fine.
- **A Hausman-type comparison**, `ȳ_j − m̂_j` with its influence-function
  variance. Under Gaussian noise the two estimators coincide, the variance
  is near zero, and the test fires on noise (82–91% of assets). Under real
  skew the variance is dominated by the very tail that causes the bias, so
  the test has almost no power (6%).

Both fail for the same reason: any *moment-based* detector is
contaminated by the tails it is supposed to see past. Hence the quantile
detector.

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
| **SA-FarmTest** | **90** | **115** | **67** | **54** | **65** |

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

### 5.4 Is the anomaly zoo skewed enough to matter? SA-FarmTest as a diagnostic

The raw anomaly returns *are* skewed: median |moment skewness| is 0.66,
and 0.27 after removing the factors. Section 4 shows that skewed noise
breaks FarmTest. So are the FarmTest results above trustworthy?

SA-FarmTest answers this directly. It **flags none of the 158 anomalies**
in the full sample, in any rolling window, or in any discovery period
(`full_summary.json`, `rolling.csv`). Figure 9 shows why:
- The octile skewness of the de-factored residuals has median |q| = 0.033
  and maximum 0.147. That is the level produced by *symmetric* t₃ noise
  (0.03), against 0.52 for the skewed noise in §4.
- After James–Stein shrinkage (weight 0.10, meaning cross-asset dispersion
  is mostly sampling noise) every |q̃| is below 0.021.

The zoo's skewness is a **tail phenomenon**: a few extreme months, mostly
crashes and rebounds, sitting on a symmetric body. That is precisely the
regime where the Huber estimand coincides with the mean and FarmTest is
valid. SA-FarmTest's empirical numbers are therefore identical to
FarmTest's, and this certifies them. Before the extension the analysis
could only note that FarmTest "might" be biased by skewness.

## 6. Limitations

* **Serial correlation.** All standard errors assume serially uncorrelated
  returns. Monthly long-short anomaly returns have small autocorrelation;
  the holdout bootstrap is block-based, but the discovery *t*-statistics
  are not HAC.
* **Extreme skewness at small n.** SA-FarmTest removes the first-order
  (`n^{-1/2}`) skewness error. Under very strong skewness (γ ≈ 6) with
  n = 120, the `O(n^{-1})` remainder still leaves the FDR above nominal
  (§4). A second-order correction or a bootstrap calibration of the flagged
  assets would address it.
* **The threshold δ** was chosen on the simulation grid. Figure 10 shows
  results are stable over δ ∈ [0.1, 0.3], but δ is not derived from
  theory.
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
anomaly alphas with latent factors and matrix completion. This project's
contributions, in decreasing order of novelty:
1. **SA-FarmTest** (§2.1): a skew-adaptive extension of FarmTest that keeps
   its robustness to symmetric heavy tails and outliers while restoring FDR
   control under asymmetric noise. It works through a cross-sectionally
   shrunk, tail-insensitive asymmetry detector and Hall-corrected mean
   statistics. We are not aware of this combination in the literature, but
   have not done an exhaustive search.
2. Two finite-sample calibration requirements for FarmTest on asset-pricing
   data (§2): the de-factored Huber sandwich scale, and the premium
   inflation factor.
3. An out-of-sample replication evaluation of FDR procedures on the
   Chen–Zimmermann data, and the finding that the zoo's skewness is a tail
   rather than a body phenomenon (§5.4).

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
| ![](figures/fig9_skew_diagnostic.png) **Fig. 9** Skewness of the zoo: tails, not body | ![](figures/fig10_delta_sensitivity.png) **Fig. 10** SA-FarmTest threshold sensitivity |

## Reproducing every number

```bash
uv sync --dev && uv run pytest -q
uv run python scripts/run_simulation.py --reps 200
uv run python scripts/run_simulation.py --variance-ablation --reps 100
uv run python scripts/run_simulation.py --delta-sensitivity --reps 100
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
- Hall, P. (1992). On the removal of skewness by transformation. *JRSS-B*, 54(1), 221–228.
- Hinkley, D. V. (1975). On power transformations to symmetry. *Biometrika*, 62(1), 101–111.
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics*, 35(1), 73–101.
- James, W., & Stein, C. (1961). Estimation with quadratic loss. *Proc. Fourth Berkeley Symposium on Mathematical Statistics and Probability*, 1, 361–379.
- Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). Is there a replication crisis in finance? *Journal of Finance*, 78(5), 2465–2518.
- Johnson, N. J. (1978). Modified t tests and confidence intervals for asymmetrical populations. *JASA*, 73(363), 536–544.
- Lam, C., & Yao, Q. (2012). Factor modeling for high-dimensional time series: Inference for the number of factors. *Annals of Statistics*, 40(2), 694–726.
- McLean, R. D., & Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance*, 71(1), 5–32.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *JASA*, 89(428), 1303–1313.
- Storey, J. D. (2002). A direct approach to false discovery rates. *JRSS-B*, 64(3), 479–498.
- Sun, Q., Zhou, W.-X., & Fan, J. (2020). Adaptive Huber regression. *JASA*, 115(529), 254–265.
- Wang, L., Zheng, C., Zhou, W., & Zhou, W.-X. (2021). A new principle for tuning-free Huber regression. *Statistica Sinica*, 31(4), 2153–2177.
