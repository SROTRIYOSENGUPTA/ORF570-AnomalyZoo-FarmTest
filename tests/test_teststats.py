import numpy as np
import pytest

from zoofdr.factors import eigenvalue_ratio_k
from zoofdr.simulate import simulate
from zoofdr.teststats import farm_latent, farm_observed, naive_t, ols_alpha_t, pca_adjusted_t


def test_eigenvalue_ratio_finds_spikes():
    vals = np.r_[50.0, 30.0, 20.0, np.linspace(2, 1, 50)]
    assert eigenvalue_ratio_k(vals) == 3


@pytest.mark.parametrize("cov", ["huber", "shrink"])
def test_farm_latent_null_calibration(cov):
    d = simulate(360, 300, "dependence", "t3", pi1=0.0, rng=np.random.default_rng(10))
    r = farm_latent(d.X, cov_method=cov)
    assert r.extras["K"] == 3
    assert 0.85 < r.T.std() < 1.15
    assert abs(r.T.mean()) < 0.2


def test_pricing_design_needs_adjustment():
    d = simulate(360, 300, "pricing", "gaussian", rng=np.random.default_rng(11))
    naive_null = naive_t(d.X).T[~d.nonnull]
    farm = farm_latent(d.X)
    assert np.mean(np.abs(naive_null) > 1.96) > 0.5  # premia masquerade as alpha
    assert np.mean(np.abs(farm.T[~d.nonnull]) > 1.96) < 0.1
    assert farm.extras["se_inflation"] > 1.05
    assert np.mean(np.abs(farm.T[d.nonnull]) > 1.96) > 0.8


def test_observed_factor_stats_agree_on_gaussian_data():
    d = simulate(600, 50, "pricing", "gaussian", rng=np.random.default_rng(12))
    a, b = ols_alpha_t(d.X, d.F_full), farm_observed(d.X, d.F_full)
    assert np.corrcoef(a.T, b.T)[0, 1] > 0.98


def test_ols_alpha_matches_closed_form():
    rng = np.random.default_rng(13)
    n = 200
    f = rng.standard_normal(n)
    y = 0.3 + 1.5 * f + rng.standard_normal(n)
    r = ols_alpha_t(y[:, None], f)
    Z = np.column_stack([np.ones(n), f])
    beta, res, *_ = np.linalg.lstsq(Z, y, rcond=None)
    se = np.sqrt(res[0] / (n - 2) * np.linalg.inv(Z.T @ Z)[0, 0])
    assert np.isclose(r.T[0], beta[0] / se)


def test_rejects_missing_values():
    X = np.ones((10, 3))
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        pca_adjusted_t(X)


def test_sandwich_scale_gains_power_under_outliers_and_stays_calibrated():
    from zoofdr.multitest import apply_procedure, fdp_and_power

    d = simulate(120, 200, "dependence", "contaminated", rng=np.random.default_rng(14))
    sand = farm_latent(d.X, K=3, scale="sandwich")
    resid = farm_latent(d.X, K=3, scale="residual")
    assert 0.85 < sand.T[~d.nonnull].std() < 1.15
    _, p_sand = fdp_and_power(apply_procedure("BH", sand.T), d.nonnull)
    _, p_res = fdp_and_power(apply_procedure("BH", resid.T), d.nonnull)
    assert p_sand >= p_res


def test_huber_sandwich_equals_variance_for_large_tau():
    from zoofdr.huber import huber_sandwich_variance

    r = np.random.default_rng(15).standard_normal((500, 2))
    r -= r.mean(0)
    assert np.allclose(huber_sandwich_variance(r, 1e9, 1), r.var(0, ddof=1))


def test_sa_farm_reduces_to_farmtest_under_symmetry():
    from zoofdr.teststats import sa_farm_latent

    for noise in ("gaussian", "t3", "contaminated"):
        d = simulate(120, 200, "pricing", noise, rng=np.random.default_rng(20))
        sa = sa_farm_latent(d.X, K=3)
        assert sa.extras["n_flagged"] == 0, noise
        assert np.allclose(sa.T, farm_latent(d.X, K=3).T)


def test_sa_farm_fixes_skewed_noise():
    from zoofdr.multitest import apply_procedure, fdp_and_power
    from zoofdr.teststats import sa_farm_latent

    fdr_sa, fdr_farm = [], []
    for r in range(6):
        d = simulate(360, 400, "pricing", "lognormal", rng=np.random.default_rng(30 + r))
        sa = sa_farm_latent(d.X, K=3)
        assert sa.extras["n_flagged"] == 400
        fdr_sa.append(fdp_and_power(apply_procedure("BH", sa.T), d.nonnull)[0])
        fdr_farm.append(fdp_and_power(apply_procedure("BH", farm_latent(d.X, K=3).T), d.nonnull)[0])
    assert np.mean(fdr_sa) < 0.1 < np.mean(fdr_farm)


def test_sa_farm_flags_per_asset_in_mixed_panel():
    from zoofdr.teststats import sa_farm_latent

    d = simulate(360, 300, "dependence", "mixed", rng=np.random.default_rng(40))
    sa = sa_farm_latent(d.X, K=3)
    assert 0.5 < sa.extras["n_flagged"] / 300 < 0.85  # two thirds are skewed
