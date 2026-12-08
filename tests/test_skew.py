import numpy as np

from zoofdr.skew import hall_transform, james_stein, moment_skewness, quantile_skewness


def test_quantile_skewness_zero_for_symmetric_and_ignores_outliers():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((5000, 1))
    x[:50] *= 50  # 1% huge symmetric outliers
    assert abs(quantile_skewness(x)[0]) < 0.05


def test_quantile_skewness_detects_lognormal_sign():
    rng = np.random.default_rng(1)
    x = np.exp(rng.standard_normal((5000, 2)))
    x[:, 1] *= -1
    q = quantile_skewness(x)
    assert q[0] > 0.4 and q[1] < -0.4


def test_moment_skewness_matches_scipy():
    from scipy import stats

    x = np.random.default_rng(2).gamma(2.0, size=(3000, 1))
    g, v = moment_skewness(x)
    assert np.isclose(g[0], stats.skew(x[:, 0]))
    assert v[0] > 0


def test_james_stein_pools_pure_noise():
    est = np.array([0.1, -0.1, 0.05, -0.05])
    shrunk, w = james_stein(est, np.full(4, 1.0))
    assert w == 0.0 and np.allclose(shrunk, np.median(est))


def test_hall_transform_is_monotone_and_identity_at_zero_skew():
    T = np.linspace(-8, 8, 2001)
    assert np.allclose(hall_transform(T, 0.0, 100), T)
    for g in (-6.0, 2.0, 6.0):
        assert np.all(np.diff(hall_transform(T, g, 100)) >= -1e-12)
