import numpy as np

from zoofdr.huber import adaptive_huber_mean, huber_location, huber_regression, robust_covariance, tuning_free_tau


def test_tuning_free_tau_matches_gaussian_rate():
    rng = np.random.default_rng(0)
    n, z = 20000, 10.0
    tau = tuning_free_tau(rng.standard_normal((n, 1)), z)[0]
    assert abs(tau / np.sqrt(n / z) - 1) < 0.05


def test_huber_location_large_tau_is_sample_mean():
    x = np.random.default_rng(1).standard_normal(500)
    assert np.isclose(huber_location(x, 1e6), x.mean())


def test_adaptive_huber_mean_resists_outliers():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(400)
    x[:4] = 1e4  # 1% gross outliers
    assert abs(adaptive_huber_mean(x)) < 0.25
    assert abs(x.mean()) > 50


def test_huber_regression_recovers_coefficients_with_heavy_tails():
    rng = np.random.default_rng(3)
    n = 2000
    Z = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    beta = np.array([0.5, -1.0, 2.0])
    Y = (Z @ beta)[:, None] + rng.standard_t(2.5, (n, 3))
    est = huber_regression(Y, Z)
    assert est.shape == (3, 3)
    assert np.max(np.abs(est - beta[:, None])) < 0.12


def test_robust_covariance_close_to_truth():
    rng = np.random.default_rng(4)
    p, n = 6, 4000
    A = rng.standard_normal((p, p))
    S = A @ A.T / p + np.eye(p)
    X = rng.multivariate_normal(np.zeros(p), S, size=n)
    for method in ("huber", "shrink", "sample"):
        est = robust_covariance(X, method=method)
        assert np.linalg.norm(est - S) / np.linalg.norm(S) < 0.1, method
