import numpy as np

from zoofdr.multitest import (
    apply_procedure,
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni,
    fdp_and_power,
    holm,
    storey_pi0,
)


def test_bh_known_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    # BH at 0.05 with m=10: thresholds 0.005k; largest k with p_(k) <= 0.005k is k=2
    assert benjamini_hochberg(p, 0.05).sum() == 2


def test_procedures_are_nested():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(size=180), rng.uniform(0, 1e-3, size=20)])
    bh, by, bon, hol = benjamini_hochberg(p), benjamini_yekutieli(p), bonferroni(p), holm(p)
    assert by.sum() <= bh.sum()
    assert bon.sum() <= hol.sum() <= bh.sum()
    assert np.all(bon <= hol)


def test_storey_pi0_bounds():
    rng = np.random.default_rng(1)
    assert 0.85 < storey_pi0(rng.uniform(size=5000)) <= 1.0


def test_t_threshold_and_dispatch():
    T = np.array([0.5, 2.5, 3.5, -4.0])
    assert apply_procedure("|t|>3", T).tolist() == [False, False, True, True]


def test_fdp_and_power():
    fdp, power = fdp_and_power(np.array([1, 1, 0, 1], bool), np.array([1, 0, 1, 1], bool))
    assert np.isclose(fdp, 1 / 3) and np.isclose(power, 2 / 3)
    assert fdp_and_power(np.zeros(3, bool), np.ones(3, bool)) == (0.0, 0.0)
