import numpy as np
from src.bounds import (
    nb_bounds_for_score,
    nb_bounds_total,
    nb_naive_bounds,
    hoeffding_epsilon,
    nb_bounds_simultaneous,
    nb_bounds_for_pred,
)


def test_mar_lower_equals_upper_when_lambda_one():
    a, b, q = 0.05, 0.10, 0.20
    pi, w = 0.2, 1.0
    lo, hi = nb_bounds_for_score(a, b, q, pi, w, 1.0, 1.0)
    assert abs(lo - hi) < 1e-6


def test_bounds_order():
    a, b, q = 0.05, 0.10, 0.20
    pi, w = 0.2, 1.0
    lo, hi = nb_bounds_for_score(a, b, q, pi, w, 0.5, 2.0)
    assert lo <= hi


def test_zero_counts():
    lo, hi = nb_bounds_for_score(0.0, 0.0, 0.1, 0.2, 1.0, 0.5, 2.0)
    assert lo == 0.0 and hi == 0.0


def test_hoeffding_epsilon_monotone():
    e1 = hoeffding_epsilon(100, 10, 0.05)
    e2 = hoeffding_epsilon(1000, 10, 0.05)
    assert e1 > e2


def test_total_sum():
    bin_data = [
        {"bin": 0, "q": 0.2, "a": 0.05, "b": 0.10},
        {"bin": 1, "q": 0.3, "a": 0.03, "b": 0.05},
    ]
    lo, hi = nb_bounds_total(bin_data, 0.2, 1.0, 0.5, 2.0)
    assert lo <= hi


def test_simultaneous_order():
    bin_data = [
        {"bin": 0, "q": 0.2, "a": 0.05, "b": 0.10},
        {"bin": 1, "q": 0.3, "a": 0.03, "b": 0.05},
    ]
    lo, hi = nb_bounds_simultaneous(bin_data, 1000, 10, 0.2, 1.0, 0.5, 2.0, 0.05)
    assert lo <= hi


def test_for_pred_order():
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.binomial(1, 0.2, n)
    r = rng.binomial(1, 0.5, n)
    pred = rng.binomial(1, 0.3, n)
    lo, hi = nb_bounds_for_pred(y, r, pred, 0.2, 1.0, 0.5, 2.0, 0.05)
    assert lo <= hi
