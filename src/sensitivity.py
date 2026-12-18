import numpy as np


def estimate_lambda_single(a_obs, b_obs, pi_s, seed=0, n_boot=200):
    rng = np.random.default_rng(seed)
    n = len(a_obs)
    estimates = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a_b = a_obs[idx].sum()
        b_b = b_obs[idx].sum()
        if b_b == 0 or a_b == 0:
            continue
        estimates.append((a_b / b_b) / (pi_s / (1.0 - pi_s)))
    if not estimates:
        return 1.0, 1.0, 1.0
    estimates = np.array(estimates)
    return (
        float(np.median(estimates)),
        float(np.quantile(estimates, 0.025)),
        float(np.quantile(estimates, 0.975)),
    )


def lambda_from_two_centers(p_c1_y1, p_c1_y0, p_c2_y1, p_c2_y0):
    if p_c1_y0 == 0 or p_c2_y0 == 0:
        return 1.0
    return float((p_c1_y1 / p_c1_y0) / (p_c2_y1 / p_c2_y0))
