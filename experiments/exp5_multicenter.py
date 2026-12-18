import os
import json
import numpy as np
from src.sensitivity import lambda_from_two_centers, estimate_lambda_single


def run(seed=42, n=5000):
    rng = np.random.default_rng(seed)
    p_c1_y1 = rng.uniform(0.3, 0.7, n)
    p_c1_y0 = rng.uniform(0.1, 0.5, n)
    p_c2_y1 = rng.uniform(0.5, 0.9, n)
    p_c2_y0 = rng.uniform(0.2, 0.6, n)
    lam_est = lambda_from_two_centers(
        p_c1_y1.mean(), p_c1_y0.mean(), p_c2_y1.mean(), p_c2_y0.mean()
    )
    med, lo, hi = estimate_lambda_single(p_c1_y1, p_c1_y0, pi_s=0.5, seed=seed)
    out = {
        "lambda_two_centers": float(lam_est),
        "lambda_single_median": med,
        "lambda_single_ci_low": lo,
        "lambda_single_ci_high": hi,
    }
    os.makedirs("results", exist_ok=True)
    with open("results/exp5_multicenter.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
