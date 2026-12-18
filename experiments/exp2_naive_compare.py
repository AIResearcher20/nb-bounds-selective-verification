import os
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.data import load_diabetes_130, bin_scores, compute_bin_stats
from src.simulation import simulate_verification
from src.bounds import nb_bounds_simultaneous, nb_naive_bounds


def run(seed=42, n_bins=10, alpha=0.05, lam=2.0, w=1.0):
    os.makedirs("results", exist_ok=True)
    X, y = load_diabetes_130()
    model = LogisticRegression(max_iter=2000, n_jobs=1).fit(X, y)
    score = model.predict_proba(X)[:, 1]

    r = simulate_verification(y, score, alpha0=0.0, alpha1=2.0, alpha2=2.0, seed=seed)
    bins = bin_scores(score, n_bins=n_bins)
    stats = compute_bin_stats(y, r, bins, n_bins=n_bins)
    pi = float(y.mean())
    n = len(y)

    nb_low_dec, nb_high_dec = nb_bounds_simultaneous(
        stats, n, n_bins, pi, w, 1.0 / lam, lam, alpha=alpha
    )
    nb_low_naive, nb_high_naive = nb_naive_bounds(stats, pi, w, 1.0 / lam, lam)

    out = {
        "nb_low_dec": float(nb_low_dec),
        "nb_high_dec": float(nb_high_dec),
        "nb_low_naive": float(nb_low_naive),
        "nb_high_naive": float(nb_high_naive),
        "dec_tighter_lower": bool(nb_low_dec > nb_low_naive),
        "dec_tighter_upper": bool(nb_high_dec < nb_high_naive),
        "lam": lam,
        "alpha": alpha,
    }
    with open("results/exp2_naive_compare.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
