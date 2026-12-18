import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.data import load_diabetes_130, bin_scores, compute_bin_stats
from src.simulation import simulate_verification
from src.bounds import nb_bounds_simultaneous


def run(seed=42, n_bins=10, alpha=0.05, w=1.0, lambdas=None):
    os.makedirs("results", exist_ok=True)
    if lambdas is None:
        lambdas = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]

    X, y = load_diabetes_130()
    model = LogisticRegression(max_iter=2000, n_jobs=1).fit(X, y)
    score = model.predict_proba(X)[:, 1]
    r = simulate_verification(y, score, alpha0=0.0, alpha1=2.0, alpha2=2.0, seed=seed)
    bins = bin_scores(score, n_bins=n_bins)
    stats = compute_bin_stats(y, r, bins, n_bins=n_bins)
    pi = float(y.mean())
    n = len(y)

    rows = []
    for lam in lambdas:
        nb_low, nb_high = nb_bounds_simultaneous(
            stats, n, n_bins, pi, w, 1.0 / lam, lam, alpha=alpha
        )
        rows.append({
            "lam": lam,
            "nb_low": nb_low,
            "nb_high": nb_high,
            "width": nb_high - nb_low,
        })

    df = pd.DataFrame(rows)
    df.to_csv("results/exp3_sensitivity.csv", index=False)
    print(df.to_string())
    return rows


if __name__ == "__main__":
    run()
