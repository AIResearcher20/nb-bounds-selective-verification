import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.data import load_diabetes_130
from src.simulation import simulate_verification, true_nb
from src.bounds import nb_bounds_for_pred


def run_once(y, score, seed, alpha, lam, w):
    r = simulate_verification(y, score, alpha0=0.0, alpha1=2.0, alpha2=2.0, seed=seed)
    threshold = float(np.quantile(score, 0.8))
    pred = (score >= threshold).astype(int)
    pi = float(y.mean())
    nb_low, nb_high = nb_bounds_for_pred(
        y, r, pred, pi, w, 1.0 / lam, lam, alpha=alpha
    )
    nb_true = true_nb(y, pred, w)
    covered = bool(nb_low <= nb_true <= nb_high)
    return {
        "seed": seed,
        "nb_true": float(nb_true),
        "nb_low": float(nb_low),
        "nb_high": float(nb_high),
        "covered": covered,
        "width": float(nb_high - nb_low),
    }


def run(seed=42, n_trials=200, alpha=0.05, lam=2.0, w=1.0):
    os.makedirs("results", exist_ok=True)
    X, y = load_diabetes_130()
    model = LogisticRegression(max_iter=2000, n_jobs=1).fit(X, y)
    score = model.predict_proba(X)[:, 1]

    rows = []
    for t in range(n_trials):
        rows.append(run_once(y, score, seed + t, alpha, lam, w))

    df = pd.DataFrame(rows)
    df.to_csv("results/exp1_coverage_trials.csv", index=False)

    coverage = float(df["covered"].mean())
    mean_width = float(df["width"].mean())
    summary = {
        "n_trials": n_trials,
        "alpha": alpha,
        "lam": lam,
        "coverage": coverage,
        "target_coverage": 1.0 - alpha,
        "coverage_ok": bool(coverage >= 1.0 - alpha - 0.02),
        "mean_width": mean_width,
        "mean_nb_true": float(df["nb_true"].mean()),
        "mean_nb_low": float(df["nb_low"].mean()),
        "mean_nb_high": float(df["nb_high"].mean()),
    }
    with open("results/exp1_coverage_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
