import os
import numpy as np
import pandas as pd


def load_diabetes_130(path="data/raw/diabetic_data.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download from UCI or run via GitHub Actions."
        )
    df = pd.read_csv(path, low_memory=False)
    df["y"] = (df["readmitted"] == "<30").astype(int)
    features = [
        "time_in_hospital",
        "num_lab_procedures",
        "num_procedures",
        "num_medications",
        "number_outpatient",
        "number_emergency",
        "number_inpatient",
        "number_diagnoses",
    ]
    X = df[features].apply(pd.to_numeric, errors="coerce").fillna(0).values
    y = df["y"].values
    return X.astype(float), y.astype(int)


def bin_scores(score, n_bins=10):
    quantiles = np.quantile(score, np.linspace(0, 1, n_bins + 1))
    quantiles[-1] += 1e-9
    idx = np.digitize(score, quantiles) - 1
    idx = np.clip(idx, 0, n_bins - 1)
    return idx


def compute_bin_stats(y, r, score_bins, n_bins=10):
    rows = []
    n = len(y)
    for k in range(n_bins):
        mask = score_bins == k
        if mask.sum() == 0:
            continue
        q = mask.sum() / n
        a = ((y == 1) & (r == 1) & mask).sum() / n
        b = ((y == 0) & (r == 1) & mask).sum() / n
        rows.append({"bin": k, "q": q, "a": a, "b": b})
    return rows
