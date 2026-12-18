import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate_verification(y, score, alpha0, alpha1, alpha2, seed=0):
    rng = np.random.default_rng(seed)
    logit = alpha0 + alpha1 * score + alpha2 * y
    p = sigmoid(logit)
    r = (rng.random(len(y)) < p).astype(int)
    return r


def true_nb(y, pred, w):
    tp = ((pred == 1) & (y == 1)).mean()
    fp = ((pred == 1) & (y == 0)).mean()
    return float(tp - fp * w)
