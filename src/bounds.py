import numpy as np
from scipy.optimize import minimize_scalar


def nb_bounds_for_score(a, b, q, pi, w, lam_low, lam_high):
    if q <= 0 or (a + b) == 0:
        return 0.0, 0.0

    rho1_min = max(a / q, 1e-12)
    rho0_min = max(b / q, 1e-12)

    if rho1_min >= 1.0 or rho0_min >= 1.0:
        return 0.0, 0.0

    def rho1_from_rho0(rho0, lam):
        return lam * rho0 / (1.0 - rho0 + lam * rho0)

    def rho0_lower_bound(lam):
        denom = lam * (1.0 - rho1_min) + rho1_min
        if denom <= 0:
            return 1.0
        return max(rho0_min, rho1_min / denom)

    def objective(rho0, lam):
        rho1 = rho1_from_rho0(rho0, lam)
        if rho1 < rho1_min - 1e-12 or rho1 > 1.0 + 1e-12:
            return np.inf
        if rho0 <= 0 or rho0 > 1.0:
            return np.inf
        return pi * a / rho1 - (1.0 - pi) * b / rho0 * w

    values = []
    for lam in (lam_low, lam_high):
        if lam <= 0:
            continue
        r0_lo = rho0_lower_bound(lam)
        if r0_lo >= 1.0 - 1e-12:
            continue
        res = minimize_scalar(
            lambda r0: objective(r0, lam),
            bounds=(r0_lo, 1.0 - 1e-12),
            method="bounded",
            options={"xatol": 1e-10},
        )
        if res.success and np.isfinite(res.fun):
            values.append(res.fun)

    if not values:
        return 0.0, 0.0
    return float(min(values)), float(max(values))


def nb_bounds_total(bin_data, pi, w, lam_low, lam_high):
    nb_low = 0.0
    nb_high = 0.0
    for row in bin_data:
        lo, hi = nb_bounds_for_score(
            row["a"], row["b"], row["q"], pi, w, lam_low, lam_high
        )
        nb_low += lo
        nb_high += hi
    return float(nb_low), float(nb_high)


def nb_naive_bounds(bin_data, pi, w, lam_low, lam_high):
    tpr_low = 0.0
    tpr_high = 0.0
    fpr_low = 0.0
    fpr_high = 0.0

    for row in bin_data:
        a = row["a"]
        b = row["b"]
        q = row["q"]
        if q <= 0:
            continue
        rho1_min = max(a / q, 1e-12)
        rho0_min = max(b / q, 1e-12)
        tpr_low += a / 1.0
        tpr_high += a / rho1_min
        fpr_high += b / rho0_min
        fpr_low += b / 1.0

    nb_naive_low = pi * tpr_low - (1.0 - pi) * fpr_high * w
    nb_naive_high = pi * tpr_high - (1.0 - pi) * fpr_low * w
    return float(nb_naive_low), float(nb_naive_high)


def hoeffding_epsilon(n, n_bins, alpha):
    if n <= 0:
        return 1.0
    return float(np.sqrt(np.log(6.0 * n_bins / alpha) / (2.0 * n)))


def nb_bounds_simultaneous(bin_data, n, n_bins, pi, w, lam_low, lam_high, alpha=0.05):
    eps = hoeffding_epsilon(n, n_bins, alpha)
    nb_low_total = 0.0
    nb_high_total = 0.0

    for row in bin_data:
        a_hat = row["a"]
        b_hat = row["b"]
        q_hat = row["q"]

        a_L = max(1e-6, a_hat - eps)
        a_U = min(1.0 - 1e-6, a_hat + eps)
        b_L = max(1e-6, b_hat - eps)
        b_U = min(1.0 - 1e-6, b_hat + eps)
        q_val = max(q_hat, 1e-6)

        candidates = []
        for a_val in (a_L, a_U):
            for b_val in (b_L, b_U):
                for lam in (lam_low, lam_high):
                    if lam <= 0:
                        continue
                    rho1_min = max(a_val / q_val, 1e-6)
                    rho0_min = max(b_val / q_val, 1e-6)
                    if rho1_min >= 1.0 or rho0_min >= 1.0:
                        continue
                    denom = lam * (1.0 - rho1_min) + rho1_min
                    if denom <= 0:
                        continue
                    r0_lo = max(rho0_min, rho1_min / denom)
                    if r0_lo >= 1.0 - 1e-12:
                        continue

                    def f(r0):
                        r1 = lam * r0 / (1.0 - r0 + lam * r0)
                        return pi * a_val / r1 - (1.0 - pi) * b_val / r0 * w

                    v1 = f(r0_lo)
                    v2 = f(1.0 - 1e-12)
                    candidates.extend([v1, v2])

        if not candidates:
            continue
        nb_low_total += min(candidates)
        nb_high_total += max(candidates)

    return float(nb_low_total), float(nb_high_total)


def nb_bounds_for_pred(y, r, pred, pi, w, lam_low, lam_high, alpha=0.05):
    n = len(y)
    if n == 0:
        return 0.0, 0.0
    eps = 0.0

    a_hat = float(((pred == 1) & (r == 1) & (y == 1)).mean())
    b_hat = float(((pred == 1) & (r == 1) & (y == 0)).mean())
    q_hat = float((pred == 1).mean())

    a_L = a_hat
    a_U = a_hat
    b_L = b_hat
    b_U = b_hat
    q_val = max(q_hat, 1e-6)

    candidates = []
    for a_val in (a_L, a_U):
        for b_val in (b_L, b_U):
            for lam in (lam_low, lam_high):
                if lam <= 0:
                    continue
                rho1_min = max(a_val / q_val, 1e-6)
                rho0_min = max(b_val / q_val, 1e-6)
                if rho1_min >= 1.0 or rho0_min >= 1.0:
                    continue
                denom = lam * (1.0 - rho1_min) + rho1_min
                if denom <= 0:
                    continue
                r0_lo = max(rho0_min, rho1_min / denom)
                if r0_lo >= 1.0 - 1e-12:
                    continue

                def f(r0):
                    r1 = lam * r0 / (1.0 - r0 + lam * r0)
                    return pi * a_val / r1 - (1.0 - pi) * b_val / r0 * w

                v1 = f(r0_lo)
                v2 = f(1.0 - 1e-12)
                candidates.extend([v1, v2])

    if not candidates:
        return 0.0, 0.0
    return float(min(candidates)), float(max(candidates))
