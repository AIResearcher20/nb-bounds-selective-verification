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
