Sharp identification bounds on clinical Net Benefit under selective outcome
verification and prevalence shift.

This repository develops a decision-focused partial identification framework
for clinical Net Benefit when outcome verification is selective and the
target-population prevalence differs from the source population.

The framework includes:
- Closed-form sharp bounds on Net Benefit under an explicit odds-ratio
  sensitivity model for verification.
- A proof that decision-aware bounds are strictly tighter than bounds
  obtained by combining marginal TPR and FPR bounds.
- Simultaneous finite-sample confidence bounds via Hoeffding's inequality,
  giving valid coverage with probability at least 1 - alpha.
- Sensitivity analyses over the sensitivity parameter and target prevalence.
- Five reproducible computational experiments on the Diabetes 130-US
  Hospitals dataset with explicitly simulated selective verification.

All experiments are runnable through GitHub Actions and results are
archived as artifacts.
