# E registration: near-equivalence vs cumulative-replay distance (tests Theorem 4.6)

Registered before any E run, including the source runs. Task 39. The thresholds were set by the user
on 2026-11-22, before registration.

## Setup

- **Benchmarks:** Rot-5 (`rmnist`) and Perm-5 (`pmnist`) in `section4/sr_train4.py`, 2% memory,
  paper Rotated-MNIST optimizer settings (as in prereg/W.md base).
- **Reference:**
  - the frozen Smart Replay schedule, meaning the realized per-update replay counts of one live Smart
    Replay run per benchmark;
  - paper limited-memory settings: tau 0.2, drho 2, gamma 1, z 50;
  - source seed: fresh index 89 (3716357879);
  - run ids: `s4-E-rot5-smart-source-s3716357879` and `s4-E-perm5-smart-source-s3716357879`.
- **Perturbations** (`section4/e_build.py`):
  - for alpha in {0.05, 0.1, 0.2, 0.3} and f in {1, 2, 4, 8}, per task:
    lam'(u) = clip(lam_ref(u) + c + alpha sin(2 pi f u), 0, 1), with u = r/(R-1);
  - the shift c is set by bisection so the replay total equals the reference's;
  - integer counts are assigned by largest remainder, so each task's total matches exactly;
  - the share of clipped updates is reported.
- **Distance:** eps = max over tasks of max_s |Lambda(s) - Lambda_ref(s)| / R, where Lambda is the
  cumulative replay ratio (counts / 200).
- **Test runs:**
  - the reference plus 16 perturbations, each on 5 fresh test seeds, indices 90–94
    (3669384878, 125691057, 2563388028, 3096478700, 4010023618), paired;
  - 2 x 17 x 5 = 170 runs, plus 2 source runs;
  - local CPU.

## Metric

The gap for perturbation k is the paired difference in final average accuracy, perturbed minus
reference, on the same seed. Its mean over seeds is g_k, and G_k = |g_k|. Theorem 4.6 bounds |E(p) - E(q)|,
so the prediction is stated for the magnitude. Stage-averaged accuracy is reported alongside.

## Predictions and decision rules (per benchmark, judged separately)

1. **Gap increases with eps.**
   - Compute the Spearman correlation between G_k and eps_k over the 16 perturbations.
   - Bootstrap over seeds: resample the 5 test seeds with replacement, keeping pairing,
     10000 times, numpy seed 3716357879.
   - PASS if rho >= 0.5 and the bootstrap 2.5th percentile of rho is > 0. (User threshold: rho >= 0.5,
     CI lower bound > 0.)
2. **Near-equivalence at small eps.**
   - Applies to every perturbation with eps <= 0.02.
   - PASS if the paired 95% t interval of the gap (perturbed minus reference) lies inside
     [-0.3, +0.3] points for every such perturbation. (User threshold: |gap| <= 0.3 points for
     eps <= 0.02.)
   - The fraction of such perturbations inside the band is reported alongside.

Each benchmark gets PASS or FAIL on each prediction. No pooling across benchmarks.
