# E: near-equivalence vs cumulative-replay distance — split verdict

Registration: `registrations/section4/E.md` (8775c02). Code: `experiments/section4/e_build.py`, `experiments/section4/judge_e.py`. Runs: `experiments/section4/E/runs/`
(2 Smart sources + 170 test runs, all PASS). Judgement: `experiments/section4/E/judgement.json`.

## Predictions (quoted)

> 1. Gap increases with eps. Compute the Spearman correlation between G_k and eps_k over the 16 perturbations.
>    PASS if rho >= 0.5 and the bootstrap 2.5th percentile of rho is > 0.
> 2. Near-equivalence at small eps. Applies to every perturbation with eps <= 0.02. PASS if the paired 95% t
>    interval of the gap (perturbed minus reference) lies inside [-0.3, +0.3] points for every such perturbation.

Here G_k = |mean paired final-accuracy gap|, and the bootstrap resamples the 5 test seeds.

## Outcome

| Benchmark | Reference final acc | Spearman rho [boot 2.5%] | Prediction 1 | eps <= 0.02 inside ±0.3 | Prediction 2 |
|---|---|---|---|---|---|
| Rot-5, 2% | 85.87 [85.04, 86.71] | 0.558 [0.442] | **PASS** | 10/11 | **FAIL** |
| Perm-5, 2% | 92.91 [92.77, 93.06] | 0.432 [-0.049] | **FAIL** | 11/11 | **PASS** |

**Rot-5, gap in final accuracy (perturbed minus reference), sorted by eps:**

| Perturbation | eps | Gap [95% CI] |
|---|---|---|
| a0.05-f8 | 0.0020 | +0.06 [-0.08, +0.20] |
| a0.1-f8 | 0.0040 | +0.04 [-0.18, +0.26] |
| a0.05-f4 | 0.0040 | +0.09 [-0.10, +0.27] |
| a0.2-f8 | 0.0076 | -0.02 [-0.11, +0.07] |
| a0.05-f2 | 0.0080 | -0.02 [-0.17, +0.12] |
| a0.1-f4 | 0.0080 | +0.02 [-0.12, +0.15] |
| a0.3-f8 | 0.0093 | +0.03 [-0.14, +0.20] |
| a0.2-f4 | 0.0152 | -0.03 [-0.15, +0.10] |
| **a0.05-f1** | **0.0159** | **-0.24 [-0.40, -0.08]** (outside the band) |
| a0.1-f2 | 0.0159 | -0.03 [-0.10, +0.05] |
| a0.3-f4 | 0.0186 | +0.01 [-0.11, +0.12] |
| a0.2-f2 | 0.0301 | -0.21 [-0.35, -0.07] |
| a0.1-f1 | 0.0318 | -0.48 [-0.55, -0.41] |
| a0.3-f2 | 0.0367 | -0.32 [-0.40, -0.24] |
| a0.2-f1 | 0.0594 | -1.37 [-1.66, -1.09] |
| a0.3-f1 | 0.0719 | -1.83 [-2.09, -1.56] |

**Perm-5:** every gap is within [-0.12, +0.03] in the mean. The largest is a0.3-f1 (eps 0.051):
-0.12 [-0.20, -0.05]. Per-perturbation intervals are in `judgement.json`.

On stage-averaged accuracy (not the registered metric) the Spearman rho is 0.873 for Rot-5 and 0.803 for Perm-5.

## Reading

- **Rot-5:** the gap grows with eps as Theorem 4.6 predicts. The large effects all come from f = 1
  perturbations, which move replay from late in the task to early: sin is positive in the first half,
  so a single-period perturbation shifts replay early. The one small-eps miss is also f = 1.
  - The bound is in units of kernel width. A kernel that peaks late in the task makes the first-half/second-half
    shift costly, even at small eps.
  - So the misses are consistent with the theory's own scaling. The single-number eps <= 0.02 cutoff ignores it.
- **Perm-5:** every perturbation is within about 0.1 points, so the benchmark barely responds to replay
  timing at this scale. Near-equivalence holds trivially, and there is too little spread in the gap to
  show a rank correlation. This matches the earlier observation that Perm-5 ties (task 12).
- **Clipping:** up to 50% of updates were clipped at the box (Smart's schedule is near 0 early in each task).
  The renormalization keeps every task's total exact.

## Labels for REPORT.md

Near-equivalence (Theorem 4.6) on networks:
- Rot-5: the monotone trend holds (P1 PASS). The small-eps band fails once, at f = 1 (P2 FAIL).
- Perm-5: the band holds (P2 PASS). The trend is unresolved because the effect is flat (P1 FAIL).
