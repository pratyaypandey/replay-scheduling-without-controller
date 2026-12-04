# Section 4: what the new runs say about each claim

Each claim is listed with the run that tested it, the outcome and one of four labels:
- **holds as stated**
- **holds with the hypothesis added**
- **conjecture verified over [ranges]**
- **fails** (with a counterexample)

Registrations are in `registrations/section4/`; summaries are in `results/<id>/SUMMARY.md`. Every batch was registered
before it ran. Deviations are recorded in the registrations:
- Q2 smoke-run overlap: disclosed, with verdicts reported with and without it.
- Q3: values seen during development, disclosed (no prediction).
- Q4: amendment 1 after an assertion failure.
- C prediction 2: handling choices made after item H had been seen, disclosed.

## Model claims (numerics)

| Claim (paper section) | Run | Outcome | Label |
|---|---|---|---|
| Response kernel, Thm 4.2 (exact form, beta = 0 product formula) | Q1 checks, Q2 checks | Agrees with brute-force simulation to 1.5e-12 | holds as stated |
| Peak law with lr floor and momentum, u* at kappa/(1-beta) (4.3 conjecture) | Q1 | FAIL as registered: 770/2945 grid and 3224/71572 random settings beyond half a window. Failures need a momentum time scale beta/(1-beta) above about 1% of R, or eps = 0.1 near kappa ≈ 27, where the endpoint beats the interior root. | conjecture verified over beta/(1-beta) <= 0.01 R, kappa_eff in [1, 1e4], eps in [0, 0.1], R in [100, 5000], excluding the eps = 0.1 endpoint band; fails as stated (beta = 0.99, eps = 0.01, R = 100, kappa_eff = 1e4) |
| Kernel nonnegativity (4.4) | Q2 | 0/1372 in hypothesis; 93% violated outside (momentum, random starts) | holds as stated; fails outside (Q2 idx 11) |
| Single crossing (Thm 4.4) | Q2 | 0/365 in hypothesis; 68% outside | holds as stated; fails outside (idx 11) |
| Crossing moves later with more base replay (Cor 4.4) | Q2 | 0/365 in hypothesis; 7.8% outside | holds as stated; fails outside (idx 291) |
| Substitutes (Prop 4.4) | Q2 | 0/1865 in hypothesis; 90% outside | holds as stated; fails outside (idx 11) |
| Late but not last (Thm 4.5) | Q2 | 0 strong violations in hypothesis (1 weak-test tolerance flag; the strong test is clean and the proof excludes it) | holds as stated |
| Late but not last whenever beta > eta_{R-1} h (spec extension) | Q2 | 85/4687 strong violations | fails (Q2 idx 15: k = 2, R = 20, beta = 0.99) |
| End block under constant or increasing lr (4.5) | Q2 | 0/32 at beta = 0; 111/114 at beta > 0 in the r* > 0 region | holds with the hypothesis added (beta = 0); fails with momentum (idx 178) |
| Near-equivalence bound (4) (Thm 4.6) | Q2 | 0/8000 | holds as stated |
| 2 max G corollary (4.6) | Q2 | 0/1535 in hypothesis; 4% outside, rising with beta | holds as stated; fails outside (idx 933) |
| Threshold eta_0 h >= 0.845 (4.5) | Q3 | 0.8452 at the Rot-5 setting; 32.3 at the repo's CIFAR-100 setting (R = 1000), above the stability limit | holds with the hypothesis added (it is the Rot-5 MLP value, not a CIFAR-100 one) |
| Ramp loses 23–28% at kappa = 1000 (4.6) | Q3 | 23.5–28.0% across settings | holds as stated |
| Ramp gap at most 3.5–4% in the stated regime (4.6 conjecture) | Q3 | 3.5% everywhere in the stated regime; the 4% end comes from a kernel centroid of 0.736, outside it | conjecture verified over centroid [0.75, 0.94] and w [2/3, 4/5], at 3.5% (not 4%) |
| Feedback gain <= N (Thm 4.7) | Q4 | 0/24 violations (17 certified) | holds as stated |
| N is the right size (tightness, 4.7 discussion) | Q4 | gain/N ≈ 0.95–1.0 for one free direction, 0.4–0.76 for k = 5, <= 0.03 when the box binds | holds as stated for one direction; loose by 30x or more when the budget box binds |

## Claims about networks

| Claim | Run | Outcome | Label |
|---|---|---|---|
| Shared Hessian (4.1 model assumption) | H | Old/new top-20 overlap 0.38–0.82; new-task curvature 1.7–3.7x old | fails (CIFAR-100 seed 1474464330, boundary 1→2: overlap 0.52, ratio 3.35) |
| Directions are stable at the peak lr (model validity) | H | Rot-5: 20/20 stable. CIFAR-100: 0/120 stable (eta_0 h 5.9–64 > 3.8) | holds with the hypothesis added (small-lr MLP); fails on CIFAR-100 |
| Registered 4.9 prediction (peak at 9, sharp fall in window 10) | C (existing item H; fresh replication) | FAIL both times. Window 10 was 92% of the peak on item H, and was the peak on the replication. | fails (b9d3daf criteria; replication window 10 = +1.33 vs window 9 = +1.23) |
| Uncalibrated prediction from measured curvature (spec H → C) | C | PASS: peak window 10, windows 1–6 negative | conjecture verified on CIFAR-100, one setting, coarse shape only (model applied outside its validity) |
| Peak law on network response curves, calibrated once | W | Peak within ±1 window: 16/28 (Rot-5 14/20, Perm-5 0/5, ResNet 2/3) | conjecture verified on Rot-5 for beta <= 0.9, cosine-family or constant lr, R in [600, 2400], batch >= 200; fails at beta >= 0.95, under step decay, at 4x R, on Perm-5, and on the CIFAR-100 paper setting |
| Momentum moves the peak later at fixed eta | W | beta 0 → 0.9: window 8 → 10 | holds as stated |
| Peak invariant at fixed eta/(1-beta) | W | windows 9, 9, 9 vs 10 | holds as stated |
| Last window rises under a lr floor | W | window 12 < window 11 | fails (Rot-5 base: +0.06 vs +0.18) |
| Gap to a frozen schedule grows with cumulative-replay distance (Thm 4.6 on networks) | E | Rot-5: rho 0.56 (PASS). Perm-5: rho 0.43 (FAIL, flat) | holds with the hypothesis added (Rot-5; requires a benchmark that responds to timing); fails on Perm-5 |
| Near-equivalence at small eps (eps <= 0.02, gap within ±0.3) | E | Rot-5: 10/11 (FAIL). Perm-5: 11/11 (PASS) | fails (Rot-5 a0.05-f1, eps 0.016: -0.24 [-0.40, -0.08]) |
| Feedback value shrinks with batch size, N ∝ 1/b (4.7) | F | d_800 - d_50 = -0.21 [-1.82, +1.41]; d_800 includes 0 | holds as stated (b = 800 undertrained, weak) |
| Gradient noise independent of lambda (4.7 assumption) | N | Rot-5: falls to 2–10% at lambda = 1. CIFAR-100: rises about 1.5x | fails (both benchmarks) |

## What changes for Section 4

1. **The model is valid only for small-lr MLPs.**
   - On the paper's CIFAR-100 setting, every measured top direction is unstable at the peak lr, and the
     shared-Hessian assumption holds only partly.
   - Statements that use stability (the peak law, the 0.845 threshold) are Rot-5 statements.
2. **"Late, but not last" is an MLP result.**
   - On CIFAR-100, two fresh-seed curves put the last window at or near the best.
   - The registered prediction of a sharp fall failed twice.
   - Section 4.9 should report the failure, as the prediction file requires.
3. **The momentum results need their hypotheses.**
   - The end-block result needs beta = 0.
   - The peak law needs beta/(1-beta) to be small relative to R.
   - The spec's "late but not last when beta > eta h" extension fails.
4. **The feedback bound holds but is loose in the regime that matters.**
   - The bound itself holds.
   - Its noise assumption fails empirically in both directions.
   - It is loose by 30x or more when the budget box binds.
   - The network evidence (F) agrees with the bound, with the batch-800 caveat.

## Not tested, or recorded elsewhere

- The theory branch's E1/E2 registrations (60014db) were not run. E and F are this spec's versions.
- Model-numerics runs are not added to `objectives/position.tsv`, which records benchmark results against
  comparators. Item K was not recorded there either.
