# W: response curves over a wider range of settings — peak pass rate 16/28; momentum predictions PASS; floor prediction FAIL

Registration: `registrations/section4/W.md` (57c3557). Code: `experiments/section4/w_build.py`, `experiments/section4/judge_w.py`. MLP runs: local, `experiments/section4/W/per_run.tsv`
(1625 runs, all PASS; raw files local). ResNet anchors: Modal A100, 99 runs, all PASS. Judgement: `experiments/section4/W/judgement.json`.

## Predictions (quoted from registrations/section4/W.md)

> 1. Peak position. For each setting, PASS if the measured peak lies within ±1 window of the predicted peak.
> 2. Momentum with eta fixed. PASS if the measured peak at beta 0.9 (base) is strictly later than at beta 0.
> 3. Momentum with eta/(1-beta) fixed. PASS if the measured peaks at beta 0, 0.5 and 0.99 (eff) are each within ±1 window of the measured base peak.
> 4. Floor 1e-2. PASS if the mean response in the last window (12) exceeds the mean in window 11 at floor 1e-2 (= base).

## Outcome

The measured peak is the argmax of the mean paired final-accuracy response. "unres" means the top-two windows' intervals overlap.

| Group | Setting | Predicted | Measured | Pass | Unresolved | Peak response [95% CI] |
|---|---|---|---|---|---|---|
| Rot-5 | base | 10 | 10 | PASS | yes | +0.26 [+0.16, +0.36] |
| Rot-5 | beta0_eta | 7 | 8 | PASS | yes | +0.65 [+0.58, +0.72] |
| Rot-5 | beta0.5_eta | 8 | 9 | PASS | yes | +0.42 [+0.38, +0.46] |
| Rot-5 | beta0.95_eta | 11 | 7 | fail | yes | +0.17 [+0.07, +0.26] |
| Rot-5 | beta0.99_eta | 11 | 1 | fail | yes | +0.31 [-0.40, +1.02] |
| Rot-5 | beta0_eff | 10 | 9 | PASS | yes | +0.23 [+0.15, +0.30] |
| Rot-5 | beta0.5_eff | 10 | 9 | PASS | yes | +0.21 [+0.16, +0.26] |
| Rot-5 | beta0.99_eff | 9 | 9 | PASS | yes | +0.29 [+0.21, +0.37] |
| Rot-5 | cos0 | 10 | 9 | PASS | yes | +0.27 [+0.17, +0.37] |
| Rot-5 | floor1e-4 | 10 | 10 | PASS | yes | +0.26 [+0.22, +0.29] |
| Rot-5 | step | 9 | 6 | fail | yes | +0.31 [+0.18, +0.44] |
| Rot-5 | constant | 12 | 12 | PASS |  | +0.55 [+0.44, +0.65] |
| Rot-5 | warmup | 10 | 9 | PASS | yes | +0.29 [+0.24, +0.33] |
| Rot-5 | R0.5 | 9 | 10 | PASS | yes | +0.32 [+0.24, +0.39] |
| Rot-5 | R2 | 11 | 10 | PASS | yes | +0.23 [+0.13, +0.33] |
| Rot-5 | R4 | 11 | 8 | fail | yes | +0.19 [-0.05, +0.44] |
| Rot-5 | batch50 | 11 | 8 | fail | yes | +0.18 [+0.08, +0.28] |
| Rot-5 | batch800 | 8 | 9 | PASS | yes | +0.41 [+0.37, +0.45] |
| Rot-5 | corner_beta0.99_step | 11 | 1 | fail | yes | +0.32 [-0.34, +0.98] |
| Rot-5 | corner_beta0_constant | 12 | 12 | PASS |  | +1.08 [+0.87, +1.30] |
| Perm-5 | base | 10 | 1 | fail |  | +0.16 [+0.07, +0.26] |
| Perm-5 | beta0_eta | 7 | 12 | fail | yes | -0.00 [-0.01, +0.00] |
| Perm-5 | beta0.5_eta | 8 | 11 | fail | yes | -0.01 [-0.03, +0.00] |
| Perm-5 | batch800 | 8 | 1 | fail | yes | +0.00 [-0.06, +0.07] |
| Perm-5 | constant | 12 | 1 | fail |  | +0.21 [+0.08, +0.33] |
| CIFAR-100 ResNet | resnet_beta0_eff | 8 | 9 | PASS | yes | +2.59 [-0.39, +5.57] |
| CIFAR-100 ResNet | resnet_beta0.9 | 8 | 10 | fail | yes | +1.46 [-0.76, +3.67] |
| CIFAR-100 ResNet | resnet_floor1e-2 | 8 | 9 | PASS | yes | +3.95 [+0.42, +7.48] |

| Prediction | Result |
|---|---|
| 1. Peak position | Rot-5 14/20, Perm-5 0/5, ResNet 2/3; pooled **16/28** |
| 2. Momentum with eta fixed | beta 0 peak 8, beta 0.9 peak 10: **PASS** |
| 3. Momentum with eta/(1-beta) fixed | peaks {'beta0_eff': 9, 'beta0.5_eff': 9, 'beta0.99_eff': 9} vs base 10: **PASS** |
| 4. Floor 1e-2 | window 12 +0.061 vs window 11 +0.184: **FAIL** (the calibrated kernel also predicted window 12 < window 11) |

## Reading

- **Where the calibrated kernel tracks the data.** On Rot-5 it tracks the measured peak to within a window across:
  - beta at fixed eta up to 0.9;
  - all three eta/(1-beta)-fixed settings;
  - cosine floors, warmup, constant lr, and the beta 0 / constant corner;
  - R x0.5 and x2, and batch 800.
- **Where it fails on Rot-5:**
  - beta 0.95 and 0.99 at fixed eta, and the beta 0.99 + step corner. Q1's failure region: the momentum time scale is a large share of R.
    At beta 0.99 the measured curve is noise, with the window 1 peak's interval including 0.
  - step decay (measured 6 vs predicted 9).
  - R x4 and batch 50 (measured 8 vs predicted 11). Longer tasks did not push the peak later, as the kernel says they should.
- **Perm-5 does not respond to replay timing at this scale.** Every window's response is within about 0.2 points, so peaks land at random (0/5). This matches E and task 12.
- **ResNet anchors.** beta 0 with eta/(1-beta) fixed and floor 1e-2 peak at window 9 (predicted 8, PASS). The paper setting peaks at window 10 (FAIL; predicted 8). All three are unresolved with 3 seeds.

## Labels for REPORT.md

| Claim | Label |
|---|---|
| Peak law (calibrated on one curve) | conjecture verified on Rot-5 for beta <= 0.9, with cosine-family or constant schedules, R in [600, 2400] or batch >= 200; fails at beta >= 0.95, under step decay, at 4x R, and on Perm-5 |
| Momentum shifts the peak later at fixed eta | holds as stated |
| Peak invariant at fixed eta/(1-beta) | holds as stated |
| Last window rises under a floor | fails |
