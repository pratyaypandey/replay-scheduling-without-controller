# F: feedback vs batch size — PASS (both predictions)

Registration: `registrations/section4/F.md` (3df63fe). Code: `experiments/section4/judge_f.py`. Runs: Modal A100-40GB, `experiments/section4/F/per_run.tsv`
(3 sources + 30 tests, all PASS). Judgement: `experiments/section4/F/judgement.json`.

## Predictions (quoted)

> 1. The controller's advantage does not grow with b. PASS unless the paired 95% t interval of d_800 - d_50 lies
>    entirely above 0.
> 2. No feedback advantage at large batch. PASS if the paired 95% t interval of d_800 includes 0.

Here d_b = live Smart Replay minus frozen schedule, stage-averaged accuracy, paired over 5 fresh seeds (84–88).

## Outcome

| b | R per task | Live (stage-avg) | Frozen | d_b, stage-avg [95% CI] | d_b, final |
|---|---|---|---|---|---|
| 50 | 4000 | 59.36 | 58.80 | +0.56 [-0.41, +1.53] | +0.71 [+0.09, +1.32] |
| 200 | 1000 | 50.76 | 52.26 | -1.50 [-3.50, +0.49] | -0.96 [-2.55, +0.63] |
| 800 | 250 | 20.10 | 19.74 | +0.35 [-1.26, +1.97] | +0.07 [-0.86, +1.01] |

d_800 - d_50 = -0.21 [-1.82, +1.41].

| Prediction | Result |
|---|---|
| 1. Advantage does not grow with b | **PASS** (interval not above 0) |
| 2. d_800 interval includes 0 | **PASS** |

## Caveats

- **b = 800 barely trains.** With the lr unchanged and R = 250 per task, stage-averaged accuracy is about 20%
  (final about 4% on the source run). Prediction 2 passes, but in a regime where neither controller learns
  much, so it is weak evidence about feedback.
- **b = 200 replicates item K on fresh seeds.** The frozen schedule is ahead of the live controller by
  1.50 [-0.49, +3.50] (item K: +0.92 [-0.05, +1.88]).
- **b = 50 is the only arm where live feedback has an interval clear of zero**, on final accuracy only
  (+0.71 [+0.09, +1.32]); the stage-averaged interval includes 0. Small batches are where 4.7's N, which
  scales as 1/b, is largest, so this is the direction the theory allows.
- The source's mean replay share was 0.30 / 0.28 / 0.26 for b = 50 / 200 / 800.

## Label for REPORT.md

The feedback value does not grow with batch size. This is consistent with 4.7's N ∝ 1/b. The b = 800
arm is weak evidence because it is undertrained.
