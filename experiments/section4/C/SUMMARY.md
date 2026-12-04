# C: CIFAR-100 response curve — 4.9 prediction FAILS twice; uncalibrated H prediction PASSES

Registration: `registrations/section4/C.md` (1eee885). Runs: Modal A100, `experiments/section4/C/runs/` (55 of 55 PASS, fresh seeds 64–68).
Judging: `experiments/section4/judge_c.py` → `judgement.json`. Earlier judgement on the existing item H data: `existing/SUMMARY.md`.

Clipping to [0, 1] never bound. The maximum realized replay count was 120 of 200 per update (ratio 0.6).

## Outcome (final average accuracy, window minus baseline 0.3, paired over 5 seeds, 95% t intervals)

Baseline final accuracy: 45.98 [41.10, 50.87].

| Window | Final, mean [95% CI] | Stage-averaged, mean [95% CI] | Item H (existing), final mean |
|---|---|---|---|
| 1 | -0.68 [-3.26, +1.90] | +0.96 [-2.34, +4.25] | -0.41 |
| 2 | **-2.14 [-4.13, -0.15]** | -1.27 [-3.19, +0.64] | -1.08 |
| 3 | -0.80 [-3.58, +1.99] | -0.28 [-3.39, +2.82] | -1.39 |
| 4 | **-1.91 [-2.33, -1.49]** | -1.76 [-3.27, -0.25] | +0.01 |
| 5 | -1.39 [-3.60, +0.81] | -0.99 [-2.70, +0.72] | +0.33 |
| 6 | **-0.90 [-1.76, -0.04]** | -0.45 [-0.94, +0.04] | -0.62 |
| 7 | +0.09 [-3.12, +3.30] | +0.27 [-2.68, +3.22] | +0.22 |
| 8 | +0.60 [-0.50, +1.71] | +0.05 [-1.44, +1.54] | +0.19 |
| 9 | +1.23 [-0.33, +2.79] | +0.26 [-1.70, +2.22] | +2.00 |
| 10 | +1.33 [-4.07, +6.74] | +1.89 [-3.62, +7.40] | +1.85 |

## Prediction 1: registered 4.9 prediction (b9d3daf), judged on fresh seeds — FAIL

| Criterion | Result |
|---|---|
| Peak not in windows 1–6 and not window 10 | **fail** (peak is window 10, +1.33; window 9 is +1.23) |
| Window 10 at most 50% of peak | **fail** (window 10 is the peak) |
| Windows 1–4 at most 30% of peak | pass (all negative) |
| Top-two intervals | overlap, so the peak location is unresolved |

On two independent sets of fresh seeds (item H, and this replication), the last window has been at least
92% of the best window. The predicted sharp fall in window 10 did not occur either time. Per the
prediction file, this is reported as a failed prediction of T1.

## Prediction 2: uncalibrated, from H — PASS

| Criterion | Result |
|---|---|
| 2a: measured peak in window 9 or 10 | **PASS** (window 10) |
| 2b: at least 5 of windows 1–9 negative | **PASS** (6 of 9: windows 1–6) |

This prediction applies the literal model outside its validity: every measured direction is unstable at
the peak lr. Its handling choices were made after the item H curve had been seen (disclosed in registrations/section4/C.md).
On that older data 2b would have failed. The fresh replication is the test, and it passed.

What the prediction captures is coarse: early replay hurts, and the best window is the last one or two.
It says nothing about magnitudes.

## Prediction 3: calibrated W transfer (registrations/section4/W.md) — FAIL

Predicted window 8 (PASS if 7–9). Measured window 10.

## Reading

- The CIFAR-100 response curve is negative through windows 1–6. Windows 2, 4 and 6 have intervals below 0.
- The curve then rises through the last tenth, with no fall in window 10. Windows 9 and 10 cannot be
  separated with 5 seeds, and window 10 has the widest interval.
- The hump with a late fall that the cosine-to-floor kernel predicts, and that Rot-5 shows (Table 6),
  does not appear on CIFAR-100. "Late, but not last" (Theorem 4.5) is therefore not supported on
  CIFAR-100. The data are consistent with "last" here.
