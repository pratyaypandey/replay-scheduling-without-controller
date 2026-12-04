# C (existing data): the 4.9 prediction judged on ramp-suffices item H — FAIL

## Sources and ordering

| What | Where |
|---|---|
| Prediction | `theory/ramp/PREDICTION.md`, origin/theory-ramp, commit b9d3daf97958defbf7e467830488ab8f96219621 (2026-11-18 11:39:00 -0800) |
| Data | ramp-suffices item H: registered eb2e208 (12:09:00), amended cffe964 (13:18:28), recorded 35e0fbc (14:48:30) |

Per-run files were copied unchanged from tag `archive/batches-20261118` into `runs/`.

The prediction was committed before the batch was registered, and so before any item H run. That
places the test as registered before the data. The prediction was never judged until now.

## Setting

| Parameter | Item H | What the prediction assumed |
|---|---|---|
| Tasks | 5 | 10 |
| R per task | 1000 | 500 |

The rest of item H's setting:
- CIFAR-100, ResNet-18, lr 0.1 cosine to 1e-4, momentum 0.9 fresh per task, batch 200, 10% memory;
- baseline constant 0.3, plus 0.3 in one of 10 equal windows of every task that has memory;
- seeds S0–S4 (fresh indices 15–19).

## Recompute required by the prediction

The prediction says: "if the run used different R, peak lr, or floor, the prediction below should be
recomputed with `checks/kernel_quick.py`, not reinterpreted". The script was run with R = 1000
substituted for 500 and nothing else changed (`kernel_quick_R1000.py`, diff against
`kernel_quick_b9d3daf.py`). Output is in `recompute_R1000.txt`.

The nine predicted peak windows become 8, 8, 9, 9, 9, 9, 9, 9, 10, so window 9 is still the mode.
The registered failure criteria are on measured data and are unchanged.

## Prediction (quoted from b9d3daf)

> 1. **Peak window: 9** (70-90% of the task is the predicted band; 9 is the modal case, 8 the runner-up).
> 2. **Shape: hump.** Near-zero (or negative, as on MNIST) response in windows 1 to 5; rising through
> windows 6 to 8; peak at 9; **a sharp fall in window 10**, to at most half the peak value. [...]
>
> - **Fails** if the peak (argmax of mean response) is in windows 1 to 6, or is window 10.
> - **Fails** if window 10's mean response is more than 50% of the peak window's.
> - **Fails** if any of windows 1 to 4 has a mean response above 30% of the peak.
> - **Partial** (direction right, location wrong) if the peak is window 7.
> - **Point prediction wrong but band right** if the peak is window 8.
> - If the 95% intervals of the top two windows overlap, the peak location is reported as unresolved
> by the data rather than as a pass.

## Outcome

Final average accuracy (the registered metric), window minus baseline, paired over 5 seeds, 95% t intervals.
Baseline final accuracy is 46.72 [44.34, 49.10]. Code: `experiments/section4/judge_c.py`; output: `judgement.json`.

| Window | Final, mean [95% CI] | Stage-averaged, mean [95% CI] |
|---|---|---|
| 1 | -0.41 [-4.04, +3.23] | +1.42 [-2.01, +4.85] |
| 2 | -1.08 [-3.06, +0.89] | -0.11 [-1.75, +1.53] |
| 3 | -1.39 [-3.42, +0.63] | -0.42 [-2.78, +1.95] |
| 4 | +0.01 [-2.86, +2.89] | +0.65 [-2.43, +3.73] |
| 5 | +0.33 [-1.20, +1.87] | +0.80 [-1.49, +3.09] |
| 6 | -0.62 [-2.24, +0.99] | -0.02 [-1.97, +1.93] |
| 7 | +0.22 [-3.00, +3.44] | +0.53 [-2.92, +3.98] |
| 8 | +0.19 [-1.61, +1.99] | -0.18 [-2.76, +2.39] |
| **9** | **+2.00 [-0.17, +4.17]** | +1.10 [-1.31, +3.51] |
| 10 | +1.85 [-0.74, +4.44] | +2.54 [-0.69, +5.76] |

| Criterion | Result |
|---|---|
| Peak not in windows 1–6 and not window 10 | pass (peak is window 9) |
| Window 10 at most 50% of peak | **fail** (92.5% of peak) |
| Windows 1–4 at most 30% of peak | pass (largest is 0.7% of peak) |
| Top-two intervals | overlap, so the peak location is unresolved |

**Verdict: FAIL.**
- The point prediction (window 9) matches.
- The predicted sharp fall in the last window did not occur: window 10 is 1.85 against the peak of 2.00.
- Even without the failure, the peak location would be reported as unresolved, because the window 9
  and window 10 intervals overlap.
- No window's interval excludes zero.
- On stage-averaged accuracy, which is not the registered metric, the peak is window 10.

## Note for the replication

The fresh-seed replication (task 36, `registrations/section4/C.md`) will judge these same criteria again, together with
the uncalibrated prediction from H.
