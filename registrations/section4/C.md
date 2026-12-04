# C registration: CIFAR-100 response curve, fresh replication

Registered before any C replication run. Task 36. The existing-data judgement of the 4.9 prediction is
in `results/C/existing/SUMMARY.md` (FAIL: window 10 was 92% of the peak).

## Design

Taken from the 4.9 registration and ramp-suffices item H:
- CIFAR-100, ResNet-18, paper setting (`section4/sr_train4.py` defaults: 5 tasks, R = 1000, lr 0.1 cosine to
  1e-4, momentum 0.9, batch 200, fp32 pipeline p1), 10% memory;
- baseline: constant replay ratio 0.3;
- treatment: +0.3 in one of 10 equal windows (window of update r = (10 r)//R) of every task with memory;
- 11 arms x 5 fresh seeds, indices 64–68 (1631883495, 2614205325, 3284229578, 719686066, 2656897126) = 55 runs;
- all 5 seeds run even if early seeds look decisive.

Clipping to [0, 1] cannot bind: 0.3 + 0.3 = 0.6. This is confirmed from the realized replay counts.
Metric: final average accuracy (the registered metric), window minus baseline, paired by seed, 95% t intervals.
Stage-averaged accuracy is reported alongside. Judging: `section4/judge_c.py`.

## Prediction 1: the registered 4.9 prediction

Copied verbatim from `theory/ramp/PREDICTION.md`, origin/theory-ramp commit
b9d3daf97958defbf7e467830488ab8f96219621 (2026-11-18 11:39:00 -0800). The prediction says to recompute
it at this setting's R = 1000, which gives window 9 as the mode (`results/C/existing/recompute_R1000.txt`),
so the point prediction is unchanged.

> ## Prediction
>
> 1. **Peak window: 9** (70-90% of the task is the predicted band; 9 is the modal
>    case, 8 the runner-up).
> 2. **Shape: hump.** Near-zero (or negative, as on MNIST) response in windows 1
>    to 5; rising through windows 6 to 8; peak at 9; **a sharp fall in window 10**,
>    to at most half the peak value. The fall is predicted to be sharper than on
>    MNIST because the floor-to-peak lr ratio is 1e-3 on CIFAR versus 1e-2 on
>    MNIST, so the last tenth gets less learning rate.
> 3. The peak is at or later than MNIST's relative position (MNIST 0.75-0.83 of
>    the task; CIFAR predicted 0.8-0.9).
>
> ## What counts as failure
>
> Judged on the across-seed mean response per window:
>
> - **Fails** if the peak (argmax of mean response) is in windows 1 to 6, or is
>   window 10.
> - **Fails** if window 10's mean response is more than 50% of the peak window's.
> - **Fails** if any of windows 1 to 4 has a mean response above 30% of the peak.
> - **Partial** (direction right, location wrong) if the peak is window 7.
> - **Point prediction wrong but band right** if the peak is window 8.
> - If the 95% intervals of the top two windows overlap, the peak location is
>   reported as unresolved by the data rather than as a pass.
>
> A failure is to be reported in REPORT.md as a failed prediction of T1, not
> explained away. Known reasons it could fail, written down now: CIFAR-100 here is
> class-incremental with a 100-way head, which violates the shared-Hessian
> assumption badly (old-class logits receive only negative gradient from new
> data); BatchNorm statistics drift; the MNIST calibration of kappa may not
> transfer under any of the three scalings.

Each failure criterion is judged on its own, with the peak-location qualifiers as written.

## Prediction 2: uncalibrated, from H (judged separately)

Derived mechanically by `section4/c_predict.py` from the H measurements, before any C replication run
(`results/C/prediction_from_H.json`):
- Exact kernel of Theorem 4.2(a), with beta 0.9 and the paper's eta_t.
- One direction per measured top-20 L_mix eigenvalue (+ wd), all 6 CIFAR-100 checkpoints (120 directions).
- Weight h_i. Window response = sum_i h_i sum_{s in window} G_i(s), computed in log scale.
- Predicted: windows 1–9 negative, window 10 positive, peak window 10.

Criteria:
- **2a (peak):** PASS if the measured peak (argmax of mean final response) is in window 9 or 10.
- **2b (sign):** PASS if at least 5 of windows 1–9 have a negative mean final response.

**Disclosure.** Every measured direction is unstable at the peak lr (eta_0 h = 5.9–64 > 3.8), so the
literal model is outside its stated validity. Prediction 2 is its literal output.
- The kernel was mandated by the spec (Q1 kernels at the measured kappa_eff, weight proportional to h_i).
- Three handling choices were made by the experimenter after the item H curve (peak 9, window 10 at 92%)
  had been seen:
  1. L_mix eigenvalues plus weight decay;
  2. pooling all checkpoints;
  3. log-scale evaluation through the unstable phase.
- On the item H data, 2a would pass (peak 9). 2b would fail: only 4 of windows 1–9 are negative
  (windows 1, 2, 3 and 6). So the prediction is not blind to the old curve. Only this fresh replication tests it.

## Prediction 3: the calibrated W transfer (already registered)

`prereg/W.md` (57c3557) predicts peak window 8 for this exact setting (anchor resnet_beta0.9, kappa
transferred from the Rot-5 calibration). It is judged here as well:
- PASS if the measured peak is in windows 7–9.
- The W anchor run (3 seeds) measured window 10.
