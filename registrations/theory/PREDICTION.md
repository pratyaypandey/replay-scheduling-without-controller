# Registered prediction: CIFAR-100 replay response curve

Registered before any CIFAR-100 response-curve result was seen. No file under
`results/` whose name contains both "response" and "cifar" was opened by this
track, before or after this commit. The commit hash and time are recorded in
`REPORT.md` and in `git log` for this file.

## What is being predicted

The experiment: CIFAR-100, ResNet-18, 10 tasks, batch 200, 20 epochs per task
(R = 20 x 5000 / 200 = 500 updates per task), SGD momentum 0.9 with a fresh
optimizer per task, cosine learning rate from 0.1 to 1e-4 within each task.
Response in window w (w = 1..10, equal tenths of each task) = change in final
average accuracy when 0.3 is added to the replay ratio in window w only.

These settings were read (read-only) from the experiment session's
`harness/paper/sr_train.py`; if the run used different R, peak lr, or floor,
the prediction below should be recomputed with `checks/kernel_quick.py`, not
reinterpreted.

## The model behind it (T1, draft)

Quadratic tasks with a shared Hessian H (assumption S in REPORT.md). The mixed
gradient is `H(theta - theta_new) + lambda_t H (theta_new - theta_old)`, so the
replay ratio enters as an additive impulse with a constant direction. With
heavy-ball momentum the effect on the final iterate of raising lambda at step s
is, per eigen-direction of curvature h, `K_h(s) * h * gap`, where `K_h(s)` is the
exact discrete kernel computed in `checks/kernel_quick.py` (to first order it is
`eta_s * prod_{t>s} (1 - eta_t h / (1 - beta))`): the learning rate at s times
the fraction of the displacement that survives the remaining steps. Under cosine
decay this is a hump: the learning-rate factor falls to the floor at the end,
the persistence factor rises toward 1. In continuous time without the floor,
the peak u* = s/R solves `tan(pi u*/2) (1 + tan^2(pi u*/2)) = kappa / pi`,
`kappa = h eta_0 R / (1 - beta)`, so the peak moves late only as the cube root
of kappa.

## Calibration (one fitted constant, disclosed)

kappa was calibrated on the existing MNIST response curve
(`results/results.tsv`, experiment `response_curve/main`, 2% buffer, windows
1..12, 12 points): the single-direction kernel puts the peak at window 10 of 12,
as measured, for kappa_M in [50, 146]. One constant, chosen only to match the
peak window; it was not fitted to the CIFAR curve (which does not yet exist).

Transfer to CIFAR (R 1200 -> 500, peak lr 0.01 -> 0.1) requires an assumption
about how the effective curvature of the relevant directions scales with the
learning rate. Three were tried; none is preferred a priori:

| transfer assumption | kappa_C | predicted peak window |
|---|---|---|
| per-step h*eta_0 invariant | 21 - 61 | 7, 8, 8 |
| sqrt(eta * weight decay) (BN equilibrium) | 66 - 193 | 8, 9, 9 |
| same h, lr x10 | 209 - 609 | 9, 9, 9 |

Every one of the nine cases puts the peak in windows 7 to 9, gives windows 1 to
5 at most 4% of the peak, and drops window 10 to between 4% and 43% of the peak.

## Prediction

1. **Peak window: 9** (70-90% of the task is the predicted band; 9 is the modal
   case, 8 the runner-up).
2. **Shape: hump.** Near-zero (or negative, as on MNIST) response in windows 1
   to 5; rising through windows 6 to 8; peak at 9; **a sharp fall in window 10**,
   to at most half the peak value. The fall is predicted to be sharper than on
   MNIST because the floor-to-peak lr ratio is 1e-3 on CIFAR versus 1e-2 on
   MNIST, so the last tenth gets less learning rate.
3. The peak is at or later than MNIST's relative position (MNIST 0.75-0.83 of
   the task; CIFAR predicted 0.8-0.9).

## What counts as failure

Judged on the across-seed mean response per window:

- **Fails** if the peak (argmax of mean response) is in windows 1 to 6, or is
  window 10.
- **Fails** if window 10's mean response is more than 50% of the peak window's.
- **Fails** if any of windows 1 to 4 has a mean response above 30% of the peak.
- **Partial** (direction right, location wrong) if the peak is window 7.
- **Point prediction wrong but band right** if the peak is window 8.
- If the 95% intervals of the top two windows overlap, the peak location is
  reported as unresolved by the data rather than as a pass.

A failure is to be reported in REPORT.md as a failed prediction of T1, not
explained away. Known reasons it could fail, written down now: CIFAR-100 here is
class-incremental with a 100-way head, which violates the shared-Hessian
assumption badly (old-class logits receive only negative gradient from new
data); BatchNorm statistics drift; the MNIST calibration of kappa may not
transfer under any of the three scalings.
