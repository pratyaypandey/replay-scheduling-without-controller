# Held-out-amount registration (stage 3)

Frozen before any stage 3 arm runs. Serves O2 and O4.

The idea: measure forgetting on a slice of the buffer that is not replayed during
the current task, and use it to set the replay amount for the next task. It is
tested on two bases, the published ramp and Smart Replay.

## Signal

Each old task's buffer (its first int(len*b) memory entries) splits into five parts
with `numpy.array_split`. During task d, part d mod 5 of every old buffer is withheld
from replay and from Smart probes. The signal is the accuracy on the withheld part at
the start of task d minus the accuracy at its end, in percentage points, averaged over
old tasks. Implementation: `harness/held_out_amount.py`. Unit test
`results/held-out-amount/check_slice.py` passes on 42 benchmark/buffer/task cases
across all four benchmarks and both buffers. Every run also reconstructs its replay
stream and asserts no withheld example is in it.

## Arms

All arms use cosine learning rate, 1200 updates per task, and batch 200.

| # | Arm | Definition |
|---|---|---|
| 1 | Published ramp | `confirm_h04.py` arm `linear`, ratio 0.2 + 0.6 r/1199 |
| 2 | Two-timescale ramp | ramp clip(c + 0.6(r/1199 - 1/2), 0, 1), slice withheld; c starts 1/2; after each task c <- clip(c + 0.02(signal - 3), 0.2, 0.8) |
| 3 | Smart Replay, tuned | `confirm_h04.py` arm `smart`, (gamma, delta-rho) per cell below |
| 4 | Smart Replay plus | arm 3 on the reduced buffer; after each task delta-rho <- clip(delta-rho - 0.2(signal - 1), 0, 6) |
| 5 | Data-share ramp | ramp with c = clip(d/(d+1), 0.2, 0.8), full buffer, no signal |
| 6 | Withheld ramp | arm 2 with c fixed at 1/2: the cost of the slice |
| 7 | Oracle-center ramp | `ramp_center` with the stage 1 best center: a ceiling, not a competitor |

Smart settings for arms 3 and 4:
- Rot-5 2%: (1000, 4). Rot-5 10%: (1000, 0). Perm-5 2%: (100, 4). Het-10 2%: (10, 4).
  These are transcribed from the frozen historical selections.
- FashionMNIST 2%: (1, 0). FashionMNIST 10%: (10, 0). These were selected on design-seed
  validation accuracy from the historical 20-configuration grid, gamma in
  {0.1, 1, 10, 100, 1000} and delta-rho in {0, 0.5, 2, 4}. Ties go to the smaller gamma,
  then the smaller delta-rho.

Oracle centers (stage 1, design seeds, test accuracy):
- Rot-5 2% 0.5, Rot-5 10% 0.6
- Fashion 2% 0.5, Fashion 10% 0.6
- Het-10 2% 0.4, Perm-5 2% 0.3

Where the oracle center is 0.5, arm 7 is identical to arm 1 and the cell has no headroom.

Arms 1 and 3 are bit-identical to confirm-h04. On seed 2896159176, arm 1 matched in all 30
stage 1 runs and arm 3 matched on Rot-5 and Het-10 at 2%, with differences of 0.0 and
identical schedules. The new runner's loop with c = 1/2 on the full buffer also reproduces
arm 1 exactly on Rot-5 and Het-10.

## Development (stage 2, design seeds only)

All selection used design-seed validation final accuracy. The rule picks the highest
mean over the six cells of the paired mean difference against the base. Every
configuration is listed in `results/held-out-amount/dev-analysis.json`.

| Method | Configurations | Frozen | Design-seed result against base |
|---|---:|---|---|
| Two-timescale ramp | 16 | boundary, k 0.02, tol 3 | -0.263 against published ramp; loses in 5 of 6 cells |
| Smart Replay plus | 12 | k_rho -0.2, tol 1 | -0.129 against tuned Smart |
| Smart Replay on Fashion | 20 per buffer | as above | |

The grids were set after measuring the signal on the withheld ramp. Mean per-task
forgetting is 2.5 pp (Perm-5 2%) to 11.9 pp (Fashion 2%). The intra-task variant used
quarter-scale tolerances. The slice alone costs 0.27 to 0.61 pp of validation
accuracy. Neither frozen method beat its base on the design seeds. The fresh test is
run as registered anyway; no arm is changed because of that.

## Cells, seeds and analysis

- Cells: Rot-5 2% and 10%; FashionMNIST 2% and 10%; Het-10 2%; Perm-5 2%.
- Seeds: 4172793494, 532865981, 440041717, 4193416818, 1231222233, which are
  fresh-derivation indices 10..14 in `seeds/registry.json`. No fresh seeds remain
  unassigned after this batch.
- Runs: seven arms, six cells, five seeds, 210 in all. Scored on the official test
  split, final and stage-averaged accuracy.
- Analysis: paired two-sided 95% Student t intervals across the five seeds, df 4,
  per cell. No pooling. No arm added, dropped, retuned or rerun because of its number.

## Decision rules (final accuracy)

- **RAMP WIN** if arm 2 minus arm 1 has its interval above zero in at least two cells
  and below zero in none. Otherwise the ramp base is REFUTED.
- **SMART WIN** if arm 4 minus arm 3 meets the same criterion. Otherwise the Smart base
  is REFUTED.

## Also reported

- Arm 2 minus arm 5: the signal against no signal.
- Arm 6 minus arm 1: the cost of the slice.
- Share of oracle headroom arm 2 recovers per cell: (arm 2 - arm 1) / (arm 7 - arm 1).
  It is reported only where the oracle center differs from 0.5 and arm 7 minus arm 1
  is positive; otherwise "no headroom".

## Recording

Position rows for O2, seed_class fresh: arm 2 minus arm 1 and arm 4 minus arm 3,
per cell, final accuracy. Each row is CONFIRMED when its interval lies above zero,
REFUTED when it lies below zero, and REFUTED with "no gain shown" in the note when it
spans zero. These are better-than claims (README rule 4). A refuted base goes into
`results/REFUTED.md`.
