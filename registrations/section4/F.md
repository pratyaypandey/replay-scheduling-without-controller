# F registration: feedback vs batch size (tests 4.7's N ∝ 1/b)

Registered before any F run. Task 38. Runs on Modal GPU once billing is enabled.

## Setup

- **Benchmark:** CIFAR-100, limited memory (10%), base budget (theta 0), paper setting in
  `section4/sr_train4.py` (fp32 pipeline p1).
- **Batch size:** b in {50, 200, 800}, with R ∝ 1/b so the number of training examples per task is fixed
  (R = 4000, 1000, 250 per task). The learning rate schedule is unchanged per update (lr 0.1 cosine to 1e-4).
- **Controller:**
  - live Smart Replay at the paper's limited-memory settings: tau 0.2, drho 2, gamma 1, z 50,
    probe size 40;
  - z is kept at 50 updates for every b, so the number of controller updates per task scales with R;
  - this is stated rather than adjusted.
- **Frozen schedule:** at each b, the realized per-update replay counts of a live Smart Replay source run
  on fresh seed index 83 (3919008099) are replayed unchanged on the test seeds. This is the item K
  procedure.
- **Test seeds:** fresh indices 84–88 (34534708, 2484000051, 602697291, 1161245057, 3753680926).
  Each b has 5 live and 5 frozen runs on the same seeds, so 3 source + 30 test runs in all.
  Configs are in `section4/configs/F/`.

## Metric

d_b = live minus frozen, stage-averaged accuracy (the item K metric), paired over the 5 test seeds.
Final accuracy is reported alongside.

## Predictions and decision rules

1. **The controller's advantage does not grow with b.** PASS unless the paired 95% t interval of
   d_800 - d_50 (per seed: (live - frozen) at 800 minus (live - frozen) at 50) lies entirely above 0.
   The point estimates and intervals of d_50, d_200 and d_800 are reported.
2. **No feedback advantage at large batch.** PASS if the paired 95% t interval of d_800 includes 0.

## Note

Item K measured d_200 = -0.92 [-1.88, +0.05] (frozen S0 minus live, reported as +0.92) on other seeds.
F re-measures d_200 on fresh seeds.
