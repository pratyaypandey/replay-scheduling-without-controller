# Schedulers (MLP runtime)

Standard library only. Each returns integer replay counts per update; the MLP runtime in `src/mlp/` uses them.

- `ramp.py` holds the linear ramp and the integer rounding (`_cumulative_counts`: the running total of counts
  tracks the running total of the target, rounded half up).
- `lr_schedules.py` holds the learning-rate schedules of Table 21: cosine (the harness schedule), constant,
  step decay, warmup then cosine, and reversed cosine.
- `h04.py` is the schedule derived from the learning-rate schedule and momentum (Table 18, row 1; internal
  name H04). It replays in proportion to a momentum-weighted sum of the remaining learning rates, quantized and
  capped. In `experiments/schedule-and-amount` it is scaled to the ramp's replay count (`h04_matched`).

The trainer at scale (`src/scale/sr_train.py`) implements its own schedules: constant, linear ramp, union
sampling, windowed, frozen and Smart Replay.
