# Schedule-and-amount registration (tasks 9 and 11)

Frozen before any arm of this batch runs. Serves O2. Two questions decide whether
H04 survives as a method:

- Q1. At the specified ramp's replay count, is H04's shape better than the ramp's?
- Q2. Under a learning-rate schedule other than cosine, does H04, which recomputes
  its weights from the schedule, beat the ramp, which cannot?

## Learning-rate schedules

`schedulers/lr_schedules.py`, 1200 updates per task, restarting each task, applied
to every task including task zero. Start 0.01, floor 0.0001.

| Name | Learning rate at update r = 0..1199 |
|---|---|
| cosine | 0.0001 + 0.00495 (1 + cos(pi r / 1199)), the harness schedule term for term |
| constant | 0.01 |
| step | 0.01 for r < 600, 0.001 for 600 <= r < 900, 0.0001 after |
| warmup_cosine | 0.0001 + 0.0099 r / 120 for r < 120, then cosine from 0.01 to 0.0001 over r = 120..1199 |
| reversed_cosine | cosine at 1199 - r, rising from 0.0001 to 0.01 |

Only the per-update learning rate changes. SGD momentum 0.9, weight decay 0.0005,
batch 200, model, loss, sampling streams and scoring are unchanged.

## Arms

Each arm replays nothing in task zero. Counts per task with old memory:

1. **H04-default.** `schedulers/h04.py` at influence share 1/5 and cap 3/5. Its
   weights come from the schedule's own per-update learning rates and momentum 0.9.
2. **H04-matched.** The same rule with the influence share solved so the count is
   exactly 120,000 per task, the specified ramp's. `solve_share.py` brackets the
   shares that give that count and takes the shortest decimal inside the bracket.
   No outcome is consulted. The cap stays 3/5 under every schedule because the
   count is reachable.
3. **Ramp.** Linear 0.2 + 0.6 r / 1199, as published. 120,000 per task.
4. **Constant.** Ratio 1/2 throughout. 120,000 per task.

Ramp and constant counts are identical under every schedule.

| Schedule | H04-default per task | H04-default per run | Solved share | Cap |
|---|---:|---:|---:|---:|
| cosine | 80,431 | 321,724 | 0.4232 | 0.6 |
| step | 93,685 | 374,740 | 0.4083 | 0.6 |
| warmup_cosine | 79,019 | 316,076 | 0.426114 | 0.6 |
| constant | 48,375 | 193,500 | 0.499316 | 0.6 |
| reversed_cosine | 79,135 | 316,540 | 0.42663 | 0.6 |

H04-matched, ramp and constant each replay 480,000 examples per run in every cell.
Under constant learning rate, H04-matched is a ratio of 0.498 with a cap-0.6 tail
over the last updates, so it nearly equals the constant arm in that column.
Exact values: `results/schedule-and-amount/arms.json`.

`check_counts.py` asserts every configured run's count equals its target exactly,
that cosine equals the harness schedule term for term, and that H04 at default share
and cap equals the H04 of 577ef7e. It passed on all 341 configurations before this
registration was committed.

## Cells, seeds and runs

- Rot-5 at 2% and 10% memory; split FashionMNIST class-incremental at 10%,
  constructed as in the confirm-h04 registration.
- Five schedules, four arms, five seeds: 300 runs.
- Seeds 3782244435, 936550369, 1118981020, 1690402163, 725674767: fresh-derivation
  indices 5..9 in `seeds/registry.json`, assigned to this batch. Not burned, not used
  by confirm-h04. Indices 10..14 stay held unassigned.
- Same new and old sample streams per seed across arms. Different counts consume
  different-length prefixes.

**Sensitivity, descriptive, no claims.** Cosine only, Rot-5 2% and FashionMNIST 10%,
five seeds. H04 at share 1/10 and 3/10 with cap 3/5, and at cap 1/2 and 7/10 with
share 1/5. These change the replay count; counts are reported with the accuracies.
40 runs.

**Infrastructure check before any arm.** The cosine H04-default run on Rot-5 2%,
confirm-h04 seed 2896159176, must reproduce that run's final and stage-averaged
accuracy within 1e-9. It is not part of the analysis.

## Metrics and analysis

Final average accuracy and stage-averaged accuracy, both reported for every
comparison. Paired two-sided 95% Student t intervals across the five seeds, df 4,
per cell, schedule and metric. No pooling. No arm dropped or added after this file
is committed. No arm is rerun because of its number.

## Predictions

- **Q1.** Under cosine, H04-matched minus ramp. No sign predicted. Reported per cell
  and metric.
- **Q2.** H04-matched minus ramp is larger under step, warmup_cosine and
  reversed_cosine than under cosine, and under reversed_cosine it is positive with
  its interval above zero. Checked per cell on final accuracy. Stage-averaged is
  reported alongside.

## Decision rule

Final accuracy, H04-matched minus ramp, under step and warmup_cosine, in the three cells.

- **KEEP H04** if at least one of those six intervals lies entirely above zero and
  none lies entirely below zero.
- **RETIRE H04** otherwise.

Reversed cosine does not count toward the decision. Nobody trains with it.

## Recording

Each comparison gets a row in `results/results.tsv` and per-seed values in
`results/per_seed.tsv.gz`. The 30 H04-matched minus ramp comparisons (3 cells,
5 schedules, 2 metrics) get position rows for O2 with seed_class fresh. A row is
REFUTED when its interval lies entirely below zero, H04 losing to the ramp. Otherwise
it is CONFIRMED as not losing. The note says whether the interval lies above zero.
A RETIRE decision goes into `results/REFUTED.md`.
