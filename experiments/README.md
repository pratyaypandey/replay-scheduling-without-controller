# Experiments

One folder per batch of runs. Each batch was registered before it ran (see `registrations/`). Each folder has the
scripts that built the run configurations and analyzed the results, the batch report, and the recorded results.

| Folder | Batch | Paper |
|---|---|---|
| `ramp-suffices/` | Main batch at scale, 298 runs: reproduction of Smart Replay, the frozen-schedule test, the tuned controller, ramp vs. constants, ramp end points, the CIFAR-100 response curve (earlier seeds), and ramp vs. Smart Replay in 14 settings | Fig. 1; Tables 2, 3, 4, 6, 7, 13, 15, 16; App. E (bf16) |
| `section4/` | Tests of the quadratic model on networks: response curves across momentum, learning-rate schedule, task length and batch (W); the CIFAR-100 response-curve replication and predictions (C); near-equivalence (E); frozen vs. live controller across batch size (F); Hessian eigenpairs (H); gradient noise against the replay ratio (N) | Table 6 (replication), 12, 14; Sec. 5.7; App. D |
| `confirm-h04/` | MLP benchmarks on fresh seeds: tuned Smart Replay, the linear ramp, constant, union and fixed baselines | Tables 15 (MLP), 17 |
| `schedule-and-amount/` | MLP: the schedule derived from the learning-rate schedule and momentum (`src/schedulers/h04.py`) at the ramp's replay count, across learning-rate schedules | Table 18, row 1 |
| `held-out-amount/` | MLP: ramp amount and Smart Replay's weighting set from forgetting measured on a withheld memory slice | Table 18, rows 2 and 3; App. E |
| `mlp-response-curve/` | MLP (Rot-5): +0.3 replay in one of 12 windows of each task | Table 5; App. E |
| `mlp-round3/` | MLP timing study: ramps vs. constant ratios at equal replay count, and learning-rate controls | Table 4 (equal count); App. E |

## Files in each folder

- `report.md` (`REPORT.md`, `SUMMARY.md`) records the batch's results as written when it finished.
- `runs.tsv.gz` has one row per run: configuration fields, seed, stage-averaged and final accuracy, and the
  accuracy matrix where recorded. `paper/reproduce.py` reads these tables.
- `configs.jsonl.gz` has one run configuration per line, as passed to the trainer.
- `build*.py`, `plan.py` and `e_build.py`/`w_build.py` write configurations. `analyze*.py` and `judge_*.py`
  produce the reports from per-run summaries. `execute.py` ran MLP configurations in parallel on one machine.
- `analysis.json`, `judgement.json` and similar files are the machine-readable outputs of the analysis scripts.

## What is not included

- **Per-run raw outputs.** Per-run summaries, per-update traces, checkpoints and logs are not in this
  repository. The analysis scripts read those per-run summaries, so they run against a fresh set of runs; with
  only this repository, use `runs.tsv.gz`.
- **Configuration paths.** Paths inside configurations and analysis outputs refer to the research repository
  in which the runs were made (`<research-repo>`, `<data-root>`). Before rerunning a configuration, replace them
  with paths under your data root.

## Notes

- **Response-curve runner paths.** `mlp-response-curve/run.py` ran in the research repository against the
  frozen MLP harness that is `src/mlp/` here. Its paths (`ROOT`, `research/hillclimb/...`) refer to that
  repository.
- **Round 3 sources.** `mlp-round3/SCOREBOARD.md` was generated from per-run files that are not included. The
  equal-count rows of Table 4 are the "i − task_count" rows of its T4 (Rot-5) and T5 (Het-10) sections.
- **Earlier internal names.** H04 is the internal name of the schedule in Table 18, row 1. O2 and O4 in reports
  are objectives of the research project.
