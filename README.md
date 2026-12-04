# Replay Scheduling without a Controller

Code, results and registrations for

> **Replay Scheduling without a Controller: Back-Loading and Amount Explain Adaptive Replay**
> Pratyay Pandey, Nishant Malpani, Rohan Kosalge, Achyuth Vivek (UC Berkeley), 2026.

Under a fixed compute budget, each example replayed from memory displaces a new one. Adaptive controllers such
as Smart Replay set the replay ratio from gradient statistics. We separate the schedule a controller produces from
its feedback. On class-incremental CIFAR-100 with limited memory, a *frozen* copy of the controller's schedule
does no worse than the live controller. The schedule works because it replays late in each task and because it
uses an amount suited to the setting. A quadratic model explains why late replay is worth most and bounds what
feedback can add.

## Layout

| Path | Contents |
|---|---|
| [`src/scale/`](src/scale) | Trainer for the runs at scale (CIFAR-10/100, Tiny-ImageNet, Rotated-MNIST), with our reimplementation of Smart Replay, static and frozen schedules (`sr_train.py`). Also the Modal launchers, a local runner, and the Hessian and gradient-noise probes. |
| [`src/mlp/`](src/mlp) | Runtime for the small-scale MLP studies (Rot-5, Perm-5, Het-10, split Fashion-MNIST). |
| [`src/schedulers/`](src/schedulers) | Replay-count schedules used by the MLP runtime: the linear ramp, the learning-rate schedules, and the derived schedule in Table 18. |
| [`experiments/`](experiments) | One folder per batch of runs, each with its build and analysis scripts, report, per-run table and run configurations. |
| [`theory/`](theory) | Proofs for Section 4 and Appendices A and C (`T1.md` to `T6.md`, `pillars/`), the quadratic model (`model.py`, `model2.py`), and the numerical checks (`checks/`, `numerics/` for Appendix B). |
| [`registrations/`](registrations) | The files committed before each batch ran: methods, seeds and decision rule (Appendix I). |
| [`records/`](records) | Extracted result rows (`results.tsv`, `per_seed.tsv.gz`) for the MLP studies, read by the theory data comparisons. |
| [`paper/`](paper) | `reproduce.py` recomputes the main-text numbers at scale; `figures.py` redraws Figures 1 and 2. |
| [`PAPER-MAP.md`](PAPER-MAP.md) | Where each table, figure and theorem of the paper comes from. It also maps every file path the paper cites to its location here. |

## Quick start

```bash
pip install -r requirements.txt
```

Recompute the paper's numbers at scale from the recorded runs. This takes seconds and needs no GPU or data:

```bash
python3 paper/reproduce.py
```

```bash
python3 paper/figures.py
```

Run the theory checks, which need only numpy and scipy. Most take seconds; `t2_check.py` takes about 20 minutes:

```bash
python3 theory/checks/t1_check.py
```

```bash
python3 theory/numerics/q2_counter.py --check
```

## Running experiments

Download the data into `data/`, or into `$REPLAY_DATA_ROOT` if it is set:

```bash
python3 src/get_data.py mlp
```

```bash
python3 src/get_data.py scale cifar100
```

**One run at scale.** A config is one JSON object. `experiments/ramp-suffices/configs.jsonl.gz` holds all 298
configs of the main batch, one per line. `experiments/ramp-suffices/build.py` regenerates the 289 configs of
waves 1 and 2. The 9 configs of wave 3 (frozen schedule, tuned controller) depend on earlier runs and are built
with `--frozen` and `--tuned`; the recorded configs include them, and `frozen_schedule.json` holds the frozen
counts. The paper's runs used one A100 per run (Appendix H).

```bash
zcat experiments/ramp-suffices/configs.jsonl.gz | grep '"cifar100-t5-lim-th0-ramp-s1548469598-p1"' > cfg.json
```

```bash
python3 src/scale/sr_train.py cfg.json data out.json
```

**One MLP run.** Configs are in `experiments/{confirm-h04,schedule-and-amount,held-out-amount}/configs.jsonl.gz`.
Set `data_root`, `checkpoint_path` and `output` in a config to paths under your data root, then run:

```bash
python3 -B src/mlp/confirm_h04.py cfg.json
```

An MLP run takes under a minute on one CPU core.

## Reproducibility notes

- **Numbers are recomputed from per-run records.** `paper/reproduce.py` recomputes Tables 2, 3, 4 (rows at
  scale), 6, 7, 13 and 16 from `experiments/*/runs.tsv.gz`, and prints the recorded Table 14. Each table has one
  row per run: configuration, seed, stage-averaged and final accuracy, and the accuracy matrix where recorded.
- **Raw outputs are not included.** Per-run JSON outputs, training traces, checkpoints and logs are not in this
  repository. The analysis scripts in `experiments/` read those per-run summaries, so they run only against a
  fresh set of runs. They show how each reported number was computed.
- **Library versions matter.** Runs at scale used torch 2.5.1 (CUDA 12.4) on A100 GPUs. The MLP runs were on
  CPU; their library versions were not recorded. With the same code, other PyTorch versions change MLP
  accuracies by a few tenths of a point per run.
- **Registration evidence.** Registrations were committed to our research repository before each batch ran.
  Commit ids and times in reports and registrations refer to that repository's history, not to this one.
  `registrations/README.md` lists them.
- **Smart Replay is our reimplementation.** No code was released with Chen et al. (CVPR 2026). Our accuracies
  are 9 to 16 points below published on CIFAR-100 and Tiny-ImageNet (Section 5.2), so comparisons hold within
  our pipeline.

## Citation

```bibtex
@misc{pandey2026replay,
  title  = {Replay Scheduling without a Controller: Back-Loading and Amount Explain Adaptive Replay},
  author = {Pandey, Pratyay and Malpani, Nishant and Kosalge, Rohan and Vivek, Achyuth},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT; see [`LICENSE`](LICENSE).
