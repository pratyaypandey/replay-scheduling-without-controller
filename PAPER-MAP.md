# Paper map

Where each result in the paper comes from. "Code" produced the number; "Record" is where it is written down.
Paths are relative to the repository root.

## Main text and Appendix E

| Paper item | Code | Record |
|---|---|---|
| Fig. 1: replay ratio per update, CIFAR-100 | `src/scale/sr_train.py`; `paper/figures.py` | `paper/data/fig1_replay_ratio.tsv.gz`; `experiments/ramp-suffices/trajectory_*.png` |
| Table 2: reproduction gaps | `src/scale/sr_train.py`; `experiments/ramp-suffices/build.py`, `analyze.py`; `paper/reproduce.py` | `experiments/ramp-suffices/report.md` ("Wave 1 gate"), `runs.tsv.gz` |
| Table 3: frozen schedule vs. live controller; tuned controller | same (items K, L) | `experiments/ramp-suffices/report.md` ("Item K", "Item L"); `frozen_schedule.json` holds the frozen counts |
| Table 4, rows at scale: ramp vs. constants 0.5 to 0.8; extra replay in the last tenth | same (items B, C, F, H) | `experiments/ramp-suffices/report.md` ("Items B, C, F", "Item H") |
| Table 4, equal replay count, Rot-5 and Het-10 | `src/mlp/t1_runner.py`, `t5_runner.py`, `policy_core.py` | `experiments/mlp-round3/SCOREBOARD.md`: T4 rows "i − task_count" (Rot-5), T5 rows "i_minus_task_count" (Het-10) |
| Table 5: MLP response curve (Rot-5, 2%) | `experiments/mlp-response-curve/run.py` | `experiments/mlp-response-curve/REPORT.md`, `results.json`; rows `response_curve/main` in `records/results.tsv` |
| Table 6: CIFAR-100 response curve | `src/scale/sr_train.py`; `experiments/section4/judge_c.py` | Earlier seeds: `experiments/ramp-suffices/report.md` (item H). Replication: `experiments/section4/C/SUMMARY.md`, `judgement.json`, `runs.tsv.gz` |
| Table 7: ramp vs. best Smart Replay, 14 settings | `experiments/ramp-suffices/analyze.py`; `paper/reproduce.py` | `experiments/ramp-suffices/report.md` ("Decision per cell") |
| Section 5.4: registered CIFAR-100 prediction (failed) | `theory/checks/kernel_quick.py` | `registrations/theory/PREDICTION.md`; `experiments/section4/C/existing/SUMMARY.md`, `C/SUMMARY.md` |
| Section 5.7 / App. D: model assumptions and predictions on networks | `src/scale/hessian.py`, `noise.py`; `experiments/section4/*.py` | `experiments/section4/REPORT.md` and `{H,N,W,C,E}/SUMMARY.md` |
| Table 12: Hessian eigenpairs at task boundaries | `src/scale/hessian.py` | `experiments/section4/H/table.md`, `SUMMARY.md`, `hessian/*.json` |
| Table 13: Tiny-ImageNet by budget | as Table 2 | `experiments/ramp-suffices/report.md` |
| Table 14: frozen vs. live across batch size | `src/scale/sr_train.py` (`batch`); `experiments/section4/judge_f.py` | `experiments/section4/F/SUMMARY.md`, `judgement.json`, `per_run.tsv` |
| Table 15: probe overhead | `experiments/ramp-suffices/analyze.py`; `experiments/confirm-h04/analyze.py` | `experiments/ramp-suffices/report.md` (cost table, 2.20%); `experiments/confirm-h04/report.md` (probe cost) |
| Table 16: ramp end points | as Table 2 (item D) | `experiments/ramp-suffices/report.md` ("Item D") |
| Table 17: tuned Smart Replay minus ramp, MLPs | `src/mlp/confirm_h04.py`; `experiments/confirm-h04/analyze.py` | `experiments/confirm-h04/report.md` (arms `smart` and `linear`), `runs.tsv.gz` |
| Table 18: our adaptive methods | `src/schedulers/h04.py`, `src/mlp/confirm_h04.py`, `src/mlp/held_out_amount.py` | Row 1: `experiments/schedule-and-amount/report.md`. Rows 2 and 3: `experiments/held-out-amount/report.md` |
| App. E: response-curve interaction (+0.006); ramp advantage by learning-rate schedule | as Table 5; Round 3 T2 | `experiments/mlp-response-curve/REPORT.md`; `experiments/mlp-round3/SCOREBOARD.md` (T2) |
| App. E: bf16 convention (+1.23) | `src/scale/sr_train.py` (`PIPELINE`) | `registrations/ramp-suffices.md` (Amendment 1); `experiments/ramp-suffices/runs-bf16-gate.tsv.gz` |
| Fig. 2: accuracy after each task | `paper/figures.py` | accuracy matrices in `experiments/ramp-suffices/runs.tsv.gz` |

## Section 4 and Appendices A to C

| Paper result | Proof | Numerical check |
|---|---|---|
| Model (Sec. 4.1, App. A.1 to A.2) | `theory/MODEL.md`, `theory/model.py` | `theory/checks/t1_check.py` |
| Thm 4.1: response kernel | `theory/T1.md` (Thm 1); `theory/pillars/C/THM.md` (C0), `pillars/D/THM.md` (D2) | `theory/checks/t1_check.py`; `pillars/D/checks/d2_momentum.py` |
| Thm 4.2: peak law; Remark A.2; Conjecture A.3 | `theory/T1.md` (Cor. 1); `theory/pillars/D/THM.md` (D1, D3) | `pillars/D/checks/d1_floor.py`, `d3_spectrum.py`; `theory/numerics/q1_peak.py` (Table 9) |
| Thm 4.3 / A.4: single crossing; Prop. 4.4 / A.5: substitutes; Prop. A.6 | `theory/T1.md` (Props. A to C); `theory/pillars/E/THM.md` | `theory/checks/t1_check.py`; `pillars/E/checks/e_check.py`; `theory/numerics/q2_counter.py` (Table 10) |
| Thm 4.5 / A.7 to A.9: late, but not last | `theory/T2.md`; `theory/pillars/C/THM.md` (C4, C7) | `theory/checks/t2_check.py`; `pillars/C/checks/c_check.py`; `theory/numerics/q3_constants.py` |
| Thm 4.6 / A.10, Remark A.11: near-equivalence | `theory/T3.md` | `theory/checks/t3_check.py`; `theory/numerics/q3_constants.py` |
| Thm 4.7 / A.12: limit of feedback | `theory/T5.md` | `theory/checks/t5_check.py`; `theory/numerics/q4_feedback.py` (Table 11) |
| App. C: tasks with different curvature | `theory/T6.md`, `theory/MODEL2.md` | `theory/checks/t6_check.py`, `t6_repair.py`, `model2_check.py` |
| App. D.1: where the model disagrees with the data | `theory/T2.md`, `T3.md`, `pillars/F/THM.md` | `theory/checks/t1_data.py`, `spread_check.py`, `t4_data.py`; `pillars/D/checks/d5_data.py`; `pillars/F/checks/f_lp.py` |

`theory/THEOREMS.md` lists every result of the theory program with its final label (proved, conjecture or
failed) and its check. It includes results the paper does not use and the claims that failed, with
counterexamples.

## Paths cited in the paper

The paper cites file paths in our research repository. They map to this repository as follows.

| Cited in the paper | Here |
|---|---|
| `harness/paper/sr_train.py` | `src/scale/sr_train.py` (adds optional keys used by Section 4 runs; their defaults give the cited file's setting) |
| `results/ramp-suffices/build.py` | `experiments/ramp-suffices/build.py` |
| `results/ramp-suffices/report.md` | `experiments/ramp-suffices/report.md` |
| `harness/t5_runner.py`, `harness/t1_runner.py`, `harness/f4_base.py`, `harness/evaluate_v2.py` | `src/mlp/` (same file names) |
| `schedulers/`, `schedulers/lr_schedules.py` | `src/schedulers/`, `src/schedulers/lr_schedules.py` |
| `results/registrations/` | `registrations/` (with `registrations/section4/` and `registrations/theory/`) |
| Appendix C "proofs are in the project repository" | `theory/T6.md`, `theory/MODEL2.md` |
| Appendix D.1 "results that failed are listed, with counterexamples" | `experiments/section4/REPORT.md`; `theory/THEOREMS.md` |
