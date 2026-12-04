# Replay response curves — post hoc discovery

Status: partial: time-limited to complete cells. Completed 145/425 arms. Training/scoring faults: 0.

load check unavailable. All arms ran sequentially on one CPU thread; no subagents or concurrent experiment were launched.
Five newly reserved discovery seeds: 1287639410, 2408204020, 499748596, 70164733, 588332359. All outcomes and schedule selection here are post hoc discovery, not confirmation.
Each window bump replaces 6,000 new examples with replay per task, repeated in tasks 2–5: 24,000 extra replay examples per sequence. Divide the displayed pp effects and interval bounds by 24 for pp per 1,000 added replay examples. These are finite responses to +0.3, not infinitesimal derivatives.
Final old accuracy averages tasks 1–4; newest accuracy is task 5. All tasks are evaluated at each endpoint. The same static profile in each task changes intervening states, so this is not a task-5-only causal response curve.
Intervals are nominal paired Student-t 95% (five seeds, df=4), without multiplicity correction. Samples within equal-exposure arms have matching ordered streams; mixed-batch placement hashes differ as intended. First-task checkpoints are shared and charged once.

## Baseline 0.3, buffer 2%

| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |
|---|---:|---:|---:|
| 1: updates 1–100 | -0.146 [-0.239, -0.053] | -0.140 [-0.255, -0.025] | -0.170 [-0.494, +0.154] |
| 2: updates 101–200 | -0.074 [-0.191, +0.043] | -0.053 [-0.186, +0.081] | -0.160 [-0.406, +0.086] |
| 3: updates 201–300 | -0.018 [-0.111, +0.075] | +0.008 [-0.087, +0.102] | -0.120 [-0.249, +0.009] |
| 4: updates 301–400 | +0.014 [-0.085, +0.113] | +0.035 [-0.086, +0.156] | -0.070 [-0.174, +0.034] |
| 5: updates 401–500 | +0.018 [-0.055, +0.091] | +0.062 [-0.050, +0.175] | -0.160 [-0.321, +0.001] |
| 6: updates 501–600 | +0.044 [-0.083, +0.171] | +0.090 [-0.041, +0.221] | -0.140 [-0.312, +0.032] |
| 7: updates 601–700 | +0.116 [+0.016, +0.216] | +0.180 [+0.053, +0.307] | -0.140 [-0.242, -0.038] |
| 8: updates 701–800 | +0.184 [+0.107, +0.261] | +0.260 [+0.151, +0.369] | -0.120 [-0.249, +0.009] |
| 9: updates 801–900 | +0.234 [+0.107, +0.361] | +0.325 [+0.170, +0.480] | -0.130 [-0.243, -0.017] |
| 10: updates 901–1000 | +0.406 [+0.315, +0.497] | +0.538 [+0.452, +0.623] | -0.120 [-0.282, +0.042] |
| 11: updates 1001–1100 | +0.304 [+0.230, +0.378] | +0.395 [+0.296, +0.494] | -0.060 [-0.232, +0.112] |
| 12: updates 1101–1200 | +0.136 [+0.002, +0.270] | +0.175 [+0.012, +0.338] | -0.020 [-0.091, +0.051] |
| Spread evenly (+0.025) | +0.140 [-0.010, +0.290] | +0.215 [+0.058, +0.372] | -0.160 [-0.332, +0.012] |
| double_02_11 | +0.236 [+0.130, +0.342] | +0.332 [+0.215, +0.450] | -0.150 [-0.361, +0.061] |

Reference accuracy means: average 85.130% (n=5), old 82.718% (n=5), newest 94.780% (n=5).

## Baseline 0.3, buffer 10%

| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |
|---|---:|---:|---:|
| 1: updates 1–100 | -0.080 [-0.233, +0.073] | -0.087 [-0.272, +0.097] | -0.050 [-0.214, +0.114] |
| 2: updates 101–200 | -0.000 [-0.124, +0.124] | +0.010 [-0.093, +0.113] | -0.040 [-0.257, +0.177] |
| 3: updates 201–300 | +0.058 [-0.049, +0.165] | +0.087 [-0.046, +0.221] | -0.060 [-0.152, +0.032] |
| 4: updates 301–400 | +0.036 [-0.017, +0.089] | +0.060 [+0.009, +0.111] | -0.060 [-0.202, +0.082] |
| 5: updates 401–500 | +0.012 [-0.060, +0.084] | +0.053 [-0.045, +0.150] | -0.150 [-0.274, -0.026] |
| 6: updates 501–600 | +0.052 [+0.024, +0.080] | +0.102 [+0.082, +0.123] | -0.150 [-0.320, +0.020] |
| 7: updates 601–700 | +0.124 [+0.080, +0.168] | +0.188 [+0.156, +0.219] | -0.130 [-0.259, -0.001] |
| 8: updates 701–800 | +0.188 [+0.104, +0.272] | +0.277 [+0.170, +0.385] | -0.170 [-0.338, -0.002] |
| 9: updates 801–900 | +0.222 [+0.102, +0.342] | +0.305 [+0.182, +0.428] | -0.110 [-0.221, +0.001] |
| 10: updates 901–1000 | +0.314 [+0.208, +0.420] | +0.427 [+0.315, +0.540] | -0.140 [-0.307, +0.027] |
| 11: updates 1001–1100 | +0.258 [+0.122, +0.394] | +0.342 [+0.207, +0.478] | -0.080 [-0.319, +0.159] |
| 12: updates 1101–1200 | +0.114 [+0.053, +0.175] | +0.165 [+0.114, +0.216] | -0.090 [-0.278, +0.098] |
| Spread evenly (+0.025) | +0.152 [+0.065, +0.239] | +0.210 [+0.116, +0.304] | -0.080 [-0.174, +0.014] |

Reference accuracy means: average 89.954% (n=5), old 88.792% (n=5), newest 94.600% (n=5).

## Baseline 0.1, buffer 2%

| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |
|---|---:|---:|---:|
| 1: updates 1–100 | NOT RUN | NOT RUN | NOT RUN |
| 2: updates 101–200 | NOT RUN | NOT RUN | NOT RUN |
| 3: updates 201–300 | NOT RUN | NOT RUN | NOT RUN |
| 4: updates 301–400 | NOT RUN | NOT RUN | NOT RUN |
| 5: updates 401–500 | NOT RUN | NOT RUN | NOT RUN |
| 6: updates 501–600 | NOT RUN | NOT RUN | NOT RUN |
| 7: updates 601–700 | NOT RUN | NOT RUN | NOT RUN |
| 8: updates 701–800 | NOT RUN | NOT RUN | NOT RUN |
| 9: updates 801–900 | NOT RUN | NOT RUN | NOT RUN |
| 10: updates 901–1000 | NOT RUN | NOT RUN | NOT RUN |
| 11: updates 1001–1100 | NOT RUN | NOT RUN | NOT RUN |
| 12: updates 1101–1200 | NOT RUN | NOT RUN | NOT RUN |
| Spread evenly (+0.025) | NOT RUN | NOT RUN | NOT RUN |
## Baseline 0.1, buffer 10%

| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |
|---|---:|---:|---:|
| 1: updates 1–100 | NOT RUN | NOT RUN | NOT RUN |
| 2: updates 101–200 | NOT RUN | NOT RUN | NOT RUN |
| 3: updates 201–300 | NOT RUN | NOT RUN | NOT RUN |
| 4: updates 301–400 | NOT RUN | NOT RUN | NOT RUN |
| 5: updates 401–500 | NOT RUN | NOT RUN | NOT RUN |
| 6: updates 501–600 | NOT RUN | NOT RUN | NOT RUN |
| 7: updates 601–700 | NOT RUN | NOT RUN | NOT RUN |
| 8: updates 701–800 | NOT RUN | NOT RUN | NOT RUN |
| 9: updates 801–900 | NOT RUN | NOT RUN | NOT RUN |
| 10: updates 901–1000 | NOT RUN | NOT RUN | NOT RUN |
| 11: updates 1001–1100 | NOT RUN | NOT RUN | NOT RUN |
| 12: updates 1101–1200 | NOT RUN | NOT RUN | NOT RUN |
| Spread evenly (+0.025) | NOT RUN | NOT RUN | NOT RUN |
## Baseline 0.5, buffer 2%

| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |
|---|---:|---:|---:|
| 1: updates 1–100 | NOT RUN | NOT RUN | NOT RUN |
| 2: updates 101–200 | NOT RUN | NOT RUN | NOT RUN |
| 3: updates 201–300 | NOT RUN | NOT RUN | NOT RUN |
| 4: updates 301–400 | NOT RUN | NOT RUN | NOT RUN |
| 5: updates 401–500 | NOT RUN | NOT RUN | NOT RUN |
| 6: updates 501–600 | NOT RUN | NOT RUN | NOT RUN |
| 7: updates 601–700 | NOT RUN | NOT RUN | NOT RUN |
| 8: updates 701–800 | NOT RUN | NOT RUN | NOT RUN |
| 9: updates 801–900 | NOT RUN | NOT RUN | NOT RUN |
| 10: updates 901–1000 | NOT RUN | NOT RUN | NOT RUN |
| 11: updates 1001–1100 | NOT RUN | NOT RUN | NOT RUN |
| 12: updates 1101–1200 | NOT RUN | NOT RUN | NOT RUN |
| Spread evenly (+0.025) | NOT RUN | NOT RUN | NOT RUN |
## Baseline 0.5, buffer 10%

| Window / arm | Δ final average pp [95%] | Δ old-task pp [95%] | Δ newest-task pp [95%] |
|---|---:|---:|---:|
| 1: updates 1–100 | NOT RUN | NOT RUN | NOT RUN |
| 2: updates 101–200 | NOT RUN | NOT RUN | NOT RUN |
| 3: updates 201–300 | NOT RUN | NOT RUN | NOT RUN |
| 4: updates 301–400 | NOT RUN | NOT RUN | NOT RUN |
| 5: updates 401–500 | NOT RUN | NOT RUN | NOT RUN |
| 6: updates 501–600 | NOT RUN | NOT RUN | NOT RUN |
| 7: updates 601–700 | NOT RUN | NOT RUN | NOT RUN |
| 8: updates 701–800 | NOT RUN | NOT RUN | NOT RUN |
| 9: updates 801–900 | NOT RUN | NOT RUN | NOT RUN |
| 10: updates 901–1000 | NOT RUN | NOT RUN | NOT RUN |
| 11: updates 1001–1100 | NOT RUN | NOT RUN | NOT RUN |
| 12: updates 1101–1200 | NOT RUN | NOT RUN | NOT RUN |
| Spread evenly (+0.025) | NOT RUN | NOT RUN | NOT RUN |
## Additivity — windows 2 and 11, baseline 0.3, buffer 2%

Interaction = double − window 2 − window 11 + reference, paired within seed. Zero is the additive prediction. A CI covering zero alone does not establish additivity. The separately declared practical tolerance is ±0.3 pp; a CI entirely inside it is reported as practical equivalence for this pair only.

- average: +0.006 [-0.180, +0.192]; no detected interaction; not proof of additivity; within ±0.3 band: True.
- old: -0.010 [-0.221, +0.201]; no detected interaction; not proof of additivity; within ±0.3 band: True.
- newest: +0.070 [-0.169, +0.309]; no detected interaction; not proof of additivity; within ±0.3 band: False.

## Distributed extra replay — linearity check

The additive approximation predicts the evenly spread extra-replay effect as the mean of the 12 bump effects. Residual below is measured spread effect minus that prediction. This jointly checks amplitude linearity and aggregation, not only two-window interaction.

| b | Buffer | Average residual pp [95%] | Old residual | Newest residual |
|---:|---:|---:|---:|---:|
| 0.3 | 2% | +0.038 [-0.064, +0.141] | +0.059 [-0.032, +0.150] | -0.043 [-0.194, +0.109] |
| 0.3 | 10% | +0.044 [-0.017, +0.105] | +0.049 [-0.021, +0.119] | +0.022 [-0.076, +0.121] |

## Additive schedule analysis — no derived schedule trained

For each baseline fit, slope k[w] = mean bump effect[w]/0.3. Predicted change = sum k[w]*(window_mean[w]−b). At any fixed budget, put replay in descending slope order, with at most one fractional boundary window (split exact ties evenly). This is the exact optimizer of that linear approximation over [0,1]. The stored 13 breakpoints describe the full piecewise-linear budget frontier.
This extrapolates below b and above b+0.3 and assumes interactions vanish. It is an optimistic in-sample calculation, not a validated scheduler. A restricted alternative at mean b+0.025 and ratios in [b,b+0.3] is simply the best measured bump, also selected on these discovery seeds.
Constant and span-0.6 mean-preserving linear ramp comparisons use the same integer replay budget. Original deployed H04 is compared only at its own ordinary integer budget; its influence constraint is not confused with exposure.

| Curve fit b | Buffer | Window order (best first) | Predicted gain vs constant at mean b | vs ramp at mean b | Mean absolute ratio distance from ramp |
|---:|---:|---|---:|---:|---:|
| 0.3 | 2% | 10, 11, 9, 8, 12, 7, 6, 5, 4, 3, 2, 1 | +2.297 | +1.367 | 0.300 |
| 0.3 | 10% | 10, 11, 9, 8, 7, 12, 3, 6, 4, 5, 2, 1 | +1.725 | +1.076 | 0.300 |

| Curve fit b | Buffer | Original H04 mean | Predicted optimum gain over H04 at that budget | Mean absolute ratio difference |
|---:|---:|---:|---:|---:|
| 0.3 | 2% | 0.335129 | +1.315 | 0.302 |
| 0.3 | 10% | 0.335129 | +1.050 | 0.302 |

Exact derived count vectors, budget frontiers, per-seed differences, source hashes and completed-work compute counts are in [results.json](results.json). Source outcomes and ordered sample-stream hashes are indexed by raw/index.jsonl. [Seed reservations](SEEDS.json), [protocol/config](CONFIG.json), [smoke](SMOKE.json), and [launch clocks](raw/launches.jsonl).
Setup corrections: the void previous start queried a nonexistent Round 4 protocol path; the restart uses existing public seed metadata. Denied environment probes and corrected pre-training paths are not counted as faults.
No training or metric implementation was changed. No per-task sentinel observations or model fitting were added. Counts include actual training and endpoint evaluation calls/examples. An interrupted partial, if any, remains under raw/ and is excluded from completed-arm totals.

Principles: Prove It Works required a completed smoke result and existing batch audits. Sequence Work into Verifiable Units kept the full launch behind the smoke acceptance check. No subagent review was used, as instructed.


## Final scope and setup record

Completed 145/425 arms: baseline 0.3 at both buffers, five seeds and every requested window, plus the two-bump check. Baselines 0.1 and 0.5 were not run. Dependence on baseline level is unanswered. Most of the 60-minute cap was consumed before the smoke launch. The reduced queue was chosen solely from remaining time and throughput, before inspecting response outcomes. No derived schedule was trained.

Additional corrected setup issues: default Python lacked the research dependencies; switched to the existing lane-b virtualenv. Installed matplotlib there before training. Created raw/ before redirecting the smoke log. These were corrected before training and do not count as faults under the revised contract.

[Completed-cell figure](curves_complete.png) · [PDF](curves_complete.pdf). All original runner source hashes match. Completed-work totals are 140,400,000 forward and backward training examples each, plus 5,850,000 evaluation forward examples. Training/scoring faults: zero.

Timing qualification: training ended at 2026-11-17T20:24:07.830682+00:00, before the original deadline. Final plotting/font-cache initialization finished 1.9 seconds past the 60-minute hard deadline. This was a cap violation in reporting/plot generation, not additional training. No further analysis or experiments were launched.
