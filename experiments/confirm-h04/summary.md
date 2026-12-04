# Fresh H04 confirmation, tasks 3–8

All 280 of 280 registered runs completed and validated. The original six cells pass the P1 no-worse gate in both metrics. No arm was dropped or retuned. Registration 2c86278 precedes confirmation; literal archived baseline settings were committed 56b4589 before the final 40 runs. Five fresh seeds and ten held unassigned seeds remain recorded in seeds/registry.json.

P2 final accuracy fails on Het-10 2%. Held-out10% final no-worse P1 fails. H04 loses to the equal-count ramp on Het-10 10% final, refuting O2 there. No published objective bar is cleared. Complete per-arm means, constituent baseline comparisons, specified-ramp and union comparisons are in report.md.

Historical baseline grids used 9 fixed and 20 Smart configurations per original cell on 2 calibration seeds. H04 had zero new tuning and 11 completed distinct historical hypotheses per ARCHIVE.md; this is not an equal-tuning-budget O1 test. Settings, source hashes and parameter-only transcription proof are in baseline-transcription.json.

All entries below are H04 minus comparator, percentage points with paired 95% t intervals across 5 seeds. P1 uses the better cell/metric mean of fixed and Smart. P2 uses the equal-count constant; its positive prediction applies only to original Rot-5/Het-10 at 2%. Other P2 entries are descriptive. P3 uses the equal-count ramp, with no sign prediction.

## Original benchmarks

| Cell | Metric | P1 | P2 | P3 |
|---|---|---|---|---|
| rot5 2% | final | +0.678 [+0.399, +0.957] | +1.022 [+0.731, +1.313] | +0.430 [+0.339, +0.521] |
| rot5 2% | stage | +0.475 [+0.348, +0.602] | +0.559 [+0.510, +0.609] | +0.235 [+0.201, +0.270] |
| rot5 10% | final | -0.152 [-0.392, +0.088] | +0.244 [+0.008, +0.480] | +0.012 [-0.050, +0.074] |
| rot5 10% | stage | +0.025 [-0.033, +0.083] | +0.129 [+0.024, +0.235] | +0.000 [-0.029, +0.029] |
| perm5 2% | final | +0.000 [-0.253, +0.253] | +0.286 [+0.082, +0.490] | +0.088 [-0.067, +0.243] |
| perm5 2% | stage | -0.100 [-0.166, -0.034] | +0.198 [+0.135, +0.260] | +0.072 [+0.036, +0.107] |
| perm5 10% | final | +0.004 [-0.087, +0.095] | +0.148 [+0.023, +0.273] | +0.098 [-0.005, +0.201] |
| perm5 10% | stage | -0.037 [-0.088, +0.014] | +0.102 [+0.042, +0.162] | +0.047 [+0.018, +0.076] |
| hetero10 2% | final | -0.012 [-0.200, +0.176] | +0.076 [-0.139, +0.291] | -0.062 [-0.277, +0.153] |
| hetero10 2% | stage | +0.228 [+0.079, +0.378] | +0.316 [+0.213, +0.419] | +0.107 [+0.071, +0.144] |
| hetero10 10% | final | -0.108 [-0.173, -0.043] | -0.048 [-0.132, +0.036] | -0.208 [-0.349, -0.067] |
| hetero10 10% | stage | +0.066 [-0.036, +0.168] | +0.181 [+0.137, +0.225] | +0.044 [-0.026, +0.115] |

## Held-out split FashionMNIST

| Cell | Metric | P1 | P2 | P3 |
|---|---|---|---|---|
| fashion5 2% | final | +1.226 [+0.071, +2.381] | +1.080 [+0.260, +1.900] | -0.004 [-0.915, +0.907] |
| fashion5 2% | stage | +0.946 [+0.210, +1.682] | +1.753 [+1.633, +1.873] | +0.293 [+0.063, +0.523] |
| fashion5 10% | final | -0.568 [-1.308, +0.172] | -1.018 [-1.795, -0.241] | -0.534 [-1.506, +0.438] |
| fashion5 10% | stage | +1.305 [+1.099, +1.511] | +0.844 [+0.640, +1.048] | -0.071 [-0.345, +0.202] |

Held-out fixed and Smart transfer Het-10 design-selected settings, with zero Fashion tuning. They are not Fashion-tuned baselines.

## Small tasks

Task 7 remains BLOCKED. The original retained rows do not identify matching constant ratios and replay counts, so a saving percentage is unavailable. See task7-summary.md; no new runs were added for task 7.

Task 8 is DONE from one registered Het-10 2% Smart run. Extra calls per 50 replay-stage updates are 16.435185 forward and 16.435185 backward, processing 657.407407 examples in each direction. Probes are 9.6698% of gradient CPU, 10.7050% additional relative to training-gradient CPU, and 6.1475% of total training/evaluation CPU including task zero. Controller/statistics plus probes are 7.7875% of that total CPU. These are one-run measurements, not an end-to-end speedup.

The output-only stage metric preserved pinned final 86.15 exactly, absolute error zero. Source verification and all 277 recorded fresh means/intervals recomputed from per-seed values pass. Historical result records remain unchanged prefixes.

## Task status

| Task | Status |
|---|---|
| 3 Seeds | DONE |
| 4 Stage metric | DONE |
| 5 Full confirmation | DONE, registered test complete with explicit refutations |
| 6 Ramp and union comparison | DONE |
| 7 Historical replay saving | BLOCKED, missing retained evidence |
| 8 Probe cost | DONE |

## check.py status

```text
objective best status  rows  refuted 
O1        DEV          5     0       
O2        CONFIRMED    87    12      
O3        UNTESTED     1     0       
O4        CONFIRMED    27    1       

published numbers: 19 recorded, 3 still to transcribe
tasks: 15 TODO, 1 BLOCKED, 8 DONE
```

CONFIRMED in this status table is the best fresh comparison evidence recorded for that objective. It does not erase its refuted cells or mean its universal claim passed.

## Review attention

Artifact review uses gpt-6.1-sol, OpenAI-only. All 280 configuration hashes and source/audit checks pass; prior 240 summaries are unchanged. Archived literal settings and grid counts are independently verified. Summaries alone have no launch timestamps; the coordinator tool sequence records the config commit before worker launch. Raw logs and outside-scope transcripts were not reviewed by the coordinator. Task 7 replay savings remain unavailable. Prove It Works drove reproduction and recomputation; Explain the Number separated metric and timing denominators; Build the Lever produced rerunnable analysis and recording scripts.
