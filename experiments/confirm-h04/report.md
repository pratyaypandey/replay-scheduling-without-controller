# H04 registered confirmation analysis

Measured worker summaries only. No raw outputs are opened. Both accuracy metrics are percentage points. Paired two-sided 95% Student t intervals use the five registered fresh seeds, df=4, t=2.7764451051977987. No intervals or verdicts are manufactured from incomplete pairs. Cells and metrics are never pooled.

Available summaries: 280/280. Missing summaries: 0.

P1 selects the larger complete five-seed mean of fixed and Smart separately in each cell/metric. Both baselines must be complete before selection. Its bar is lower bound > -0.5. P2 predicts lower bound > 0 only for original Rot-5 and Het-10 at 2%. All other constant contrasts are descriptive. P3 has no sign prediction; a loss with the entire interval below zero ends O2 as a headline for that cell/metric.

## Original benchmarks

### rot5 at 2%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 86.074000 | 5/5 |
| fixed | 85.396000 | 5/5 |
| smart | 85.088000 | 5/5 |
| constant | 85.052000 | 5/5 |
| linear | 86.118000 | 5/5 |
| linear_matched | 85.644000 | 5/5 |
| union | 81.824000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.6780 [+0.3986, +0.9574] n=5 |
| smart | +0.9860 [+0.5043, +1.4677] n=5 |
| constant | +1.0220 [+0.7309, +1.3131] n=5 |
| linear | -0.0440 [-0.3369, +0.2489] n=5 |
| linear_matched | +0.4300 [+0.3392, +0.5208] n=5 |
| union | +4.2500 [+3.6919, +4.8081] n=5 |

P1 CONFIRMED; better baseline fixed. P2 CONFIRMED. P3 H04_GAIN.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 88.470300 | 5/5 |
| fixed | 87.859533 | 5/5 |
| smart | 87.994933 | 5/5 |
| constant | 87.911067 | 5/5 |
| linear | 88.419767 | 5/5 |
| linear_matched | 88.234800 | 5/5 |
| union | 85.156633 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.6108 [+0.4828, +0.7388] n=5 |
| smart | +0.4754 [+0.3483, +0.6024] n=5 |
| constant | +0.5592 [+0.5098, +0.6087] n=5 |
| linear | +0.0505 [-0.0345, +0.1356] n=5 |
| linear_matched | +0.2355 [+0.2007, +0.2703] n=5 |
| union | +3.3137 [+2.9836, +3.6437] n=5 |

P1 CONFIRMED; better baseline smart. P2 CONFIRMED. P3 H04_GAIN.

### rot5 at 10%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 90.252000 | 5/5 |
| fixed | 90.390000 | 5/5 |
| smart | 90.404000 | 5/5 |
| constant | 90.008000 | 5/5 |
| linear | 90.740000 | 5/5 |
| linear_matched | 90.240000 | 5/5 |
| union | 89.710000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | -0.1380 [-0.3675, +0.0915] n=5 |
| smart | -0.1520 [-0.3917, +0.0877] n=5 |
| constant | +0.2440 [+0.0083, +0.4797] n=5 |
| linear | -0.4880 [-0.6507, -0.3253] n=5 |
| linear_matched | +0.0120 [-0.0497, +0.0737] n=5 |
| union | +0.5420 [+0.2890, +0.7950] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 90.922733 | 5/5 |
| fixed | 90.884500 | 5/5 |
| smart | 90.897800 | 5/5 |
| constant | 90.793267 | 5/5 |
| linear | 91.098000 | 5/5 |
| linear_matched | 90.922833 | 5/5 |
| union | 90.138667 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.0382 [-0.0341, +0.1105] n=5 |
| smart | +0.0249 [-0.0330, +0.0829] n=5 |
| constant | +0.1295 [+0.0236, +0.2353] n=5 |
| linear | -0.1753 [-0.2477, -0.1029] n=5 |
| linear_matched | -0.0001 [-0.0292, +0.0290] n=5 |
| union | +0.7841 [+0.6842, +0.8840] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

### perm5 at 2%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 90.788000 | 5/5 |
| fixed | 90.764000 | 5/5 |
| smart | 90.788000 | 5/5 |
| constant | 90.502000 | 5/5 |
| linear | 90.344000 | 5/5 |
| linear_matched | 90.700000 | 5/5 |
| union | 90.768000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.0240 [-0.1786, +0.2266] n=5 |
| smart | +0.0000 [-0.2533, +0.2533] n=5 |
| constant | +0.2860 [+0.0822, +0.4898] n=5 |
| linear | +0.4440 [+0.2429, +0.6451] n=5 |
| linear_matched | +0.0880 [-0.0667, +0.2427] n=5 |
| union | +0.0200 [-0.1493, +0.1893] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 91.387767 | 5/5 |
| fixed | 91.468300 | 5/5 |
| smart | 91.487600 | 5/5 |
| constant | 91.190067 | 5/5 |
| linear | 91.054467 | 5/5 |
| linear_matched | 91.316167 | 5/5 |
| union | 91.472600 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | -0.0805 [-0.1630, +0.0019] n=5 |
| smart | -0.0998 [-0.1655, -0.0341] n=5 |
| constant | +0.1977 [+0.1352, +0.2602] n=5 |
| linear | +0.3333 [+0.2548, +0.4118] n=5 |
| linear_matched | +0.0716 [+0.0358, +0.1074] n=5 |
| union | -0.0848 [-0.1472, -0.0224] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 H04_GAIN.

### perm5 at 10%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 92.408000 | 5/5 |
| fixed | 92.282000 | 5/5 |
| smart | 92.404000 | 5/5 |
| constant | 92.260000 | 5/5 |
| linear | 92.164000 | 5/5 |
| linear_matched | 92.310000 | 5/5 |
| union | 92.484000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.1260 [+0.0234, +0.2286] n=5 |
| smart | +0.0040 [-0.0875, +0.0955] n=5 |
| constant | +0.1480 [+0.0228, +0.2732] n=5 |
| linear | +0.2440 [+0.0885, +0.3995] n=5 |
| linear_matched | +0.0980 [-0.0053, +0.2013] n=5 |
| union | -0.0760 [-0.2744, +0.1224] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 92.238100 | 5/5 |
| fixed | 92.262400 | 5/5 |
| smart | 92.275133 | 5/5 |
| constant | 92.136333 | 5/5 |
| linear | 92.046967 | 5/5 |
| linear_matched | 92.191500 | 5/5 |
| union | 92.333133 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | -0.0243 [-0.0766, +0.0280] n=5 |
| smart | -0.0370 [-0.0876, +0.0135] n=5 |
| constant | +0.1018 [+0.0419, +0.1616] n=5 |
| linear | +0.1911 [+0.1139, +0.2684] n=5 |
| linear_matched | +0.0466 [+0.0176, +0.0756] n=5 |
| union | -0.0950 [-0.1727, -0.0174] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 H04_GAIN.

### hetero10 at 2%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 85.600000 | 5/5 |
| fixed | 85.612000 | 5/5 |
| smart | 85.268000 | 5/5 |
| constant | 85.524000 | 5/5 |
| linear | 85.606000 | 5/5 |
| linear_matched | 85.662000 | 5/5 |
| union | 85.580000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | -0.0120 [-0.2000, +0.1760] n=5 |
| smart | +0.3320 [-0.1310, +0.7950] n=5 |
| constant | +0.0760 [-0.1393, +0.2913] n=5 |
| linear | -0.0060 [-0.3614, +0.3494] n=5 |
| linear_matched | -0.0620 [-0.2773, +0.1533] n=5 |
| union | +0.0200 [-0.1933, +0.2333] n=5 |

P1 CONFIRMED; better baseline fixed. P2 REFUTED. P3 INCONCLUSIVE.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 88.840246 | 5/5 |
| fixed | 88.572539 | 5/5 |
| smart | 88.611955 | 5/5 |
| constant | 88.524259 | 5/5 |
| linear | 88.627518 | 5/5 |
| linear_matched | 88.732810 | 5/5 |
| union | 88.592156 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.2677 [+0.1988, +0.3366] n=5 |
| smart | +0.2283 [+0.0788, +0.3778] n=5 |
| constant | +0.3160 [+0.2131, +0.4188] n=5 |
| linear | +0.2127 [+0.1088, +0.3166] n=5 |
| linear_matched | +0.1074 [+0.0708, +0.1441] n=5 |
| union | +0.2481 [+0.1476, +0.3486] n=5 |

P1 CONFIRMED; better baseline smart. P2 CONFIRMED. P3 H04_GAIN.

### hetero10 at 10%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 90.224000 | 5/5 |
| fixed | 90.286000 | 5/5 |
| smart | 90.332000 | 5/5 |
| constant | 90.272000 | 5/5 |
| linear | 90.234000 | 5/5 |
| linear_matched | 90.432000 | 5/5 |
| union | 90.552000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | -0.0620 [-0.1642, +0.0402] n=5 |
| smart | -0.1080 [-0.1728, -0.0432] n=5 |
| constant | -0.0480 [-0.1319, +0.0359] n=5 |
| linear | -0.0100 [-0.0974, +0.0774] n=5 |
| linear_matched | -0.2080 [-0.3491, -0.0669] n=5 |
| union | -0.3280 [-0.4967, -0.1593] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 H04_LOSS.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 91.316978 | 5/5 |
| fixed | 91.143455 | 5/5 |
| smart | 91.250898 | 5/5 |
| constant | 91.135957 | 5/5 |
| linear | 91.200786 | 5/5 |
| linear_matched | 91.272498 | 5/5 |
| union | 91.409603 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +0.1735 [+0.1256, +0.2215] n=5 |
| smart | +0.0661 [-0.0363, +0.1684] n=5 |
| constant | +0.1810 [+0.1367, +0.2253] n=5 |
| linear | +0.1162 [+0.0356, +0.1968] n=5 |
| linear_matched | +0.0445 [-0.0258, +0.1147] n=5 |
| union | -0.0926 [-0.1307, -0.0545] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

## Held-out FashionMNIST

### fashion5 at 2%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 79.280000 | 5/5 |
| fixed | 78.054000 | 5/5 |
| smart | 77.660000 | 5/5 |
| constant | 78.200000 | 5/5 |
| linear | 80.108000 | 5/5 |
| linear_matched | 79.284000 | 5/5 |
| union | 62.112000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +1.2260 [+0.0713, +2.3807] n=5 |
| smart | +1.6200 [+0.6890, +2.5510] n=5 |
| constant | +1.0800 [+0.2601, +1.8999] n=5 |
| linear | -0.8280 [-2.0641, +0.4081] n=5 |
| linear_matched | -0.0040 [-0.9153, +0.9073] n=5 |
| union | +17.1680 [+14.6533, +19.6827] n=5 |

P1 CONFIRMED; better baseline fixed. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 86.546833 | 5/5 |
| fixed | 84.496300 | 5/5 |
| smart | 85.600833 | 5/5 |
| constant | 84.793833 | 5/5 |
| linear | 87.161767 | 5/5 |
| linear_matched | 86.254133 | 5/5 |
| union | 72.103400 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +2.0505 [+1.9418, +2.1593] n=5 |
| smart | +0.9460 [+0.2101, +1.6819] n=5 |
| constant | +1.7530 [+1.6329, +1.8731] n=5 |
| linear | -0.6149 [-0.9012, -0.3286] n=5 |
| linear_matched | +0.2927 [+0.0628, +0.5226] n=5 |
| union | +14.4434 [+13.4567, +15.4301] n=5 |

P1 CONFIRMED; better baseline smart. P2 DESCRIPTIVE. P3 H04_GAIN.

### fashion5 at 10%

**final_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 80.504000 | 5/5 |
| fixed | 81.072000 | 5/5 |
| smart | 77.196000 | 5/5 |
| constant | 81.522000 | 5/5 |
| linear | 83.404000 | 5/5 |
| linear_matched | 81.038000 | 5/5 |
| union | 79.556000 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | -0.5680 [-1.3078, +0.1718] n=5 |
| smart | +3.3080 [+0.6477, +5.9683] n=5 |
| constant | -1.0180 [-1.7949, -0.2411] n=5 |
| linear | -2.9000 [-3.7770, -2.0230] n=5 |
| linear_matched | -0.5340 [-1.5055, +0.4375] n=5 |
| union | +0.9480 [+0.1953, +1.7007] n=5 |

P1 REFUTED; better baseline fixed. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

**stage_average_accuracy**

| Arm | Mean accuracy | n |
|---|---:|---:|
| h04 | 87.770967 | 5/5 |
| fixed | 86.466400 | 5/5 |
| smart | 83.925200 | 5/5 |
| constant | 86.926900 | 5/5 |
| linear | 89.068133 | 5/5 |
| linear_matched | 87.842433 | 5/5 |
| union | 84.072867 | 5/5 |

| H04 minus | Mean [95% CI] pp |
|---|---|
| fixed | +1.3046 [+1.0986, +1.5105] n=5 |
| smart | +3.8458 [+2.6543, +5.0372] n=5 |
| constant | +0.8441 [+0.6404, +1.0478] n=5 |
| linear | -1.2972 [-1.6046, -0.9897] n=5 |
| linear_matched | -0.0715 [-0.3449, +0.2020] n=5 |
| union | +3.6981 [+3.4208, +3.9754] n=5 |

P1 CONFIRMED; better baseline fixed. P2 DESCRIPTIVE. P3 INCONCLUSIVE.

## Smart Replay probe cost

Measured one Het-10 2% Smart run, seed 2896159176. Audited full training work was 2,400,000 forward and backward examples. Over 10,800 updates after task zero (216 intervals), probes added 3550 forward and 3550 backward calls, processing 142,000 forward and 142,000 backward examples in total. Per 50 updates that is 16.435185 forward plus 16.435185 backward calls and 657.407407 examples in each direction. There were 207 controller updates.

Probe gradient CPU was 0.539312s, 9.6698% of all gradient CPU (5.577268s) or 10.7050% additional relative to training gradient CPU. On the total CPU denominator (8.772875s), probes were 6.1475%, controller 0.1399%, statistics 1.5000%, combined 7.7875%.

Gradient CPU includes task zero. Total CPU is post-task-zero run CPU plus checkpoint CPU, restoring task zero; excludes dataset setup and model/checkpoint restoration before run timer. Gradient counter overhead is included. No wall-time speedup inferred.

One registered run, not a general estimate; no repeatability spread measured. Controller, statistics and probe categories are separately timed.

## Integrity and evidence classes

The script checks every summary audit and exact work counts, identical source input hashes across available arms for each cell/seed, and equal replay counts plus identical ordered-stream hashes for H04, constant and matched linear. Partial checks are marked incomplete in analysis.json. Missing evidence remains unresolved. Means and intervals are measurements; registered P1/P2 claims and P3 descriptions are separate. No published benchmark bar is cleared here. Recovered historical baseline grids contain 9 fixed-ratio and 20 Smart configurations per original cell, each on two calibration seeds. Held-out settings transfer the Het-10 selections without Fashion tuning. H04 has zero new configurations tuned in this batch and a prior search of 11 completed distinct hypotheses recorded in ARCHIVE.md; these are not an equal tuning-budget comparison. Literal settings and source hashes are in baseline-transcription.json. CONFIRMED denotes a registered fresh-seed comparison only, never a published objective bar.
