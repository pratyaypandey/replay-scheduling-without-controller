# Round 3 timing scoreboard

Status: complete; STOP after report.
Generated from frozen artifacts at 2026-11-16 17:15:33 UTC.

**Selected path: rule i, the mean-preserving clipped linear ramp with task-count exposure and span 0.6.**
Family ranking used calibration seeds only, before new evaluation training. The full T1 gate passes, the constant-learning-rate gain survives, and the nominated rule passes the 10% safeguard. T5 is a prespecified stress test and cannot change the family nomination. The sealed confirmation remains unauthorized and unopened.

| Front | Verdict | Evidence |
|---|---|---|
| T1 | PASS: all 34 directional comparisons have positive lower 95% bounds | `t1/evidence.json` |
| T2 | CONTINUE: constant-LR gain survives; reverse-LR result shows a material interaction | `t2/interactions.json` |
| T3 | Gain survives pure batches at both calibration-selected placements; excessive delay can hurt | `t3/summary.json` |
| T4 | Rule i nominated on calibration and eligible on evaluation | `t4/evidence.json` |
| T5 | Matched-exposure timing gain survives; ramp loses to CAL-fixed at both buffers | `t5/summary.json` |

All accuracy and forgetting figures below are percentage points. Higher accuracy and lower forgetting are better. Paired intervals are unadjusted two-sided 95% t intervals over five fixed evaluation seeds, not simultaneous bounds or general proofs. The discovery seeds have been used in earlier rounds; this is not independent confirmation. Every table names its evidence file, which links the per-seed raw runs. Exact count/hash audits establish finite implementation properties; performance claims are empirical.

## Seal and scope

`Public seal manifest`: reserved seeds 104729, 130363, 155921, 196613, 262147; split-MNIST-5-class-incremental-v1, shared ten-class head, five digit-pair tasks. Archive commitment `15da6a03a6826170df4aa2ee3e102953326164a5319b76a153d84a0db0395273`; recipe commitment `bf23c805ac087e05cc94e67b10678908f1b8e22ba14ad787f2375515ea97dfc0`. This seals a specification and seed recipe, not precomputed outcomes. It uses existing MNIST images under a new protocol, not an independent image corpus. No reserved training/evaluation was run. Final integrity checking uses metadata only.

Primary setting: 1,200 updates/domain, batch 200, five rotated domains, 2%/10% buffers, SGD with the inherited F4 architecture and splits. Calibration seeds 2027/2029; evaluation seeds 1729, 2718, 31415, 16180, 14142. See `PROTOCOL.md` for frozen definitions and stop rules.

## T1: exposure-matched profiles

All 370 logical runs completed (335 new, 35 exact audited reuses). All 34 late-minus-early or ramp-minus-reverse comparisons pass the frozen directional gate. This does **not** assert that every late profile beats constant: delaying until the remaining replay ratio reaches one can be harmful. E=0.7,s=0.4 is infeasible because its required ratio exceeds one, so both directions are NOT RUN. Integer count vectors reverse exactly; old/new ordered sample streams and totals match. Individual batch hashes differ across placements as expected; each was reconstructed against its own counts. Evidence: `t1/evaluation_index.json`, `t1/audit/final_audit.json`.

### T1, buffer 2%

| Profile | Accuracy | Forgetting | Δ accuracy vs same-E constant [95%] | Δ forgetting [95%] |
|---|---|---|---|---|
| constant_E0.5 | 85.418 | 8.967 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| constant_E0.6 | 85.484 | 8.122 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| constant_E0.7 | 85.244 | 7.250 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| early_E0.5_s0.1 | 85.316 | 8.838 | -0.102 [-0.151, -0.053] | -0.130 [-0.220, -0.040] |
| early_E0.5_s0.25 | 83.936 | 10.180 | -1.482 [-1.630, -1.334] | +1.213 [+1.011, +1.414] |
| early_E0.5_s0.4 | 79.486 | 15.345 | -5.932 [-6.351, -5.513] | +6.378 [+5.655, +7.100] |
| early_E0.6_s0.1 | 85.168 | 7.938 | -0.316 [-0.490, -0.142] | -0.185 [-0.386, +0.016] |
| early_E0.6_s0.25 | 82.992 | 9.848 | -2.492 [-2.654, -2.330] | +1.725 [+1.339, +2.111] |
| early_E0.6_s0.4 | 65.182 | 30.430 | -20.302 [-21.551, -19.053] | +22.308 [+20.796, +23.819] |
| early_E0.7_s0.1 | 84.800 | 6.875 | -0.444 [-0.586, -0.302] | -0.375 [-0.635, -0.115] |
| early_E0.7_s0.25 | 79.958 | 10.637 | -5.286 [-6.026, -4.546] | +3.387 [+2.577, +4.198] |
| late_E0.5_s0.1 | 85.890 | 8.180 | +0.472 [+0.233, +0.711] | -0.788 [-1.067, -0.508] |
| late_E0.5_s0.25 | 86.324 | 7.052 | +0.906 [+0.648, +1.164] | -1.915 [-2.230, -1.600] |
| late_E0.5_s0.4 | 86.600 | 5.420 | +1.182 [+0.797, +1.567] | -3.548 [-3.967, -3.128] |
| late_E0.6_s0.1 | 85.904 | 7.340 | +0.420 [+0.126, +0.714] | -0.782 [-0.999, -0.566] |
| late_E0.6_s0.25 | 86.402 | 5.795 | +0.918 [+0.727, +1.109] | -2.327 [-2.528, -2.127] |
| late_E0.6_s0.4 | 84.340 | 3.635 | -1.144 [-1.993, -0.295] | -4.487 [-5.279, -3.696] |
| late_E0.7_s0.1 | 85.754 | 6.290 | +0.510 [+0.208, +0.812] | -0.960 [-1.318, -0.602] |
| late_E0.7_s0.25 | 85.970 | 4.563 | +0.726 [+0.480, +0.972] | -2.687 [-3.247, -2.128] |
| ramp_E0.5_a0.2 | 85.690 | 8.672 | +0.272 [+0.091, +0.453] | -0.295 [-0.462, -0.128] |
| ramp_E0.5_a0.4 | 85.960 | 8.330 | +0.542 [+0.313, +0.771] | -0.638 [-0.887, -0.388] |
| ramp_E0.5_a0.6 | 86.228 | 7.953 | +0.810 [+0.487, +1.133] | -1.015 [-1.303, -0.727] |
| ramp_E0.6_a0.2 | 85.756 | 7.817 | +0.272 [+0.168, +0.376] | -0.305 [-0.445, -0.165] |
| ramp_E0.6_a0.4 | 86.014 | 7.625 | +0.530 [+0.331, +0.729] | -0.498 [-0.761, -0.234] |
| ramp_E0.6_a0.6 | 86.244 | 7.327 | +0.760 [+0.496, +1.024] | -0.795 [-1.008, -0.582] |
| ramp_E0.7_a0.2 | 85.648 | 6.970 | +0.404 [+0.280, +0.528] | -0.280 [-0.520, -0.040] |
| ramp_E0.7_a0.4 | 85.900 | 6.860 | +0.656 [+0.575, +0.737] | -0.390 [-0.570, -0.210] |
| ramp_E0.7_a0.6 | 86.226 | 6.497 | +0.982 [+0.717, +1.247] | -0.753 [-1.085, -0.420] |
| reverse_E0.5_a0.2 | 85.066 | 9.267 | -0.352 [-0.452, -0.252] | +0.300 [+0.255, +0.345] |
| reverse_E0.5_a0.4 | 84.758 | 9.535 | -0.660 [-0.726, -0.594] | +0.568 [+0.470, +0.665] |
| reverse_E0.5_a0.6 | 84.312 | 9.965 | -1.106 [-1.310, -0.902] | +0.998 [+0.651, +1.344] |
| reverse_E0.6_a0.2 | 85.110 | 8.417 | -0.374 [-0.533, -0.215] | +0.295 [+0.117, +0.473] |
| reverse_E0.6_a0.4 | 84.722 | 8.650 | -0.762 [-0.909, -0.615] | +0.528 [+0.313, +0.742] |
| reverse_E0.6_a0.6 | 84.296 | 8.918 | -1.188 [-1.328, -1.048] | +0.795 [+0.527, +1.063] |
| reverse_E0.7_a0.2 | 84.818 | 7.518 | -0.426 [-0.575, -0.277] | +0.268 [+0.048, +0.487] |
| reverse_E0.7_a0.4 | 84.354 | 7.735 | -0.890 [-1.062, -0.718] | +0.485 [+0.273, +0.697] |
| reverse_E0.7_a0.6 | 83.684 | 8.017 | -1.560 [-1.892, -1.228] | +0.767 [+0.324, +1.211] |

### T1, buffer 10%

| Profile | Accuracy | Forgetting | Δ accuracy vs same-E constant [95%] | Δ forgetting [95%] |
|---|---|---|---|---|
| constant_E0.5 | 90.330 | 2.765 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| constant_E0.6 | 90.414 | 2.310 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| constant_E0.7 | 90.202 | 2.130 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| early_E0.5_s0.1 | 90.270 | 2.683 | -0.060 [-0.233, +0.113] | -0.083 [-0.311, +0.146] |
| early_E0.5_s0.25 | 88.942 | 4.127 | -1.388 [-1.689, -1.087] | +1.362 [+0.914, +1.811] |
| early_E0.5_s0.4 | 84.604 | 9.470 | -5.726 [-6.438, -5.014] | +6.705 [+5.811, +7.599] |
| early_E0.6_s0.1 | 90.122 | 2.370 | -0.292 [-0.378, -0.206] | +0.060 [+0.034, +0.086] |
| early_E0.6_s0.25 | 88.242 | 3.957 | -2.172 [-2.631, -1.713] | +1.647 [+0.885, +2.410] |
| early_E0.6_s0.4 | 70.270 | 25.185 | -20.144 [-22.194, -18.094] | +22.875 [+20.427, +25.323] |
| early_E0.7_s0.1 | 89.822 | 2.205 | -0.380 [-0.497, -0.263] | +0.075 [-0.075, +0.225] |
| early_E0.7_s0.25 | 85.600 | 5.457 | -4.602 [-5.373, -3.831] | +3.328 [+2.366, +4.289] |
| late_E0.5_s0.1 | 90.482 | 2.412 | +0.152 [-0.016, +0.320] | -0.353 [-0.621, -0.084] |
| late_E0.5_s0.25 | 90.440 | 2.105 | +0.110 [-0.081, +0.301] | -0.660 [-0.920, -0.400] |
| late_E0.5_s0.4 | 90.056 | 1.955 | -0.274 [-0.527, -0.021] | -0.810 [-1.078, -0.542] |
| late_E0.6_s0.1 | 90.584 | 2.028 | +0.170 [+0.096, +0.244] | -0.282 [-0.451, -0.114] |
| late_E0.6_s0.25 | 90.438 | 1.690 | +0.024 [-0.092, +0.140] | -0.620 [-0.756, -0.484] |
| late_E0.6_s0.4 | 87.618 | 1.215 | -2.796 [-2.994, -2.598] | -1.095 [-1.257, -0.933] |
| late_E0.7_s0.1 | 90.428 | 1.758 | +0.226 [+0.054, +0.398] | -0.372 [-0.482, -0.263] |
| late_E0.7_s0.25 | 89.638 | 1.220 | -0.564 [-0.738, -0.390] | -0.910 [-1.196, -0.624] |
| ramp_E0.5_a0.2 | 90.514 | 2.580 | +0.184 [+0.088, +0.280] | -0.185 [-0.323, -0.047] |
| ramp_E0.5_a0.4 | 90.666 | 2.397 | +0.336 [+0.258, +0.414] | -0.368 [-0.460, -0.275] |
| ramp_E0.5_a0.6 | 90.676 | 2.340 | +0.346 [+0.211, +0.481] | -0.425 [-0.607, -0.243] |
| ramp_E0.6_a0.2 | 90.566 | 2.202 | +0.152 [+0.034, +0.270] | -0.108 [-0.196, -0.019] |
| ramp_E0.6_a0.4 | 90.674 | 2.115 | +0.260 [+0.143, +0.377] | -0.195 [-0.299, -0.091] |
| ramp_E0.6_a0.6 | 90.796 | 1.933 | +0.382 [+0.187, +0.577] | -0.377 [-0.450, -0.305] |
| ramp_E0.7_a0.2 | 90.450 | 2.045 | +0.248 [+0.055, +0.441] | -0.085 [-0.257, +0.087] |
| ramp_E0.7_a0.4 | 90.588 | 1.898 | +0.386 [+0.195, +0.577] | -0.232 [-0.442, -0.023] |
| ramp_E0.7_a0.6 | 90.740 | 1.705 | +0.538 [+0.388, +0.688] | -0.425 [-0.573, -0.277] |
| reverse_E0.5_a0.2 | 90.114 | 2.987 | -0.216 [-0.387, -0.045] | +0.222 [-0.004, +0.449] |
| reverse_E0.5_a0.4 | 89.908 | 3.208 | -0.422 [-0.551, -0.293] | +0.443 [+0.303, +0.582] |
| reverse_E0.5_a0.6 | 89.568 | 3.543 | -0.762 [-0.966, -0.558] | +0.778 [+0.499, +1.056] |
| reverse_E0.6_a0.2 | 90.172 | 2.475 | -0.242 [-0.307, -0.177] | +0.165 [+0.101, +0.229] |
| reverse_E0.6_a0.4 | 89.854 | 2.717 | -0.560 [-0.611, -0.509] | +0.407 [+0.313, +0.502] |
| reverse_E0.6_a0.6 | 89.576 | 2.825 | -0.838 [-1.058, -0.618] | +0.515 [+0.106, +0.924] |
| reverse_E0.7_a0.2 | 89.970 | 2.170 | -0.232 [-0.339, -0.125] | +0.040 [-0.069, +0.149] |
| reverse_E0.7_a0.4 | 89.642 | 2.357 | -0.560 [-0.742, -0.378] | +0.228 [-0.002, +0.457] |
| reverse_E0.7_a0.6 | 89.248 | 2.463 | -0.954 [-1.221, -0.687] | +0.333 [+0.024, +0.641] |

Directional falsifiers, from `t1/evidence.json`:

| Buffer | Positive − negative profile | Δ accuracy [95%] | Δ forgetting [95%] |
|---|---|---|---|
| 2% | late_E0.5_s0.1 − early_E0.5_s0.1 | +0.574 [+0.357, +0.791] | -0.658 [-0.848, -0.467] |
| 2% | late_E0.5_s0.25 − early_E0.5_s0.25 | +2.388 [+1.995, +2.781] | -3.128 [-3.521, -2.734] |
| 2% | late_E0.5_s0.4 − early_E0.5_s0.4 | +7.114 [+6.441, +7.787] | -9.925 [-10.632, -9.218] |
| 2% | ramp_E0.5_a0.2 − reverse_E0.5_a0.2 | +0.624 [+0.419, +0.829] | -0.595 [-0.756, -0.434] |
| 2% | ramp_E0.5_a0.4 − reverse_E0.5_a0.4 | +1.202 [+0.939, +1.465] | -1.205 [-1.480, -0.930] |
| 2% | ramp_E0.5_a0.6 − reverse_E0.5_a0.6 | +1.916 [+1.403, +2.429] | -2.012 [-2.586, -1.439] |
| 2% | late_E0.6_s0.1 − early_E0.6_s0.1 | +0.736 [+0.442, +1.030] | -0.597 [-0.855, -0.340] |
| 2% | late_E0.6_s0.25 − early_E0.6_s0.25 | +3.410 [+3.171, +3.649] | -4.053 [-4.535, -3.570] |
| 2% | late_E0.6_s0.4 − early_E0.6_s0.4 | +19.158 [+17.593, +20.723] | -26.795 [-28.319, -25.271] |
| 2% | ramp_E0.6_a0.2 − reverse_E0.6_a0.2 | +0.646 [+0.424, +0.868] | -0.600 [-0.872, -0.328] |
| 2% | ramp_E0.6_a0.4 − reverse_E0.6_a0.4 | +1.292 [+1.058, +1.526] | -1.025 [-1.283, -0.767] |
| 2% | ramp_E0.6_a0.6 − reverse_E0.6_a0.6 | +1.948 [+1.619, +2.277] | -1.590 [-1.968, -1.212] |
| 2% | late_E0.7_s0.1 − early_E0.7_s0.1 | +0.954 [+0.726, +1.182] | -0.585 [-0.901, -0.269] |
| 2% | late_E0.7_s0.25 − early_E0.7_s0.25 | +6.012 [+5.276, +6.748] | -6.075 [-7.060, -5.090] |
| 2% | ramp_E0.7_a0.2 − reverse_E0.7_a0.2 | +0.830 [+0.756, +0.904] | -0.548 [-0.877, -0.218] |
| 2% | ramp_E0.7_a0.4 − reverse_E0.7_a0.4 | +1.546 [+1.353, +1.739] | -0.875 [-1.184, -0.566] |
| 2% | ramp_E0.7_a0.6 − reverse_E0.7_a0.6 | +2.542 [+2.310, +2.774] | -1.520 [-1.841, -1.199] |
| 10% | late_E0.5_s0.1 − early_E0.5_s0.1 | +0.212 [+0.023, +0.401] | -0.270 [-0.659, +0.119] |
| 10% | late_E0.5_s0.25 − early_E0.5_s0.25 | +1.498 [+1.292, +1.704] | -2.022 [-2.542, -1.503] |
| 10% | late_E0.5_s0.4 − early_E0.5_s0.4 | +5.452 [+4.923, +5.981] | -7.515 [-8.295, -6.735] |
| 10% | ramp_E0.5_a0.2 − reverse_E0.5_a0.2 | +0.400 [+0.245, +0.555] | -0.407 [-0.610, -0.205] |
| 10% | ramp_E0.5_a0.4 − reverse_E0.5_a0.4 | +0.758 [+0.620, +0.896] | -0.810 [-0.965, -0.655] |
| 10% | ramp_E0.5_a0.6 − reverse_E0.5_a0.6 | +1.108 [+0.847, +1.369] | -1.202 [-1.603, -0.802] |
| 10% | late_E0.6_s0.1 − early_E0.6_s0.1 | +0.462 [+0.336, +0.588] | -0.342 [-0.523, -0.162] |
| 10% | late_E0.6_s0.25 − early_E0.6_s0.25 | +2.196 [+1.734, +2.658] | -2.267 [-3.136, -1.399] |
| 10% | late_E0.6_s0.4 − early_E0.6_s0.4 | +17.348 [+15.482, +19.214] | -23.970 [-26.401, -21.539] |
| 10% | ramp_E0.6_a0.2 − reverse_E0.6_a0.2 | +0.394 [+0.267, +0.521] | -0.273 [-0.387, -0.158] |
| 10% | ramp_E0.6_a0.4 − reverse_E0.6_a0.4 | +0.820 [+0.743, +0.897] | -0.602 [-0.690, -0.515] |
| 10% | ramp_E0.6_a0.6 − reverse_E0.6_a0.6 | +1.220 [+0.924, +1.516] | -0.893 [-1.260, -0.525] |
| 10% | late_E0.7_s0.1 − early_E0.7_s0.1 | +0.606 [+0.418, +0.794] | -0.447 [-0.614, -0.281] |
| 10% | late_E0.7_s0.25 − early_E0.7_s0.25 | +4.038 [+3.233, +4.843] | -4.237 [-5.222, -3.253] |
| 10% | ramp_E0.7_a0.2 − reverse_E0.7_a0.2 | +0.480 [+0.259, +0.701] | -0.125 [-0.194, -0.056] |
| 10% | ramp_E0.7_a0.4 − reverse_E0.7_a0.4 | +0.946 [+0.772, +1.120] | -0.460 [-0.588, -0.332] |
| 10% | ramp_E0.7_a0.6 − reverse_E0.7_a0.6 | +1.492 [+1.233, +1.751] | -0.758 [-0.928, -0.587] |

Strongest objection: the weakest directional interval is near zero and intervals are unadjusted. Rejection of these early/reversed profiles establishes directionality within this grid, not universal late-replay superiority. What changed: exposure alone cannot explain the observed differences in this harness.

## T2: learning-rate controls

Constant LR=0.00505; reverse cosine applies the original within-domain sequence in reverse, 0.0001→0.01. Calibration froze s=0.25 at 2% and s=0.10 at 10%, before these control evaluations. The selected late-minus-constant gain remains positive under constant LR at both buffers, so the prespecified stop does not fire. Reversing the LR changes the selected 2% gain to a significant loss. Evidence: `t2/selection.json`, `t2/evaluation_index.json`, `t2/interactions.json`.

| LR | Buffer | Profile | Accuracy | Forgetting | Δ accuracy vs constant [95%] | Δ forgetting [95%] |
|---|---|---|---|---|---|---|
| constant | 2% | constant | 85.228 | 8.340 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| constant | 2% | early_0.10 | 81.518 | 13.922 | -3.710 [-4.073, -3.347] | +5.582 [+5.055, +6.110] |
| constant | 2% | early_0.25 | 75.868 | 21.253 | -9.360 [-9.769, -8.951] | +12.912 [+12.454, +13.371] |
| constant | 2% | early_0.40 | 61.726 | 38.642 | -23.502 [-24.719, -22.285] | +30.303 [+28.827, +31.778] |
| constant | 2% | late_0.10 | 85.516 | 7.630 | +0.288 [+0.003, +0.573] | -0.710 [-1.024, -0.396] |
| constant | 2% | late_0.25 | 85.788 | 6.098 | +0.560 [+0.216, +0.904] | -2.242 [-2.705, -1.780] |
| constant | 2% | late_0.40 | 82.848 | 3.327 | -2.380 [-3.182, -1.578] | -5.013 [-5.642, -4.383] |
| constant | 10% | constant | 90.228 | 2.540 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| constant | 10% | early_0.10 | 86.652 | 7.787 | -3.576 [-3.897, -3.255] | +5.248 [+4.770, +5.725] |
| constant | 10% | early_0.25 | 80.436 | 15.898 | -9.792 [-10.818, -8.766] | +13.358 [+12.055, +14.660] |
| constant | 10% | early_0.40 | 64.724 | 35.405 | -25.504 [-27.070, -23.938] | +32.865 [+30.881, +34.849] |
| constant | 10% | late_0.10 | 90.348 | 2.240 | +0.120 [+0.023, +0.217] | -0.300 [-0.523, -0.077] |
| constant | 10% | late_0.25 | 90.220 | 1.942 | -0.008 [-0.248, +0.232] | -0.597 [-0.918, -0.277] |
| constant | 10% | late_0.40 | 86.452 | 0.915 | -3.776 [-4.371, -3.181] | -1.625 [-1.927, -1.323] |
| reverse_cosine | 2% | constant | 85.204 | 8.303 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| reverse_cosine | 2% | early_0.10 | 79.322 | 17.138 | -5.882 [-6.220, -5.544] | +8.835 [+8.131, +9.539] |
| reverse_cosine | 2% | early_0.25 | 71.006 | 28.175 | -14.198 [-14.673, -13.723] | +19.872 [+19.063, +20.682] |
| reverse_cosine | 2% | early_0.40 | 59.854 | 42.113 | -25.350 [-26.392, -24.308] | +33.810 [+32.641, +34.979] |
| reverse_cosine | 2% | late_0.10 | 85.126 | 7.658 | -0.078 [-0.221, +0.065] | -0.645 [-0.959, -0.331] |
| reverse_cosine | 2% | late_0.25 | 84.872 | 6.137 | -0.332 [-0.574, -0.090] | -2.165 [-2.597, -1.733] |
| reverse_cosine | 2% | late_0.40 | 78.878 | 3.248 | -6.326 [-6.954, -5.698] | -5.055 [-5.963, -4.147] |
| reverse_cosine | 10% | constant | 90.112 | 2.598 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| reverse_cosine | 10% | early_0.10 | 83.742 | 11.875 | -6.370 [-7.329, -5.411] | +9.277 [+8.025, +10.530] |
| reverse_cosine | 10% | early_0.25 | 74.228 | 24.260 | -15.884 [-17.202, -14.566] | +21.663 [+19.925, +23.400] |
| reverse_cosine | 10% | early_0.40 | 61.774 | 39.865 | -28.338 [-29.630, -27.046] | +37.267 [+35.615, +38.920] |
| reverse_cosine | 10% | late_0.10 | 90.036 | 2.348 | -0.076 [-0.274, +0.122] | -0.250 [-0.523, +0.023] |
| reverse_cosine | 10% | late_0.25 | 89.962 | 1.888 | -0.150 [-0.487, +0.187] | -0.710 [-1.232, -0.188] |
| reverse_cosine | 10% | late_0.40 | 84.194 | 0.900 | -5.918 [-6.735, -5.101] | -1.698 [-2.006, -1.389] |

Selected gain interactions: (late−constant) under control LR minus the same pair under original cosine. Positive would mean the control enlarges the timing gain.

| Buffer | Control LR | Late profile | Accuracy interaction [95%] | Forgetting interaction [95%] |
|---|---|---|---|---|
| 2% | constant | late_0.25 | -0.358 [-0.515, -0.201] | +0.085 [-0.218, +0.388] |
| 2% | reverse_cosine | late_0.25 | -1.250 [-1.420, -1.080] | +0.162 [-0.176, +0.501] |
| 10% | constant | late_0.10 | -0.050 [-0.132, +0.032] | -0.018 [-0.169, +0.134] |
| 10% | reverse_cosine | late_0.10 | -0.246 [-0.398, -0.094] | +0.032 [-0.386, +0.451] |

Strongest objection: this tests two prespecified LR controls at E=0.6; it does not establish LR independence of the selected T4 ramp. What changed: batch timing is not solely an artifact of cosine decay, but its benefit is materially LR-dependent.

## T3: unmixed batches

Both comparator and late arm use only pure new or pure replay batches. Replay/new totals and ordered source streams are identical. This tests whether the effect survives without mixed batches; group size and temporal grouping also change. Evidence: `t3/summary.json`, `t3/evaluation_index.json`.

| Buffer | Profile | Accuracy | Forgetting |
|---|---|---|---|
| 2% | pure_constant_E0.5 | 85.472 | 8.913 |
| 2% | pure_late_E0.5_s0.1 | 85.868 | 8.208 |
| 2% | pure_late_E0.5_s0.25 | 86.332 | 7.055 |
| 2% | pure_late_E0.5_s0.4 | 86.556 | 5.465 |
| 2% | pure_constant_E0.6 | 85.490 | 8.090 |
| 2% | pure_late_E0.6_s0.1 | 85.930 | 7.280 |
| 2% | pure_late_E0.6_s0.25 | 86.384 | 5.802 |
| 2% | pure_late_E0.6_s0.4 | 84.340 | 3.635 |
| 2% | pure_constant_E0.7 | 85.232 | 7.245 |
| 2% | pure_late_E0.7_s0.1 | 85.750 | 6.312 |
| 2% | pure_late_E0.7_s0.25 | 86.030 | 4.550 |
| 10% | pure_constant_E0.5 | 90.340 | 2.750 |
| 10% | pure_late_E0.5_s0.1 | 90.448 | 2.470 |
| 10% | pure_late_E0.5_s0.25 | 90.450 | 2.093 |
| 10% | pure_late_E0.5_s0.4 | 90.006 | 1.997 |
| 10% | pure_constant_E0.6 | 90.358 | 2.392 |
| 10% | pure_late_E0.6_s0.1 | 90.530 | 2.048 |
| 10% | pure_late_E0.6_s0.25 | 90.448 | 1.712 |
| 10% | pure_late_E0.6_s0.4 | 87.618 | 1.215 |
| 10% | pure_constant_E0.7 | 90.198 | 2.130 |
| 10% | pure_late_E0.7_s0.1 | 90.466 | 1.735 |
| 10% | pure_late_E0.7_s0.25 | 89.660 | 1.237 |

| Buffer | E | s | Pure late−constant accuracy [95%] | Pure late−constant forgetting [95%] | Accuracy gain change vs mixed [95%] |
|---|---|---|---|---|---|
| 2% | 0.5 | 0.1 | +0.396 [+0.130, +0.662] | -0.705 [-1.020, -0.390] | -0.076 [-0.120, -0.032] |
| 2% | 0.5 | 0.25 | +0.860 [+0.561, +1.159] | -1.858 [-2.283, -1.432] | -0.046 [-0.144, +0.052] |
| 2% | 0.5 | 0.4 | +1.084 [+0.701, +1.467] | -3.448 [-3.882, -3.013] | -0.098 [-0.157, -0.039] |
| 2% | 0.6 | 0.1 | +0.440 [+0.136, +0.744] | -0.810 [-0.977, -0.643] | +0.020 [-0.144, +0.184] |
| 2% | 0.6 | 0.25 | +0.894 [+0.733, +1.055] | -2.288 [-2.420, -2.155] | -0.024 [-0.125, +0.077] |
| 2% | 0.6 | 0.4 | -1.150 [-1.964, -0.336] | -4.455 [-5.177, -3.733] | -0.006 [-0.134, +0.122] |
| 2% | 0.7 | 0.1 | +0.518 [+0.310, +0.726] | -0.932 [-1.137, -0.728] | +0.008 [-0.128, +0.144] |
| 2% | 0.7 | 0.25 | +0.798 [+0.465, +1.131] | -2.695 [-3.195, -2.195] | +0.072 [-0.084, +0.228] |
| 10% | 0.5 | 0.1 | +0.108 [-0.092, +0.308] | -0.280 [-0.545, -0.015] | -0.044 [-0.127, +0.039] |
| 10% | 0.5 | 0.25 | +0.110 [-0.058, +0.278] | -0.658 [-0.916, -0.399] | +0.000 [-0.074, +0.074] |
| 10% | 0.5 | 0.4 | -0.334 [-0.571, -0.097] | -0.753 [-1.019, -0.486] | -0.060 [-0.113, -0.007] |
| 10% | 0.6 | 0.1 | +0.172 [+0.042, +0.302] | -0.345 [-0.571, -0.119] | +0.002 [-0.146, +0.150] |
| 10% | 0.6 | 0.25 | +0.090 [+0.036, +0.144] | -0.680 [-0.908, -0.452] | +0.066 [-0.071, +0.203] |
| 10% | 0.6 | 0.4 | -2.740 [-2.978, -2.502] | -1.177 [-1.338, -1.017] | +0.056 [-0.032, +0.144] |
| 10% | 0.7 | 0.1 | +0.268 [+0.015, +0.521] | -0.395 [-0.576, -0.214] | +0.042 [-0.085, +0.169] |
| 10% | 0.7 | 0.25 | -0.538 [-0.737, -0.339] | -0.893 [-1.157, -0.628] | +0.026 [-0.111, +0.163] |

Verdict: gain survives at both calibration-selected placements, while several excessive-delay profiles remain harmful. Mixed batches are not necessary for the selected timing effect. No profile was chosen from this evaluation table.
Endpoint decomposition shows a retention–plasticity tradeoff: all sixteen forgetting contrasts improve, but four average-accuracy contrasts worsen. At the selected 2% E=0.6,s=0.25 pure placement, newest-task accuracy falls 1.750 points [−2.297,−1.203] while average accuracy rises. Source: `t3/final_audit.json`.

## T4: zero-sweep rules and path selection

Rule i uses E=d/(d+1), span 0.6, and solves the clipped-ramp intercept to retain this exact mean. The exact old-presentation targets in domains 2–5 are 120000, 160000, 180000, 192000. Rule ii triggers on new sentinel CE ≤ mean old sentinel CE; iii on crossing one-step marginal rates. All rules end at the same targets. No thresholds were fitted. Rule i uses no loss/gradient observations and has no discrete switch. Full count/ratio trajectories are in the raw files indexed by `t4/evaluation_index.json`; state and switch evidence: `t4/switches.json`.

| Family | Calibration paired gain over CAL-best fixed at 2% |
|---|---|
| i | +1.718750 |
| ii | +0.390625 |
| iii | +0.078125 |

Source: `t4/selection.json`. Rule i was frozen before new evaluation runs. Best fixed ratios selected on calibration are 0.6 at 2% and 0.5 at 10%. Prior-round calibrated two-phase arms are reused with provenance; they were not reselected here.

| Buffer | Arm | Accuracy | Forgetting |
|---|---|---|---|
| 2% | fixed_0.6 | 85.484 | 8.122 |
| 2% | i | 86.722 | 5.895 |
| 2% | ii | 85.734 | 6.795 |
| 2% | iii | 85.730 | 6.803 |
| 2% | task_count | 85.622 | 6.937 |
| 2% | two_phase | 86.402 | 5.795 |
| 10% | fixed_0.5 | 90.330 | 2.765 |
| 10% | i | 90.662 | 1.438 |
| 10% | ii | 90.310 | 1.833 |
| 10% | iii | 90.294 | 1.850 |
| 10% | task_count | 90.232 | 1.873 |
| 10% | two_phase | 90.330 | 2.765 |

Paired comparisons from `t4/evidence.json`. Comparisons to task_count match replay exposure exactly; fixed/two-phase comparisons match training sample counts but can differ in total replay exposure.

| Buffer | Rule − comparator | Exposure matched? | Δ accuracy [95%] | Δ forgetting [95%] |
|---|---|---|---|---|
| 2% | i − task_count | yes | +1.100 [+1.027, +1.173] | -1.043 [-1.223, -0.862] |
| 2% | i − fixed_0.6 | no | +1.238 [+0.989, +1.487] | -2.228 [-2.366, -2.089] |
| 2% | i − two_phase | no | +0.320 [+0.164, +0.476] | +0.100 [-0.019, +0.219] |
| 2% | ii − task_count | yes | +0.112 [-0.022, +0.246] | -0.142 [-0.199, -0.086] |
| 2% | ii − fixed_0.6 | no | +0.250 [-0.117, +0.617] | -1.327 [-1.621, -1.034] |
| 2% | ii − two_phase | no | -0.668 [-0.906, -0.430] | +1.000 [+0.744, +1.256] |
| 2% | iii − task_count | yes | +0.108 [-0.040, +0.256] | -0.135 [-0.199, -0.071] |
| 2% | iii − fixed_0.6 | no | +0.246 [-0.152, +0.644] | -1.320 [-1.618, -1.022] |
| 2% | iii − two_phase | no | -0.672 [-0.988, -0.356] | +1.008 [+0.693, +1.322] |
| 10% | i − task_count | yes | +0.430 [+0.233, +0.627] | -0.435 [-0.590, -0.280] |
| 10% | i − fixed_0.5 | no | +0.332 [+0.086, +0.578] | -1.328 [-1.581, -1.074] |
| 10% | i − two_phase | no | +0.332 [+0.086, +0.578] | -1.328 [-1.581, -1.074] |
| 10% | ii − task_count | yes | +0.078 [+0.020, +0.136] | -0.040 [-0.202, +0.122] |
| 10% | ii − fixed_0.5 | no | -0.020 [-0.188, +0.148] | -0.932 [-1.138, -0.727] |
| 10% | ii − two_phase | no | -0.020 [-0.188, +0.148] | -0.932 [-1.138, -0.727] |
| 10% | iii − task_count | yes | +0.062 [-0.066, +0.190] | -0.023 [-0.165, +0.120] |
| 10% | iii − fixed_0.5 | no | -0.036 [-0.294, +0.222] | -0.915 [-1.151, -0.679] |
| 10% | iii − two_phase | no | -0.036 [-0.294, +0.222] | -0.915 [-1.151, -0.679] |

Switch updates (zero-based) in evaluation seed order 1729,2718,31415,16180,14142. Every listed switch was natural; no forced-budget switch was needed. Source: `t4/switches.json`.

| Buffer | Rule | Domain | Switch updates by seed | Forced |
|---|---|---|---|---|
| 2% | ii | 2 | 31, 24, 26, 38, 41 | 0 |
| 2% | ii | 3 | 13, 22, 22, 15, 19 | 0 |
| 2% | ii | 4 | 11, 12, 20, 12, 13 | 0 |
| 2% | ii | 5 | 12, 13, 13, 12, 12 | 0 |
| 2% | iii | 2 | 18, 23, 4, 5, 20 | 0 |
| 2% | iii | 3 | 4, 15, 15, 15, 16 | 0 |
| 2% | iii | 4 | 12, 11, 15, 12, 11 | 0 |
| 2% | iii | 5 | 13, 13, 12, 11, 12 | 0 |
| 10% | ii | 2 | 31, 24, 26, 38, 41 | 0 |
| 10% | ii | 3 | 14, 26, 27, 17, 20 | 0 |
| 10% | ii | 4 | 13, 12, 20, 13, 15 | 0 |
| 10% | ii | 5 | 12, 14, 13, 13, 13 | 0 |
| 10% | iii | 2 | 18, 23, 4, 5, 20 | 0 |
| 10% | iii | 3 | 14, 15, 10, 15, 16 | 0 |
| 10% | iii | 4 | 12, 11, 13, 11, 12 | 0 |
| 10% | iii | 5 | 11, 12, 11, 11, 11 | 0 |

Strongest objection: CAL uses only two seeds and the discovery benchmark/seeds are reused across rounds. The ramp is a selected candidate requiring sealed confirmation, not a broadly validated scheduler. What changed: the parameter-free ramp beats both the exact-exposure constant and the calibrated fixed comparator; the more costly sentinel-trigger rules were not selected. Their observations are charged below.

Final-task tradeoff, from `t4/endpoint_tradeoffs.json`. The primary selection metric is average accuracy; it does not impose no degradation of the newest task. These are read-only endpoint decompositions, not new selection tests.

| Buffer | Contrast | Newest-task accuracy difference [95%] | Mean old-task accuracy difference [95%] |
|---|---|---|---|
| 2% | i_minus_task_count | +0.450 [+0.133, +0.767] | +1.262 [+1.189, +1.336] |
| 2% | i_minus_fixed_0.6 | -1.900 [-2.288, -1.512] | +2.023 [+1.788, +2.257] |
| 2% | i_minus_two_phase | -0.170 [-0.520, +0.180] | +0.443 [+0.266, +0.619] |
| 10% | i_minus_task_count | -0.790 [-1.701, +0.121] | +0.735 [+0.536, +0.934] |
| 10% | i_minus_fixed_0.5 | -3.620 [-4.547, -2.693] | +1.320 [+1.098, +1.542] |
| 10% | i_minus_two_phase | -3.620 [-4.547, -2.693] | +1.320 [+1.098, +1.542] |


## T5: heterogeneous ten-task stress test

Task sequence Rot0, Perm0, Rot10, Perm1, Rot25, Perm2, Rot90, Perm3, Rot135, Perm4; public transformations and split hashes: `t5/BENCHMARK-MANIFEST.json`. The original T4 nomination stays frozen. Fixed and practical Smart Replay hyperparameters are selected only on T5 calibration seeds. Allocation compares a common source-CDF uniform sampler with a calibrated ten-profile oracle on the last two domains, at identical replay counts. Source identities can differ in this allocation test by design.

Sources: `t5/summary.json`, `t5/selection.json`, `t5/switches_and_clipping.json`.

| Buffer | Fixed ratio | Smart gamma, delta-rho | Allocation profile |
|---|---|---|---|
| 2% | 0.3 | [10.0, 4.0] | 2 |
| 10% | 0.3 | [100.0, 0.5] | 6 |

| Buffer | Arm | Accuracy | Forgetting |
|---|---|---|---|
| 2% | i | 84.290 | 8.002 |
| 2% | ii | 83.254 | 8.316 |
| 2% | iii | 83.116 | 8.418 |
| 2% | task_count | 83.022 | 8.724 |
| 2% | fixed | 85.304 | 8.967 |
| 2% | smart | 84.874 | 9.711 |
| 2% | allocation_uniform | 83.014 | 8.722 |
| 2% | allocation_selected | 83.160 | 8.576 |
| 10% | i | 89.506 | 2.471 |
| 10% | ii | 88.896 | 2.504 |
| 10% | iii | 88.716 | 2.624 |
| 10% | task_count | 88.850 | 2.727 |
| 10% | fixed | 90.304 | 3.640 |
| 10% | smart | 90.320 | 3.558 |
| 10% | allocation_uniform | 88.836 | 2.753 |
| 10% | allocation_selected | 88.834 | 2.764 |

| Buffer | Contrast | Exposure matched? | Δ accuracy [95%] | Δ forgetting [95%] |
|---|---|---|---|---|
| 2% | i_minus_fixed | no | -1.014 [-1.299, -0.729] | -0.964 [-1.236, -0.693] |
| 2% | i_minus_task_count | yes | +1.268 [+0.754, +1.782] | -0.722 [-1.326, -0.119] |
| 2% | ii_minus_fixed | no | -2.050 [-2.342, -1.758] | -0.651 [-1.051, -0.251] |
| 2% | ii_minus_task_count | yes | +0.232 [-0.108, +0.572] | -0.409 [-0.767, -0.051] |
| 2% | iii_minus_fixed | no | -2.188 [-2.563, -1.813] | -0.549 [-1.101, +0.003] |
| 2% | iii_minus_task_count | yes | +0.094 [-0.142, +0.330] | -0.307 [-0.528, -0.086] |
| 2% | smart_minus_fixed | no | -0.430 [-0.957, +0.097] | +0.744 [+0.211, +1.278] |
| 2% | smart_minus_task_count | no | +1.852 [+1.570, +2.134] | +0.987 [+0.530, +1.443] |
| 2% | allocation_selected_minus_uniform | yes | +0.146 [+0.077, +0.215] | -0.147 [-0.226, -0.067] |
| 10% | i_minus_fixed | no | -0.798 [-1.042, -0.554] | -1.169 [-1.467, -0.871] |
| 10% | i_minus_task_count | yes | +0.656 [+0.484, +0.828] | -0.256 [-0.582, +0.071] |
| 10% | ii_minus_fixed | no | -1.408 [-1.654, -1.162] | -1.136 [-1.414, -0.858] |
| 10% | ii_minus_task_count | yes | +0.046 [-0.192, +0.284] | -0.222 [-0.588, +0.143] |
| 10% | iii_minus_fixed | no | -1.588 [-1.809, -1.367] | -1.016 [-1.189, -0.842] |
| 10% | iii_minus_task_count | yes | -0.134 [-0.335, +0.067] | -0.102 [-0.325, +0.121] |
| 10% | smart_minus_fixed | no | +0.016 [-0.081, +0.113] | -0.082 [-0.199, +0.034] |
| 10% | smart_minus_task_count | no | +1.470 [+1.322, +1.618] | +0.831 [+0.514, +1.149] |
| 10% | allocation_selected_minus_uniform | yes | -0.002 [-0.077, +0.073] | +0.011 [-0.088, +0.110] |

Direct comparison with the practical Smart Replay reimplementation, from `t5/nominated_vs_smart.json`. Training presentations match; replay exposure and total compute do not. The ramp has no sentinel/probe observations, while Smart Replay costs are charged below. Both accuracy intervals favor Smart Replay, so these runs do not establish an accuracy improvement over it.

| Buffer | Ramp − Smart accuracy [95%] | Ramp − Smart forgetting [95%] |
|---|---|---|
| 2% | -0.584 [-1.146, -0.022] | -1.709 [-2.271, -1.147] |
| 10% | -0.814 [-1.005, -0.623] | -1.087 [-1.342, -0.831] |

T5 verdict: the nominated ramp loses to calibration-selected fixed replay at both buffer sizes. It does not transfer as the best overall scheduler on this heterogeneous sequence. This does not alter the frozen primary nomination; it is a material limitation on that candidate.
At exact task-count exposure, the ramp has positive paired lower bounds at both buffers.

Per-arm evaluation costs below are totals across five seeds, including shared logical work. They describe the comparator cost, not incremental physical execution. Extra observations/probes are forward examples; boundary probes also incur the listed backward examples. Calibration search and physical reuse are separately charged below.

| Buffer | Arm | Logical training examples | Training F calls | Extra observation/probe F examples | Extra probe B examples |
|---|---|---|---|---|---|
| 2% | i | 12,000,000 | 101,790 | 0 | 0 |
| 2% | ii | 12,000,000 | 112,550 | 1,785,856 | 0 |
| 2% | iii | 12,000,000 | 113,091 | 1,433,088 | 0 |
| 2% | task_count | 12,000,000 | 114,000 | 0 | 0 |
| 2% | fixed | 12,000,000 | 114,000 | 0 | 0 |
| 2% | smart | 12,000,000 | 97,450 | 662,000 | 662,000 |
| 2% | allocation_uniform | 12,000,000 | 114,000 | 0 | 0 |
| 2% | allocation_selected | 12,000,000 | 114,000 | 0 | 0 |
| 10% | i | 12,000,000 | 101,790 | 0 | 0 |
| 10% | ii | 12,000,000 | 112,457 | 1,997,312 | 0 |
| 10% | iii | 12,000,000 | 113,093 | 1,431,296 | 0 |
| 10% | task_count | 12,000,000 | 114,000 | 0 | 0 |
| 10% | fixed | 12,000,000 | 114,000 | 0 | 0 |
| 10% | smart | 12,000,000 | 102,100 | 476,000 | 476,000 |
| 10% | allocation_uniform | 12,000,000 | 114,000 | 0 | 0 |
| 10% | allocation_selected | 12,000,000 | 114,000 | 0 | 0 |

| Buffer | Rule | Domain | Switch updates by seed (F=forced) |
|---|---|---|---|
| 2% | ii | 2 | 95, 50, 49, 66, 45 |
| 2% | ii | 3 | 103, 16, 6, 84, 105 |
| 2% | ii | 4 | 27, 51, 35, 29, 47 |
| 2% | ii | 5 | 22, 36, 59, 28, 34 |
| 2% | ii | 6 | 31, 22, 38, 49, 26 |
| 2% | ii | 7 | 13, 14, 16, 15, 14 |
| 2% | ii | 8 | 17, 18, 17, 20, 17 |
| 2% | ii | 9 | 14, 14, 13, 15, 13 |
| 2% | ii | 10 | 14, 14, 14, 16, 9 |
| 2% | iii | 2 | 30, 34, 31, 32, 42 |
| 2% | iii | 3 | 4, 4, 17, 7, 3 |
| 2% | iii | 4 | 18, 50, 18, 46, 34 |
| 2% | iii | 5 | 4, 4, 4, 8, 4 |
| 2% | iii | 6 | 25, 25, 34, 41, 30 |
| 2% | iii | 7 | 14, 13, 13, 13, 13 |
| 2% | iii | 8 | 12, 23, 3, 21, 18 |
| 2% | iii | 9 | 21, 11, 12, 16, 17 |
| 2% | iii | 10 | 35, 24, 18, 42, 21 |
| 10% | ii | 2 | 95, 50, 49, 66, 45 |
| 10% | ii | 3 | 82, 8, 5, 83, 56 |
| 10% | ii | 4 | 25, 77, 47, 35, 38 |
| 10% | ii | 5 | 27, 44, 78, 30, 35 |
| 10% | ii | 6 | 31, 51, 51, 69, 28 |
| 10% | ii | 7 | 12, 13, 14, 14, 13 |
| 10% | ii | 8 | 21, 25, 20, 23, 27 |
| 10% | ii | 9 | 15, 13, 13, 13, 14 |
| 10% | ii | 10 | 17, 17, 17, 20, 17 |
| 10% | iii | 2 | 30, 34, 31, 32, 42 |
| 10% | iii | 3 | 5, 5, 11, 5, 3 |
| 10% | iii | 4 | 16, 36, 19, 44, 34 |
| 10% | iii | 5 | 4, 4, 23, 7, 6 |
| 10% | iii | 6 | 25, 24, 32, 51, 30 |
| 10% | iii | 7 | 13, 13, 11, 12, 11 |
| 10% | iii | 8 | 19, 21, 12, 22, 18 |
| 10% | iii | 9 | 15, 10, 10, 16, 17 |
| 10% | iii | 10 | 29, 22, 15, 44, 24 |

Rule i has no discrete switch; exact clipped intercepts, clipping counts and every ratio are preserved in the linked state/raw files. The finite allocation oracle is a calibration-selected member of ten fixed profiles, not an unrestricted optimum. Search cost is charged.

## Compute and audits

All computation used local CPU; no Modal workspace or external Claude session was used. “Matched training” means identical optimized sample presentations, not equal wall time, kernel-call count, or total observations. Mixed schedules can have different numbers of forward/backward calls despite equal presentations. Sentinel rules and Smart Replay pay their extra forward/probe costs. Reused historical results and shared first-domain checkpoints receive zero new Round 3 compute; prior search costs are separately preserved, not erased.

| New R3 physical cost | Training F examples | Training B examples | Training F calls | Observation/probe F examples | Extra probe B examples | Endpoint F examples | File |
|---|---|---|---|---|---|---|---|
| T1 | 321,600,000 | 321,600,000 | 2,986,400 | 0 | 0 | 13,400,000 | `t1/costs.json` |
| T2 | 144,480,000 | 144,480,000 | 1,152,480 | 0 | 0 | 5,740,960 | `t2/cost.json` |
| T3 | 96,000,000 | 96,000,000 | 480,000 | 0 | 0 | 4,000,000 | `t3/physical_accounting.json` |
| T4 | 65,280,000 | 65,280,000 | 646,278 | 1,602,048 | 0 | 1,743,360 | `t4/costs.json` |
| T5 calibration | 276,960,000 | 276,960,000 | 2,548,250 | 8,758,000 | 8,758,000 | 2,954,240 | `t5/physical_accounting.json` |
| T5 evaluation | 140,400,000 | 140,400,000 | 1,340,321 | 7,785,552 | 1,138,000 | 5,850,000 | `t5/physical_accounting.json` |

Training backward-call counts and diagnostic/probe calls are retained in those cost files. Prior two-phase search and overlap accounting: `t4/historical_two_phase_search_costs.json`. T1 historical reuse: `t1/audit/cost_provenance.json`. Total new training presentations for T1–T5: 1,044,720,000. Calibration searches are included, not free.

Audit evidence: `t1/audit/final_audit.json`, `t2/completion_audit.json`, `t3/final_audit.json`, `t4/final_audit.json`. Exact finite checks cover count conservation, optimizer-state reuse, hash reconstruction and code commitments. These checks do not establish a general mathematical theorem. No implementation repair or post-result tuning has been used.
T5 final source, phase-barrier, allocation and physical-accounting audit: `t5/final_audit.json`.
Independent cross-front check: `CROSS_FRONT_AUDIT.json`.
Final root audit and seal-metadata check: `FINAL_AUDIT.json`.

## Decision and limitation

The precommitted selection procedure nominates rule i. Evidence supports timing gains at matched replay exposure in this discovery setting; the LR and excessive-delay controls delimit the claim. No improvement over Smart Replay from a model is claimed; T5 training comparisons, when complete, stand on their own. No novelty claim or general proof is made. The strongest remaining objection is generalization after repeated discovery-set use. The sealed seed/benchmark confirmation is pending the user’s explicit single-path confirmation. Stop here; do not open or run the sealed set.

Shared scientific record: `ledger.md`.
