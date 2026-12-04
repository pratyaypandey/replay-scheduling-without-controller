# H04 fresh-seed confirmation registration

Frozen before any confirmation arm. The Step B design-seed reproduction passed exactly.

## Arms

No retuning or arm additions are permitted. All runs use the unchanged retained model,
SGD, cosine learning rate, momentum, loss, scoring and ordered source streams.

1. H04, schedulers/h04.py unchanged.
2. Calibrated fixed ratio used in H04's frozen design-score comparisons.
3. Tuned Smart Replay port used in those same frozen design-score comparisons.
4. Constant at H04's exact integer replay count, cumulative half-up allocation.
5. Linear ratio 0.2 + 0.6*r/1199 within each task after task zero, cumulative half-up.
6. That linear profile scaled by H04's unrounded mean / 0.5, cumulative half-up.
7. Uniform shuffled-union sampling. A shuffled source-label stream from the actual
   old-memory and current-training pool sizes determines each batch's composition.
   Source-label RNG is seed*100+10*task+6; example orders are the shared T1 streams.
   Source-label cycles and within-source cycles align, yielding uniform union cycles.

H04, matched constant and matched linear each use 80,431 replay examples per task
with old memory; specified linear uses 120,000. Task zero uses no replay.

The frozen baseline identity for Rot-5/Perm-5 is the comparator configuration used
by the H04 design-score record at archive/track/hillclimb commit
6e7870fc9e8ecb7f1b35f21a5a077852b7035cb8, source
research/hillclimb/attempts/H04/configs/score.json and its frozen baseline selection.
The allowed public capsules omit its exact parameters. Only literal transcription
from that pre-existing design configuration is allowed. Missing settings stay queued;
no default, fresh-result selection, substitute, or new calibration is allowed.
Historical configuration access is pending user authorization. This identity is frozen
before outcomes, even where a parameter cannot yet be transcribed.

Het-10 settings are fixed=0.3 at both memories, Smart (gamma,delta-rho)=(10,4)
at 2% and (100,0.5) at 10%, from results/reports/ROUND3-T5/SCOREBOARD.md.
Smart starts at 0.2, uses an interval of 50 and its retained controller unchanged.
The public capsule records 116 main calibration runs across methods and memories,
4 prefix runs and 40 allocation suffixes; per-method configuration counts are not
fully recoverable from this capsule. Unknown tuning counts must be reported unknown.
H04 has zero configurations tuned in this confirmation batch; its prior hillclimb
selection means the historical search cost is not zero. No published bar is cleared.

## Cells and metrics

Rot-5, Perm-5, Het-10, each at 2% and 10% memory, 1200 updates per task, batch 200,
on seeds 2896159176, 1144656215, 4233995951, 123551664, 3826667111.
Derivation uses initial main 4cb5ac834eb21b2e6abaa37ee63a8df8309122eb and indices 0..4;
indices 5..14 are held unassigned in seeds/registry.json.

Report unchanged final average accuracy and stage-averaged accuracy. Stage average
is the mean over stages of accuracy averaged over tasks seen at that stage.
No pooling across cells or metrics. Same new and old source streams for each seed
across arms; different replay counts consume different-length prefixes.

## Held-out benchmark

Split FashionMNIST, five class-incremental tasks with fixed class pairs (0,1), (2,3),
(4,5), (6,7), (8,9), global ten-way predictions without task masks. Both memory sizes,
all seven arms, five fresh seeds, 1200 updates per task. No Fashion arm has run.
Use official train/test IDX data, scale pixels by 255, no augmentation. Shuffle each
training class pair using default_rng(seed), reserve the first 256 sentinel and next
256 validation examples; remaining 11,488 form training and memory candidates.
Choose memory permutation then panel as in harness/fashion_split.py. Use all 2000
official test examples per class pair. Dataset source hashes are recorded by adapter.

Held-out fixed and Smart transfer the explicitly known Het-10 design selections
above at the corresponding memory size. This transfer rule is frozen before any
held-out outcome and receives no tuning on FashionMNIST. Report held-out separately.

## Registered predictions

P1. H04 minus the better of calibrated fixed and tuned Smart has lower paired 95%
t bound above -0.5 percentage points in every original benchmark/memory cell,
for each metric. The better comparator is the arm with larger five-seed mean for
that cell and metric. Report both constituent comparisons too; no arm is dropped.

P2. H04 minus the constant at equal replay count has its entire paired 95% t
interval above zero at 2% on Rot-5 and Het-10, for each metric.

P3. H04 minus the linear ramp at equal replay count. No sign prediction. Report
per cell and metric; a loss to the ramp ends O2 as a headline in that cell.

Held-out uses the same comparisons and thresholds but is reported separately.
P2 timing prediction on held-out is descriptive, not an extra registered claim.

## Analysis and execution

Use paired two-sided 95% Student t intervals across five seeds, df=4, per cell.
No pooling, no arm dropped, no disappointing arm rerun. Record failed predictions
as REFUTED. Unknown or absent evidence remains unresolved, never CONFIRMED.
Use immutable JSON run configurations. Run Het-10 2% Smart seed 2896159176 end to
end first to validate output format and measure probe cost, then parallelize queues.
All outputs require both metrics, zero errors, exact training work counts, and
passing ordered-stream audits. Workers read raw logs and return public summaries.
Coordinator reads summaries only. Runtime input/output fixed paths are authorized;
no searches or historical reads under research and no sealed access.

Initial Step D estimate is under one hour, based on the 4.68-second reproduction
excluding startup/data setup. If revised estimate exceeds two hours, prioritize
2% and held-out cells, report them first, then continue 10%.

Task 7 uses existing results.tsv only; absent replay-count evidence stays unavailable.
Task 8 uses the first full Smart arm, counters for extra forward/backward calls and
examples per 50-update interval, plus CPU fraction of gradient computation and
controller/statistics CPU overhead. One run suffices, not a general cost estimate.
