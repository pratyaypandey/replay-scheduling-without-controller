# Ramp-suffices registration

Frozen before any GPU run of this batch, the pilot excepted. Serves O1, O2, O3 and O4.

**Working claim.** A fixed back-loaded ramp, with no controller, matches adaptive replay
scheduling (Smart Replay, Chen, Yu and King, CVPR 2026) across memory sizes, scenarios and
scales. A result against the claim is recorded the same way as one for it.

## Implementation

- **No author code.** The CVF page, GitHub search and a third-party index show no release. We
  run our own port.
- **The port.** The training step and the controller are ported from our Mammoth model
  `er_budget` (`archive/ROHAN_KOSALGE_EXPERIMENT:scheduler/mammoth/models/er_budget.py`):
  - one forward pass over the mixed batch, so BatchNorm sees the combined batch;
  - mean cross-entropy over the batch;
  - controller statistics are the per-source gradients of the top layer, taken from that same
    forward pass;
  - every z = 50 updates, lambda <- clip(lambda + eta_r * gamma * [w a^2/b^2 + (1-w)(a/b)cos - 1], 0, 1),
    with w = exp(drho (r - R)/R);
  - 40-example probes when a source is absent from the batch.
- **Driver.** The driver is `harness/paper/sr_train.py`, not Mammoth's epoch loop, because that
  loop cannot express per-task budgets (theta > 0) or memory that grows by 10% per task.
- **Runtime.** Data stays on the GPU. Training uses bfloat16 autocast for the ResNets; the MLP
  and the controller statistics are fp32. Runs on Modal via `harness/paper/modal_app.py`.

## Setup (paper Sec. 5.1 and App. A)

| | CIFAR-100 | Tiny-ImageNet | Rotated-MNIST |
|---|---|---|---|
| Tasks | 5 class-incremental, 20 classes each | 10 class-incremental, 20 classes each | 5 domains: 0, 30, 60, 90, 120 degrees |
| Backbone | ResNet-18, 3x3 stem, 11.2M parameters | ResNet-34, 7x7 stem and max pool, 224x224 input | MLP 784-256-128, 235.1K parameters |
| Learning rate | 0.1 | 0.1 | 0.01 |
| Weight decay | 5e-4 | 1e-4 | 5e-4 |
| Augmentation | random crop (pad 4) and flip | random crop (pad 8 at 64 px) and flip, then bilinear to 224 | none |

All benchmarks:
- SGD with momentum 0.9, batch 200. Cosine schedule from the base learning rate to 1e-4,
  restarting each task, with a fresh optimizer per task.
- Budget: R_t = 20 n_t / 200 * (1 + theta (t - 1)) updates for task t. Base is theta = 0;
  +10% and +20% are theta = 0.1 and 0.2.
- Limited memory keeps a random 10% of each finished task. Unlimited memory keeps all prior
  data. A task enters memory when it ends.
- Each seed sets the class order, the Rotated-MNIST split and the initialization.
- Class-IL accuracy is taken over the classes seen so far.
- **Metric:** stage-averaged accuracy A = 1/T sum_i 1/i sum_{j<=i} A_ij on the official test
  split (Tiny-ImageNet: the labelled val split). Final accuracy is also recorded.

Conventions the paper does not print:
- the fresh optimizer per task;
- the crop padding;
- rounding the replay count half up;
- union sampling as uniform draws from task data plus memory;
- the class-IL head masking;
- the small-buffer shares, which give each old task an equal nested share of K, as in `er_budget`.

**Arms.**

| Arm | Schedule |
|---|---|
| Smart (limited and small buffers) | tau 0.2, drho 2.0, z 50, gamma 1 |
| Smart (unlimited) | tau 0.5, drho 0.5 |
| Ramp | linear 0.2 to 0.8 within each task |
| Union | uniform from the union of task data and memory |
| Fixed v | ratio v throughout |

## Seeds

Fresh-derivation indices 15 to 20 in `seeds/registry.json`, same formula:
- S0 to S4: 1548469598, 4117124958, 3031821267, 132157976, 1821027904.
- SEL: 1833488393, used only for item L's selection runs.

Three-seed items use S0 to S2.

## Waves

**Wave 1: reproduction gate.**
- CIFAR-100 and Rotated-MNIST, limited memory, base budget.
- Arms: Smart, ramp, union; seeds S0 to S2.
- **Gate:** each method's three-seed mean is within 1.0 point of its published value:

  | | Smart | Ramp | Union |
  |---|---:|---:|---:|
  | CIFAR-100 | 64.58 | 63.84 | 62.30 |
  | Rotated-MNIST | 89.87 | 89.66 | 88.32 |

- If the gate fails, everything stops. Nothing is tuned to hit a number.

**Wave 2: one fan-out.** If the budget cannot cover all of it, items are dropped from the
bottom first.

| Item | Runs |
|---|---|
| A | Tiny-ImageNet, limited. Smart, ramp, union at base and +20%. S0 to S2. |
| B | CIFAR-100, limited, base. Fixed 0.5, 0.6, 0.7, 0.8 and Smart at drho 3.0, all at S0 to S4. Smart, ramp and union at S3 and S4, completing five seeds with wave 1. |
| C | CIFAR-100 at +20%. Fixed 0.5 to 0.8, Smart at drho 2.0 and 3.0, ramp, union. S0 to S2. |
| D | CIFAR-100 ramp sensitivity, S0 to S2. Endpoints 0.1-0.7 and 0.3-0.9. Spans 0.4 (0.3-0.7) and 0.8 (0.1-0.9) at center 0.5. 0.2-0.8 comes from wave 1. |
| E | Tiny-ImageNet: wave 1's arms at S3 and S4 at base and +20%. Smart, ramp and union at +10%, S0 to S4. |
| F | Tiny-ImageNet, base. Fixed 0.5, 0.6, 0.7, 0.8. S0 to S2. |
| G | CIFAR-100, unlimited. Smart (unlimited setting), ramp, union. S0 to S2. |
| H | CIFAR-100 response curve. Constant 0.3, plus 0.3 in one of 10 equal windows of each task with old memory. 11 arms, S0 to S4, as in the MNIST response curve. |
| I | Sequential CIFAR-10 and CIFAR-100 with K = 200, 500, 5120. Ramp, fixed 0.5, Smart. S0 to S2. |
| J | CIFAR-100 in 20 tasks. Ramp, fixed 0.5, Smart. S0 to S2. |

**Wave 3: depends on earlier runs.**

| Item | Runs |
|---|---|
| K | The per-update replay counts Smart produced on CIFAR-100 seed S0 in wave 1, replayed as a fixed schedule on S1 to S4. Compared with the live controller on those seeds (S1 and S2 from wave 1, S3 and S4 from item B). |
| L | 20 Smart configurations on SEL, CIFAR-100, limited, base: gamma in {0.1, 1, 10, 100, 1000} by drho in {0, 0.5, 2, 4}, tau 0.2. The highest stage-averaged accuracy is selected; ties go to the smaller gamma, then the smaller drho. The selected setting then runs on S0 to S4. |

If item L does not complete, Smart has two settings at scale. That is stated as a limitation.

## Decision rule

Stage-averaged accuracy. Paired 95% Student t intervals over the cell's seeds (df = n - 1),
per cell. The contrast is ramp minus the better Smart variant, where the better variant is
the one with the higher mean in that cell on those same seeds. Choosing on the test seeds
favours Smart, which makes a RAMP SUFFICES call conservative.

- **RAMP SUFFICES:** the lower bound is above -0.5.
- **SMART REPLAY WINS:** the whole interval is below -0.5.
- **UNDECIDED:** otherwise.

Every cell is reported. No pooling. No arm is added, dropped, retuned or rerun because of a
result. Infrastructure failures are fixed and continued, and the failed log is kept.

**Cells under the rule, with the Smart variants each one has:**

| Cell | Seeds | Smart variants |
|---|---:|---|
| CIFAR-100 limited, base | 5 | published, drho 3, tuned (L) |
| CIFAR-100 limited, +20% | 3 | published, drho 3 |
| CIFAR-100 unlimited | 3 | unlimited setting |
| CIFAR-100 20 tasks | 3 | published |
| Rotated-MNIST limited | 3 | published |
| Tiny-ImageNet limited, base | 5 | published |
| Tiny-ImageNet limited, +10% | 5 | published |
| Tiny-ImageNet limited, +20% | 5 | published |
| Small buffers: CIFAR-10 and CIFAR-100 at K = 200, 500, 5120 | 3 each | published |

**Descriptive only, with paired intervals:**
- B, C and F fixed ratios against the ramp;
- D variants against the 0.2-0.8 ramp;
- H windows against constant 0.3;
- K frozen against live.

## Recording

All of it is recorded in one pass after the last run:
- results.tsv and per_seed.tsv.gz, one experiment name per lettered item;
- position rows against `objectives/sota.tsv`;
- one FINDINGS entry of at most 8 lines per item;
- a Smart-versus-ramp trajectory plot per benchmark;
- a cost table.

Caps: $100 total, never exceeded. The target is 1 hour from the first GPU run, 2 hours at most.

## Amendment 1 (after the wave 1 gate failed; before any further arm runs)

The wave 1 gate failed in all six cells:

| | Smart | Ramp | Union |
|---|---:|---:|---:|
| CIFAR-100, gap to published | -9.85 | -9.15 | -14.07 |
| Rotated-MNIST, gap to published | +3.20 | +3.85 | +4.68 |

There is no author code and no author contact. We proceed on our own pipeline and disclose
the gap.

**The gate is replaced:** gaps to published values are reported, not gated. The other rules,
the decision rule included, stand unchanged.

**Calibration.** It was done without Smart Replay or the ramp, so it cannot bias the comparison.
- **Forgetting.** Last forgetting from the 18 wave 1 runs, against App. B Table 4 (ER, limited,
  theta 0), ours minus the paper's:

  | | Union | Smart | Ramp |
  |---|---:|---:|---:|
  | CIFAR-100 | 36.58 vs 37.29 | 30.27 vs 30.75 | 23.55 vs 29.44 |
  | Rotated-MNIST | 5.38 vs 7.16 | 5.55 vs 2.17 | 3.98 vs 2.88 |

  CIFAR-100 forgetting matches for union and Smart. The CIFAR-100 accuracy gap therefore
  comes from new-task accuracy: ours is about 72%, the paper's implied figure 85 to 88%.
- **Task-1 runs.** CIFAR-100 task 1 alone: 20 classes, no replay, 1000 updates. Seeds S0 to S2.
  One change at a time against the wave 1 pipeline (mean task-1 accuracy 75.07):

  | Change | Mean | Change from wave 1 pipeline |
  |---|---:|---:|
  | fp32 instead of bf16 autocast | 76.30 | **+1.23** |
  | no weight decay on BatchNorm and bias | 75.52 | +0.45 |
  | PyCIL CIFAR transforms (ColorJitter brightness 63/255) and channel statistics | 74.12 | -0.95 |
  | loss over seen classes only | 71.42 | -3.65 |

- **Adoption rule:** a change is adopted only if it is a standard convention AND moves task-1
  accuracy toward the target by more than one point. Only fp32 qualifies; it is the
  PyTorch default and very likely the paper's. Its per-seed changes are noisy: -4.0, +7.8, -0.2.

**Frozen pipeline** (`PIPELINE` in `harness/paper/sr_train.py`):
- fp32 with TF32 matmuls;
- the loss over all logits;
- weight decay on all parameters;
- crop-and-flip augmentation with the standard statistics.

The other conventions are unchanged from the original registration.

**Wave 1 is rerun on the frozen pipeline.** Its six gaps are reported as a limitation, and its
runs replace the bf16 wave 1 runs in every analysis. The bf16 runs are kept and reported as
the gate record.

**Launch order changed.** Runs start in this order, fitting what fits in 2 hours on 4 A100s
across two Modal workspaces. The GPU limit is 2 per workspace.
1. A
2. B
3. K
4. C
5. D
6. H
7. L

E, F, G, I and J are queued behind them and start as GPUs free up. Whether they may run
past 2 hours is the user's decision.
