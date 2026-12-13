# Replay Scheduling without a Controller

Official code, archived JSON/CSV results, theoretical verifications, and figure-generation scripts for:

> **Replay Scheduling without a Controller: Back-Loading and Amount Explain Adaptive Replay**
> Pratyay Pandey, Nishant Malpani, Rohan Kosalge, Achyuth Vivek (UC Berkeley).

Under a fixed compute budget, every replayed example displaces a new-task example. Adaptive controllers such as Smart Replay adjust the replay ratio $\lambda_t$ online from gradient or loss statistics. We separate online per-step feedback from setting-level replay amount and within-task back-loading across **1,544 completed training runs (1,532 evaluation runs plus 12 single-seed pilot checks) and 50 Hessian/EOS probes** spanning ResNet-18/34, vision transformers (ViT-S/16, ViT-S/4), and ConvNeXt-Tiny on Split CIFAR-100, Split Tiny-ImageNet, out-of-distribution Split ImageNet-R (unseen rendition images), and Rotated/Permuted MNIST, across ER, ER+KD (archived cell id `icarl-c100`), DER++, Smart Replay, and a 50-step EMA loss-ratio controller.

## Repository Layout

```text
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── get_data.py             # Unified dataset downloader: scale .npz (cifar100, tiny, imagenetr, mnist) & MLP idx files
│   ├── export_results.py       # Export consolidated CSVs & manifest.json into results/csv/
│   ├── scale/                  # Trainer (sr_train.py), multi-GPU pool (run_pool.py), Hessian/EOS probe (probe_hessian.py)
│   ├── mlp/ & schedulers/      # Small-scale MLP runtime & schedule generators (Rot-5 response curve)
│   ├── experiments/            # Config builders & statistical analyzers (reproduction, resnet_core, modern_scale, mechanism, sensitivity, mlp_response_curve)
│   └── theory/                 # Quadratic models (model.py, model2.py), Appendix B numerics (numerics/q1..q4), & theory checks (thm_*.py)
├── results/
│   ├── csv/                    # Consolidated CSVs (all_runs.csv, reproduction_runs.csv, resnet_core_runs.csv, modern_scale_runs.csv, mechanism_runs.csv, hessian_eos_probes.csv, sensitivity_runs.csv, manifest.json)
│   ├── reproduction/           # Raw result.json archives (audit/, tiny_audit/)
│   ├── resnet_core/            # Raw result.json archives (cifar100/, tiny_imagenet/) & summary.json
│   ├── modern_scale/           # Raw result.json archives (runs/) & summary.json
│   ├── mechanism/              # Raw result.json archives (runs/, probes/) & summary.json
│   ├── sensitivity/            # Raw result.json archives (runs/) & summary.json
│   ├── theory/                 # Archived JSON/CSV outputs from Theorem 4.3 & Corollary 4.1a–b checks
│   └── legacy/                 # Rot-5 response curve & Section 4 Hessian JSONs
└── figures/
    └── make_figures.py         # Generates all 5 paper figures (PNG + PDF) into figures/out/ (fails loudly on missing data)
```

## Quick Start (No GPU Required)

```bash
pip install -r requirements.txt

# 1. Re-export consolidated CSVs and manifest.json into results/csv/
python3 src/export_results.py

# 2. Generate all 5 paper figures (PNG + PDF) into figures/out/
python3 figures/make_figures.py

# 3. Re-run statistical analyzers from raw result.json files
python3 src/experiments/reproduction/analyze.py results/reproduction/audit results/reproduction/tiny_audit
python3 src/experiments/resnet_core/analyze.py results/resnet_core/cifar100 results/resnet_core/tiny_imagenet /tmp/resnet_core_report.md
python3 src/experiments/modern_scale/analyze.py results/modern_scale/runs /tmp/modern_scale_report.md
python3 src/experiments/mechanism/analyze.py results/mechanism/runs results/mechanism/probes /tmp/mechanism_report.md
python3 src/experiments/sensitivity/analyze.py results/sensitivity/runs /tmp/sensitivity_report.md

# 4. Run numerical theory verifications (Theorem 4.3, Corollaries 4.1a–b, Appendix B Q1–Q4)
python3 src/theory/thm_eos_kernel.py
python3 src/theory/thm_momentum_diffH.py
python3 src/theory/thm_feedback_lambda.py
python3 src/theory/numerics/q1_peak.py /tmp/q1_out
python3 src/theory/numerics/q2_counter.py /tmp/q2_out
python3 src/theory/numerics/q3_constants.py /tmp/q3_out
python3 src/theory/numerics/q4_feedback.py /tmp/q4_out
```

## Reproducing Datasets, Models & GPU Experiments

### 1. Download Datasets
```bash
# Scale datasets (.npz via Hugging Face, auth-free)
python3 src/get_data.py ./data cifar100 tiny imagenetr mnist

# MLP idx files (for Rot-5 12-window response curve)
python3 src/get_data.py ./data mlp
```
Pretrained backbones (`vit_small_patch16_224.augreg_in21k` and `convnext_tiny.fb_in22k`) download automatically via `timm`.

### 2. Build Configs & Run GPU Suites
```bash
PIPE=src/experiments/resnet_core/pipeline_locked.json

# Reproduction audit (Table 5.1)
python3 src/experiments/reproduction/build_audit.py
python3 src/scale/run_pool.py src/experiments/reproduction/configs_m1.json ./data ./runs/repro_audit
python3 src/experiments/reproduction/build_tiny_audit.py
python3 src/scale/run_pool.py src/experiments/reproduction/configs_m1b.json ./data ./runs/repro_tiny

# Core deconfounded ResNet suite (Table 5.2; Wave 2A/2B write separate c100 and tiny config files)
python3 src/experiments/resnet_core/build.py wave2a --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/resnet_core/wave2a_c100.json ./data ./runs/resnet_core
python3 src/scale/run_pool.py src/experiments/resnet_core/wave2a_tiny.json ./data ./runs/resnet_core
python3 src/experiments/resnet_core/build.py wave2b ./runs/resnet_core --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/resnet_core/wave2b_c100.json ./data ./runs/resnet_core
python3 src/scale/run_pool.py src/experiments/resnet_core/wave2b_tiny.json ./data ./runs/resnet_core

# Modern scale: ViT-S/16, ViT-S/4, ConvNeXt-Tiny, ImageNet-R, ER+KD (cell id: icarl-c100), DER++, Loss-Ratio (Table 5.3)
python3 src/experiments/modern_scale/build.py wave3a --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/modern_scale/wave3a.json ./data ./runs/modern_scale
python3 src/experiments/modern_scale/build.py wave3b ./runs/modern_scale --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/modern_scale/wave3b.json ./data ./runs/modern_scale

# Mechanism probes: EOS checkpoints, GroupNorm, Frozen-BN, and Hessian/Delta probes (Fig. 2)
python3 src/experiments/mechanism/build.py --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/mechanism/configs_m4_train.json ./data ./runs/mechanism_train
python3 src/experiments/mechanism/run_probes.py src/experiments/mechanism/jobs_m4_probes.json ./data ./runs/mechanism_probes

# Sensitivity sweeps: batch size, 5 LR schedules, e=60 (Fig. 3)
python3 src/experiments/sensitivity/build.py wave5a --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/sensitivity/wave5a.json ./data ./runs/sensitivity
python3 src/experiments/sensitivity/build.py wave5b ./runs/sensitivity --pipeline-json $PIPE
python3 src/scale/run_pool.py src/experiments/sensitivity/wave5b.json ./data ./runs/sensitivity

# Rot-5 MLP 12-window response curve (Fig. 1c & Appendix Fig. 5a; CPU; modes: prepare|run|summary)
REPLAY_DATA_ROOT=./data python3 src/experiments/mlp_response_curve/run.py prepare
REPLAY_DATA_ROOT=./data python3 src/experiments/mlp_response_curve/run.py run
REPLAY_DATA_ROOT=./data python3 src/experiments/mlp_response_curve/run.py summary
```

## Paper Figure & Table Map

| Paper Asset | Generator / Analyzer | Data Source |
|---|---|---|
| **Fig. 1–5** (`fig1_overview`, `fig2_mechanisms`, `fig3_sensitivity_repro`, `fig4_loss_and_trajectory`, `fig5_response_curves_all`) | `figures/make_figures.py` | `results/{csv,resnet_core,modern_scale,mechanism,sensitivity,theory,legacy}/` |
| **Table 5.1** (Reproduction audit) | `src/experiments/reproduction/analyze.py` | `results/reproduction/`, `results/csv/reproduction_runs.csv` |
| **Table 5.2** (Core ResNet freezing, tuning, timing) | `src/experiments/resnet_core/analyze.py` | `results/resnet_core/summary.json`, `results/csv/resnet_core_runs.csv` |
| **Table 5.3** (ViT, ConvNeXt, ImageNet-R, ER+KD, DER++, Loss-Ratio) | `src/experiments/modern_scale/analyze.py` | `results/modern_scale/summary.json`, `results/csv/modern_scale_runs.csv` |
| **Mechanism & EOS probes** | `src/experiments/mechanism/analyze.py` | `results/mechanism/summary.json`, `results/csv/hessian_eos_probes.csv` |
| **Sensitivity sweeps** (`B`, LR schedules, $e=60$) | `src/experiments/sensitivity/analyze.py` | `results/sensitivity/summary.json`, `results/csv/sensitivity_runs.csv` |
| **Theory checks** (Thm 4.3, Cor 4.1a–b, Appendix B Q1–Q4) | `src/theory/thm_*.py`, `src/theory/numerics/q*.py` | `results/theory/`, `src/theory/numerics/results/` |

## License

MIT License (see [`LICENSE`](LICENSE)).
