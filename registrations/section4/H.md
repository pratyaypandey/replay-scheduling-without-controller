# H registration: curvature and the shared-Hessian assumption

Registered before any checkpoint run or Hessian computation for this batch. Task 35.
Descriptive measurement, with no pass/fail rule. The uncalibrated C prediction built from these
measurements will be registered in `prereg/C.md` before any C replication run.

## Checkpoints

No suitable checkpoints exist in the repo. The paper trainer never saves models, and the only
retained MLP checkpoints are end-of-task-1 files on another machine. So this batch trains fresh runs
that save them:

- **CIFAR-100**, ResNet-18, paper setting (`section4/sr_train4.py`, defaults equal to
  `harness/paper/sr_train.py`, frozen fp32 pipeline p1):
  - 5 tasks, R = 1000 per task, lr 0.1 cosine to 1e-4, momentum 0.9 fresh per task, wd 5e-4, batch 200;
  - limited memory (10% of each finished task);
  - schedule: constant 0.3, the response-curve baseline;
  - seeds: fresh indices 69, 70, 71 (3138557988, 1474464330, 2942184268);
  - runs on Modal, A100-40GB (`section4/modal_s4.py`).
- **Rot-5 MLP**, `sr_train4` benchmark `rmnist` (784-256-128-10):
  - R = 1200 per task, lr 0.01 cosine to 1e-4, momentum 0.9 fresh per task, wd 5e-4, batch 200;
  - 2% memory, constant 0.3;
  - seeds: fresh indices 72, 73, 74 (3419696150, 3523642741, 4037137433);
  - runs locally on CPU.
- **Save points** (0-based task, fraction of the task), `save.points`:
  - [0, 1.0]: boundary 1→2;
  - [2, 1.0]: boundary 3→4;
  - [2, 0.1], [2, 0.3], [2, 0.5], [2, 0.7], [2, 0.9]: within task 3, for run N.
- Training stops after task 3 (`stop_after_task` = 3).
- Run ids: `s4-H-cifar100-s<seed>` and `s4-H-rot5-s<seed>`.

## Hessian computation (`section4/hessian.py`)

- **Losses at each boundary:**
  - L_old: all previous tasks' training data (0-based tasks 0..t);
  - L_new: task t+1's training data;
  - L_mix = 0.3 L_old + 0.7 L_new, the training mixture at the baseline replay ratio.
- **Subsample:** a fixed random subsample per loss. CIFAR-100 uses n = 5000 per set. Rot-5 uses
  n = 12000 per set, which is all of a new task.
- **Evaluation conditions:**
  - eval-mode BatchNorm, no augmentation;
  - mean CE over all logits;
  - fp32 with TF32 off;
  - weight decay excluded from the Hessian and reported separately (wd = 5e-4 adds wd to every eigenvalue).
- **Eigenpairs:** top k = 20, from scipy `eigsh` (implicitly restarted Lanczos), which='LA', tol 1e-3,
  fixed start vector. The residual of the top pair is reported.

## Reported

For every run and boundary:
- **Shared Hessian:**
  - overlap (1/k) ||U_old^T U_new||_F^2, plus the old/mix and new/mix overlaps;
  - ratios of matched (rank-ordered) eigenvalues h_new,i / h_old,i.
- **Curvature scale:**
  - kappa_i = (h_i + wd) eta_0 R;
  - kappa_eff,i = kappa_i / (1 - beta).
- **Momentum regime:**
  - underdamped at t = 0: (1 + beta - eta_0 (h_i + wd))^2 < 4 beta;
  - whether beta > eta_{R-1} (h_i + wd);
  - stability at t = 0: eta_0 (h_i + wd) < 2(1 + beta).

## Known risks

- Edge-of-stability dynamics can make top eigenvalues at the end of a task large. They may then be
  unstable at the next task's peak learning rate (eta_0 h >= 2(1 + beta), that is h >= 38 for CIFAR-100 and
  h >= 380 for Rot-5).
- Such directions are reported, not dropped. How they enter the C prediction is fixed in prereg/C.md
  before any C replication run.
