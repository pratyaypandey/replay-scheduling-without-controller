# N registration: gradient noise vs replay ratio (tests 4.7's assumption that noise does not depend on lambda)

Registered before any N computation. Task 40. Descriptive, with no pass/fail rule (per the spec).

## Setup

- **Checkpoints:** the H runs (prereg/H.md) saved model state at 10%, 30%, 50%, 70% and 90% of task 3
  (0-based task 2; `save.points` [2, 0.1] ... [2, 0.9]).
  - Rot-5 MLP: 3 seeds (fresh 72–74), local CPU.
  - CIFAR-100 ResNet-18: 3 seeds (fresh 69–71), Modal GPU once billing is enabled.
- **Estimator** (`section4/noise.py`), for each checkpoint and each lambda in {0, 0.2, 0.4, 0.6, 0.8, 1}:
  - 200 minibatches of the run's batch size (200);
  - round(lambda B) examples drawn from the replay pool that exists at that point (memory of tasks 1–2),
    the rest from task 3, each without replacement within a batch;
  - training augmentation and train-mode BatchNorm on a copy of the model, so the checkpoint itself is
    unchanged;
  - training loss: mean CE over all logits;
  - fixed numpy RNG [seed, 77, task, update].
- **Reported per lambda:**
  - tr Cov(g) = mean ||g - gbar||^2 (unbiased);
  - ||gbar||^2;
  - the ratio of tr Cov to its value at lambda = 0;
  - the variance of u_i^T g for the top-20 eigenvectors u_i of L_old, L_new and L_mix.
- **Eigenvectors:** the eigenvectors from H are at the task boundaries. The ones used are those of the
  same run at the 3→4 boundary (end of task 3), the boundary closest to the task-3 checkpoints. This
  is a stated approximation: the eigenvectors are computed in eval mode, while the gradients here are in
  train mode.

The model in 4.7 assumes per-example gradient covariance rho H / b independent of lambda. The summary
reports how far tr Cov and the projected variances move with lambda, with no decision rule.
