# Model M (shared by T1 to T4)

Code: `model.py` implements exactly this; every check script imports it.

## Setting

One task boundary. Before it, the learner has (approximately) solved the old
task(s); during the current task it takes R updates, t = 0..R-1. At update t a
fraction `lam_t` in [0, 1] of the batch is old-task (replay) data and `1 - lam_t`
is current-task data, with the total batch fixed (replacement replay). The
replay *budget* of a schedule is `sum_t lam_t` (= R x mean ratio).

## Assumptions

- **(Q) Quadratic tasks.** `L_old(theta) = 1/2 (theta - a)^T H_o (theta - a)`,
  `L_new(theta) = 1/2 (theta - b)^T H_n (theta - b)`, theta in R^d. (Linear
  regression with population losses is the canonical instance: H = E[x x^T],
  optima a, b the two tasks' regression vectors; constant noise terms dropped.)
- **(S) Shared Hessian.** `H_o = H_n = H`, symmetric positive definite, with
  eigenpairs (h_i, e_i). This is the strong assumption: the two tasks differ
  only in their optima. It makes replay act as a pure shift of the target.
  T2 to T4 say explicitly where they drop or keep it. It is badly violated by
  class-incremental heads (see PREDICTION.md).
- **(E) Expected gradients.** Each update uses the exact mixed population
  gradient `g_t = lam_t grad L_old(theta_t) + (1 - lam_t) grad L_new(theta_t)`.
  No sampling noise unless a theorem adds it (T4 adds a finite buffer).
- **(HB) Heavy ball, PyTorch convention.** `v_{t+1} = beta v_t + g_t`,
  `theta_{t+1} = theta_t - eta_t v_{t+1}`, beta = 0.9, with a given learning-rate
  schedule eta_t > 0 (cosine from eta_0 to a floor eta_min, as in the harness:
  0.01 -> 1e-4 over R = 1200 on MNIST; 0.1 -> 1e-4 over R = 500 on the CIFAR
  runner). Weight decay is ignored.
- **(W) Objective.** Final combined loss `F = w L_old(theta_R) + (1 - w) L_new(theta_R)`,
  w in (0, 1). For a stream with k earlier tasks and equal weighting, w = k/(k+1).
  Average accuracy is treated as a decreasing function of F; the model makes no
  claim about the map from loss to accuracy beyond monotonicity.

## Reduction to independent scalar problems

Under (S), `g_t = H(theta_t - b) + lam_t H (b - a)`, so replay enters as a
schedule-dependent shift of the target with a fixed direction. Write
`Delta = a - b`, and in the eigenbasis, for each i with Delta_i != 0,

    y_{t,i} = (theta_t - b)_i / Delta_i,   u_{t,i} = v_{t,i} / Delta_i,

so y = 0 is the new optimum and y = 1 the old. Then, independently per i
(drop the index),

    u_{t+1} = beta u_t + h (y_t - lam_t)
    y_{t+1} = y_t - eta_t u_{t+1}

i.e. heavy ball on `1/2 h (y - lam_t)^2`: the iterate chases the moving target
lam_t. In matrix form, with `z_t = (y_t, u_t)^T`,

    z_{t+1} = A_t z_t + lam_t h (eta_t, -1)^T,
    A_t = [[1 - eta_t h, -eta_t beta], [h, beta]].

The objective becomes

    F = 1/2 sum_i c_i [ (y_{R,i} - w)^2 + w (1 - w) ],   c_i = h_i Delta_i^2 >= 0,

minimized at y_{R,i} = w for all i. Directions with Delta_i = 0 contribute a
constant and are dropped.

## Affine structure (used by every theorem)

Unrolling the linear recursion,

    y_{R,i}(lam) = y^free_{R,i} + sum_{s=0}^{R-1} G_i(s) lam_s,
    G_i(s) = h_i e_1^T A_{R-1} A_{R-2} ... A_{s+1} (eta_s, -1)^T

(empty product = identity), where y^free is y_R at lam = 0 and depends on the
initial state (y_0, u_0) but **G does not**. Hence F is a convex quadratic in
the schedule lam in R^R:

    F(lam) = 1/2 sum_i c_i (y^free_{R,i} + <G_i, lam> - w)^2 + const,
    dF/dlam_s = sum_i c_i (y_{R,i} - w) G_i(s),
    Hessian M = sum_i c_i G_i G_i^T  (rank <= number of distinct (h_i) values).

`model.G` computes G_i by the backward costate recursion; `model.simulate`
runs the forward dynamics; `checks/t1_check.py` confirms the identities to
machine precision.

## Notation for the schedule shape

- kappa = h eta_0 R / (1 - beta): a direction's curvature times the total
  effective step of the task. Large kappa = the direction equilibrates within
  the task ("fast"); small kappa = it barely moves ("slow").
- Sign of the residual `r_i = w - y_{R,i}`: r_i > 0 means the direction ends
  new-biased (more replay would help it); r_i < 0 means old-biased.
- Windows: W equal consecutive blocks of the R updates; `model.windows`.

## What the harness does that the model does not

- MNIST harness keeps one optimizer across tasks (velocity carries over); the
  CIFAR runner makes a fresh one per task. This changes y^free only, not G.
- Weight decay, BatchNorm, cross-entropy, class-incremental heads, minibatch
  noise and the finite buffer (except in T4) are outside the model.
- The experiments use many tasks; the model analyses one boundary with w
  standing in for the weight of all earlier tasks.
