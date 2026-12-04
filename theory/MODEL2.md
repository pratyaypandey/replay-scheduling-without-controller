# Model M2 (the general shared model)

Code: `model2.py`. Checks: `checks/model2_check.py` (40 checks, all pass; run from `theory/`
with `python3 checks/model2_check.py`, about 3 s). Model M (MODEL.md, `model.py`) is the
special case H_o = H_n with one boundary, no buffer and no noise. `model2.py` reduces to it exactly
(check (1)). The lr and replay schedules are imported from `model.py`, so the two files cannot drift.

## 1. Assumptions (each one switchable where marked)

- **(Q2) Quadratic tasks, general Hessians.** Each task j has the population loss
  `L_j(theta) = 1/2 (theta - opt_j)^T H_j (theta - opt_j)`. H_j is symmetric PSD. **Hessians may
  differ between tasks and need not commute.** Constants (label-noise sigma_j^2/2) are dropped from F.
  The canonical instance is linear regression, x ~ N(0, H_j), y = <x, opt_j> + eps, eps ~ N(0, sigma_j^2).
  The Gaussian input distribution is used **only** for the minibatch noise covariance (N2).
- **(Mix) Replacement replay.** At step t of a phase, the expected gradient is
  `g_t = lam_t g_old(theta_t) + (1 - lam_t) g_new(theta_t)`, with lam_t in [0, 1] arbitrary per step
  (the code does not enforce the range).
  Every component c has gradient `g_c(theta) = H_c theta - f_c` with `f_c = H_c opt_c`. The old pool may
  hold several components with replay mixture weights pi_j (default equal):
  `g_old = sum_j pi_j g_{old_j}`. For a single boundary, the old pool is the old task, or its buffer (B2).
- **(HB) Heavy ball, PyTorch convention, any beta and any lr schedule.**
  `v_{t+1} = beta v_t + g_t (+ xi_t)`, `theta_{t+1} = theta_t - eta_t v_{t+1}`. beta and eta_t can be
  set per phase. Weight decay is ignored.
- **(B2) Optional finite buffer (as in T4).** m stored examples (X in R^{m x d}, Y). Replay uses the
  empirical loss `|X theta - Y|^2/(2m) = 1/2 (theta - ahat)^T Hhat (theta - ahat) + const`, with
  `Hhat = X^T X/m` and `ahat = X^+ Y` (min-norm; `Hhat ahat = X^T Y/m` exactly, even when rank-deficient).
  **The objective still uses the population old loss.** `sample_buffer` draws X, Y iid from a Task.
  This reproduces T4 (L), (B) and (E_B) when H_o = h0 I. Check (4) confirms T4 Lemma 2 to 2e-14.
- **(W2) Objective.** `F = sum_j w_j L_j(theta_end)` over population tasks. For one boundary,
  `F = w L_old + (1 - w) L_new`. F is evaluated at the end of the last phase.
- **(S2) Multi-task streams.** A stream is a list of phases. Phase k = 1..K-1 trains task k and replays
  tasks 0..k-1 (or their buffers) with weights pi^(k), ratio schedule lam^(k) and lr schedule eta^(k).
  The state (theta, v) carries over between phases. With `reset_v=True`, the velocity is zeroed at the
  start of each phase (fresh optimizer, as in the CIFAR runner). The stream objective
  `F = sum_j w_j L_j` is a weighted sum over all tasks. The response to every boundary's schedule comes
  from one backward costate pass through all later phases. The single-boundary model with w standing in
  for "all earlier tasks" (MODEL.md) is the special case K = 2. A stream is **not** a sum of independent
  boundaries, because later phases transport the earlier boundaries' effects.
- **(N2) Optional minibatch noise.** Batch size b. Each of the b samples is drawn **iid from the
  mixture**: old_j w.p. lam_t pi_j, new w.p. 1 - lam_t. Population examples are Gaussian (Q2); buffer
  examples are uniform over the m rows, with replacement. The step uses the minibatch-mean gradient
  `mean_k x_k (x_k.theta - y_k)`. Conditional on theta, the noise xi_t has mean 0 and covariance

      Cov(xi | theta) = [ sum_c p_c Sigma_c(theta) + sum_c p_c (g_c - gbar)(g_c - gbar)^T ] / b,

  which for one old component is
  `[lam Sigma_o + (1 - lam) Sigma_n + lam (1 - lam)(g_o - g_n)(g_o - g_n)^T] / b`. The mixture term is
  `lam (1 - lam)(g_o - g_n)(g_o - g_n)^T / b`. The within-task per-sample covariances are:
  - population Gaussian task, with r = theta - opt: `Sigma(theta) = H r r^T H + (r^T H r + sigma^2) H`
    (Gaussian fourth moment);
  - buffer: the empirical covariance over the m rows of `x_j (x_j.theta - y_j)`.

  Not modelled: a **fixed** count of old samples per batch (stratified sampling). That removes the
  mixture term and leaves `[lam Sigma_o + (1 - lam) Sigma_n]/b` when lam b is an integer. Also not
  modelled: sampling without replacement, non-Gaussian inputs (other fourth moments change Sigma), and
  label noise in the noise-free runs (it is irrelevant there).

## 2. Dynamics and exact formulas

Write `K_t = H_n + lam_t D` and `f_t = f_n + lam_t e`, with `D = H_o - H_n` and `e = f_o - f_n`
(old = pi-mixture or buffer). Then, with state z = (theta, v),

    z_{t+1} = A_t z_t + c_t,   A_t = [[I - eta_t K_t, -eta_t beta I], [K_t, beta I]],   c_t = (eta_t f_t, -f_t).

lam_t enters **both** the transition matrix A_t (unless D = 0) and the forcing c_t, so the dynamics
are bilinear in (state, schedule). theta_end is not affine in the schedule when H_o != H_n. It is
affine in each **single** lam_s, so F is exactly quadratic in each single lam_s. (lam_s affects only
step s, and the later dynamics are linear in the state.) Central finite differences are therefore exact
up to roundoff for any step, which check (2) uses.

**Costate (exact first-order response).** Let `p_{t+1} = (p_theta, p_v) = dF/dz_{t+1}`. Start with
`p_theta = grad F(theta_end) = Q theta_end - q` (Q = sum_j w_j H_j) and `p_v = 0`. Going backwards,
let `q_t = p_v - eta_t p_theta`. Then

    dF/dlam_t = q_t . delta_t,       delta_t = g_old(theta_t) - g_new(theta_t) = D theta_t - e,
    p_theta <- p_theta + K_t^T q_t,  p_v <- beta q_t,

and a velocity reset at a phase start sets p_v = 0 before entering the previous phase. The pass also
returns dF/dtheta_0 and dF/dv_0. Under H_o = H_n = H, delta_t = H(b - a) is constant and
this is model.py's G kernel: `dF/dlam_s = sum_i c_i (y_{R,i} - w) G_i(s)` (check (1), 6e-15).

**Moments under noise (exact).** E[xi xi^T] is an explicit quadratic function of (E theta, E theta theta^T).
So the first and second moments of z close: with m = E z and Z = E z z^T,

    m' = A m + c,   Z' = A Z A^T + A m c^T + c m^T A^T + c c^T + B N B^T,   B = (-eta I; I),

where N = E[Cov(xi | theta)] is evaluated from the current (m, Z). The mean equals the deterministic run
exactly, because the expected gradient is affine in theta. `E[F] = F(E theta) + 1/2 tr(Q Cov theta)`.

## 3. API (`model2.py`)

Components and problem construction:
- `Task(H, opt, sigma2=0.0)`: population component; `.H .f .opt .g2(mu, S) .sample(rng, shape)`.
- `Buffer(X, Y)`: empirical component (Hhat, ahat = X^+ Y), same interface; `sample_buffer(rng, task, m)`.
- `Phase(new, old, lam, eta, beta=.9, pi=None, reset_v=False)`: one task's training. `old` is a
  component or a list. `.mats() -> (Ho, fo, Hn, fn)`; `.components(t) -> [(prob, comp)]`.
- `Objective(tasks, weights)`: callable `F(theta)` (vectorized over (..., d), complex-safe);
  `.grad(theta)`; `.expected(mean, cov)`.
- `two_task(Ho, a, Hn, b, lam, eta, w, beta=.9, buffer=None, sigma2_o=0, sigma2_n=0) -> (phases, obj)`.
- `stream(tasks, lams, etas, weights=None, beta=.9, buffers=None, reset_v=False, pis=None) -> (phases, obj)`.

Dynamics:
- `simulate(phases, theta0, v0=None, path=False) -> (theta_end, v_end[, per-phase theta paths])`.
  Deterministic. theta0 may be a batch (..., d) or complex (for complex-step checks).
- `grad_lam(phases, obj, theta0, v0=None) -> (F, [dF/dlam per phase], dF/dtheta0, dF/dv0)`: costate.
- `grad_noise_cov(phase, t, mu, S=None, b=1)`: noise covariance at theta = mu, or averaged over (mu, S).
- `moments(phases, theta0, b, v0=None, path=False) -> (mean_theta, cov_theta[, per-step list])`.
- `simulate_sampled(phases, theta0, b, n_paths, rng, v0=None) -> theta_end (n_paths, d)`: literal minibatches.

Helpers: `rand_spd(rng, d, lo, hi)`, `commutator_norm(A, B)`,
`to_model1(H, a, b, theta0, v0=None) -> (hs, c, y0, u0, V, Delta_eig)` (shared-Hessian reduction).
Re-exported from model.py: `cosine, constant, step, warmup_cosine, reversed_cosine, SCHEDULES, ramp, window`.

Cost: deterministic runs and the costate cost O(R d^2). `moments` costs O(R d^3), plus O(R m d^2) per buffer.
Intended for d up to a few hundred.

## 4. Check results (`checks/model2_check.py`, seed 20261118)

| Check | Result |
|---|---|
| (1) H_o = H_n: theta_R vs model.simulate (6 cases: cosine R=1200 and R=500, step beta=.5, warmup beta=0, reversed cosine, constant beta=.99; random lam, theta0, v0) | rel err 4.8e-14 |
| (1) F vs model.F; dF/dlam vs sum_i c_i (y_i - w) model.G_i | 1.2e-14; 6.3e-15 |
| (2) costate vs complex step, non-commuting H_o, H_n (\|\|[H_o,H_n]\|\|_F = 0.13 to 1.5, beta in {.9, .5, 0}), buffer m=3 < d=5, 4-task stream with pi weights (reset_v on and off), stream with buffers | max rel 4.3e-15 |
| (2) costate vs central FD (exact up to roundoff, see sec. 2) | max rel 6.0e-9 (reset stream; others <= 2.3e-10) |
| (2) dF/dtheta0 vs complex step | <= 3.4e-14 |
| (3) noise covariance = mixture decomposition | 2.0e-16 |
| (3) per-sample covariance formula vs 4e6 sampled gradients | max \|z\| 1.4 (9 entries) |
| (3) moments mean = deterministic run (4 cases) | <= 6.1e-16 |
| (3) exact moments vs literal-minibatch MC, 40000 paths (two-task ramp b=4; random lam b=1 beta=.5; buffer m=5 b=2; 3-task stream with reset b=3); mean, cov entries, E[F] | max \|z\| 1.0, 2.2, 2.5, 1.9 (10 stats each; marginal kurtosis <= 10.4) |
| (3) moments vs **exact enumeration** (old and new tasks both buffers, 15625 weighted paths; b=1 R=6 and b=2 R=3) | mean <= 2.1e-15, cov <= 9.1e-15 |
| (4) T4 Lemma 2 (h0 I, buffer m=4 < p=6, flat lam in {0, .3, .8, 1}) | 2.1e-14 |

Caveat found while checking: at batch size 1 with lr 0.3 and beta = 0.9, theta_end is very
heavy-tailed (marginal kurtosis up to 4000). There, Monte Carlo sample means and SEs are unreliable,
even though the exact moments are correct (the enumeration check covers b = 1 with beta = .9).
The MC cases therefore use lr 0.1 and print the kurtosis. Pillars that compare against MC should do the same.
