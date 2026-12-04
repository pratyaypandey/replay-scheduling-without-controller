# N: gradient noise vs replay ratio — descriptive

Registration: `registrations/section4/N.md` (7b04ada). Code: `src/scale/noise.py`. Data: `experiments/section4/N/rot5-s<seed>-t2_r<update>.json`.
There is no pass/fail rule, by registration.

## Assumption under test (4.7)

The per-example gradient covariance is rho H / b, independent of lambda and of the state.

## Rot-5 MLP

Setup: 3 seeds (fresh 72–74), 5 checkpoints in task 3 (updates 120, 360, 600, 839, 1079 of 1200),
200 minibatches of 200 per lambda.

tr Cov(g) relative to lambda = 0, mean over 3 seeds:

| Update in task 3 | λ = 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| 120 | 1 | 0.817 | 0.659 | 0.482 | 0.297 | 0.098 |
| 360 | 1 | 0.829 | 0.622 | 0.417 | 0.235 | 0.031 |
| 600 | 1 | 0.819 | 0.616 | 0.433 | 0.233 | 0.022 |
| 839 | 1 | 0.796 | 0.598 | 0.407 | 0.203 | 0.018 |
| 1079 | 1 | 0.802 | 0.612 | 0.420 | 0.219 | 0.015 |

Variance of u_i^T g relative to lambda = 0, averaged over the top 20 eigenvectors (3→4 boundary of the
same run), all checkpoints and seeds:

| Eigenvectors | λ = 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| old | 1 | 0.824 | 0.632 | 0.439 | 0.240 | 0.041 |
| new | 1 | 0.819 | 0.620 | 0.431 | 0.229 | 0.029 |
| mix | 1 | 0.821 | 0.624 | 0.437 | 0.238 | 0.037 |

## Reading

- On Rot-5 the gradient noise depends strongly on lambda. It falls almost linearly to 2–10% of its
  lambda = 0 value at lambda = 1, at every checkpoint and in every eigen-direction measured.
- The 2% memory (240 examples per task) is close to memorized, so memory examples contribute little
  gradient variance. The noise is carried mostly by the new-task share of the batch.
- The independence assumption behind N = T - U in 4.7 does not describe this regime. A noise variance
  that scales roughly with (1 - lambda) would be the closer model.

## CIFAR-100 ResNet-18

Setup: 3 seeds (fresh 69–71), 5 checkpoints in task 3 (updates 100, 300, 500, 699, 899 of 1000), 200 minibatches per lambda.
Modal A100. Data: `experiments/section4/N/cifar/`.

tr Cov(g) relative to lambda = 0, mean over 3 seeds:

| Update in task 3 | λ = 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| 100 | 1 | 1.106 | 1.202 | 1.306 | 1.432 | 1.558 |
| 300 | 1 | 1.067 | 1.151 | 1.243 | 1.372 | 1.492 |
| 500 | 1 | 1.030 | 1.080 | 1.177 | 1.314 | 1.470 |
| 699 | 1 | 0.979 | 1.002 | 1.092 | 1.254 | 1.479 |
| 899 | 1 | 0.922 | 0.914 | 0.997 | 1.189 | 1.494 |

Projected variance relative to lambda = 0 (top-20 eigenvectors, 3→4 boundary):

| Eigenvectors | λ = 0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| old | 1 | 1.016 | 1.040 | 1.108 | 1.203 | 1.368 |
| new | 1 | 1.006 | 1.025 | 1.092 | 1.169 | 1.322 |
| mix | 1 | 1.008 | 1.028 | 1.097 | 1.178 | 1.334 |

## Reading across both benchmarks

The assumption fails in both settings, in opposite directions:
- **Rot-5:** noise falls to 2–10% at lambda = 1. The small memory is memorized.
- **CIFAR-100:** noise rises by about 1.5x at lambda = 1.
  - Memory examples from old classes carry large, varied gradients in a class-incremental 100-way head.
  - Late in the task the dependence is U-shaped, with a minimum near lambda = 0.4.

So the noise term in 4.7 depends on the schedule. The bound N, computed with lambda-independent noise,
misstates the noise a schedule faces. Whether a lambda-dependent noise term changes the gain bound
qualitatively is not tested here.
