# Pillar H. Noise vs persistence: what minibatch noise adds to the replay-schedule model

Checks: `pillars/H/checks/h_check.py` (identities, Monte Carlo, boundary attempts),
`pillars/H/checks/h_e2.py` (predictions for E2) and `pillars/H/checks/h_repair.py` (the repairs made after
the adversarial review, sec. 9). Library: `pillars/H/checks/h_lib.py`. Run them from `theory/` with
`.venv/bin/python`. They import `model.py` and `model2.py` unchanged.

Conventions (stated after review): cosine `eta_t = eta_min + (eta_0 - eta_min)(1 + cos(pi t/(R-1)))/2`
(`model.cosine`), ramp = `linspace(0.2, 0.8, R)`, reversed ramp = 1 - ramp, (Start) = conflict
directions at y = 1, u = 0 and bulk directions at their optimum (x = 0) unless stated otherwise.

## Summary of results and labels

| result | label |
|---|---|
| **Lemma H0** Exact conditional noise covariance. In the shared-Hessian eigenbasis its diagonal is `b N_ii = h_i^2[(x_i - lam Delta_i)^2 + 2 lam(1-lam) Delta_i^2] + h_i [2 L_mix(theta) + s_lam]` | PROVED (model M + N2) |
| **Thm H1** (a) E[theta_t] is the deterministic run, so the persistence part F_det(lam) does not depend on b. (b) Exactly, `E[F] = F_det + 1/2 sum_s tr(Pbar_{s+1} B_s N_s B_s^T)`, with Pbar the transported objective. (c) `E[F] = F_det + sum_{k=1}^{R} V_k(lam) b^{-k}`, with every V_k >= 0 and independent of b | PROVED (general model M2: non-commuting Hessians, buffers, streams with reset) |
| **Thm H2** Kernel form of the leading noise coefficient V_1 in model M, through the T1 kernel G and a noise kernel Gamma(s) = sum_i k_i G_i(s)^2, written with the raw residuals `r_i(s) = h_i (x_is - lam_s Delta_i)^2` (so bulk directions away from their optimum are kept). The mixture term alone contributes `1/(2b) sum_s lam_s(1-lam_s) sum_i k_i c_i G_i(s)^2` | PROVED (model M + N2). Statement repaired after review: the original y-unit form dropped `h_j x_j^2` for Delta_j = 0 and was exact only with the bulk at its optimum |
| **Cor H3** Ramp minus constant. The lam(1-lam) parts of the noise (mix + cross) favour the ramp by exactly `1/(2b) sum_s (2W(s) + Gamma(s) C)(lam_s - 1/2)^2` (mix alone: `1/(2b) sum_s W(s)(lam_s - 1/2)^2`). They are **identical for the ramp and the reversed ramp**, so this part is a Jensen effect (distance from 1/2), not a late-placement effect. The ramp and the reversed ramp are separated only by the tracking part and, when sigma_o^2 != sigma_n^2, by the label part (exactly `1/(2b)(sigma_o^2 - sigma_n^2) sum_s Gamma(s)(lam_s - lam'_s)`) | PROVED (leading order in 1/b). The size and sign of the tracking part are NOT proved: numerically it is small and favours the constant without a bulk, and it can dominate with a bulk (sec. 5, Reading 4) |
| **Prop H4** `N(lam=1) - N(lam=1/2) = [(Sigma_o - Sigma_n)/2 - delta delta^T/4]/b`. The mixture term always makes lam = 1 *quieter* than lam = 1/2. In model M with one direction, lam = 1 is noisier iff `y < 3/8 + (sigma_o^2 - sigma_n^2)/(4c)`; with no label noise (or sigma_o^2 = sigma_n^2), iff y < 3/8 (new-biased state) | PROVED (identity in M2; threshold for one direction in M). Summary wording narrowed after review: the earlier "only when new-biased" is false with sigma_o^2 > sigma_n^2 |
| **Prop H5** (a) E[F] is exactly a quadratic in each single lam_s, with second derivative `2(1 - 1/b) Gamma_s`, where `Gamma_s >= 0` (in M, `>= 1/2 sum_i c_i G_i(s)^2`). It is affine in each lam_s at b = 1. (b) Jointly, F_det + V_1/b is not convex | (a) PROVED (M2); (b) PROVED BY EXPLICIT EXAMPLE (numerical, margin 1e10 x roundoff; parameters now fully stated) |
| **Thm H6** As b -> infinity, every limit point of the budget- and box-constrained optima minimizes V_1 over the deterministic optimal set S*. Noise selects among T3's many equivalent schedules | PROVED (M2) |
| **Prop H7** (transport channel) With H_o != H_n, the noise part depends on *when* replay happens, through the contraction of earlier noise (Wen et al.'s mechanism). It is reversal-asymmetric. With D = 0 it is not, apart from the tracking (and unequal label-noise) term. **Its sign is not fixed:** an old-specific block makes noise favour late replay, a new-specific block makes it favour early replay | Illustration: NUMERICAL (block examples of both signs). No general theorem, no sign claim |
| **E2-1** Pure (A): rho = 1 exactly in the model (fixed R, lr, spectrum) | PROVED (by H1(a)) |
| **E2-2** Pure (B), far from the noise-stability edge: rho_B = 1/8 + O(1/b) (computed 0.1249-0.1250) | PROVED (H1(c)) + numerical |
| **E2-3** Mixture at harness settings with only the conflict directions carrying noise: noise share f(200) <= 1.7e-3, rho >= 0.9985, on all six E1 spectra, MNIST and CIFAR settings, under iid **and** under stratified mixture sampling. This is a lower bound on the noise share (a real network has noise in every curved direction), not a prediction of it | NUMERICAL PREDICTION under the stated assumptions (no constant fitted here; the E1 spectra inherit a 12-point kappa calibration) |
| **E2-4** rho reaches E2's threshold 0.5 only when an unidentified bulk of noise-carrying directions is large and low-curvature: in 5 of 18 cells per setting (kappa_b = 10), at N_x = 4.4e4 to 5.6e4, where rho_B is about 0.01, the b = 200 noise is 1.5-2.0 x F_det and b = 200 -> 1600 cuts the loss by 58-65%. In the other cells the bulk flips the sign of the b = 200 advantage (pole of rho) before rho reaches 0.5. Also: rho > 1 is possible in model M + noise (slow conflict direction + bulk) | NUMERICAL, CONDITIONAL on the bulk model (scanned, not identified). Table (ii) regenerated after review: the earlier numbers were at the pole of rho, not at a crossing, and are withdrawn. The accuracy reading of rho in this regime needs a common local slope (L) across b = 200 and 1600, an extra assumption |
| **Answer to (3)** Can lam(1-lam) explain why heavy late replay (lam near 1) differs from lam near 0.5? In the direction of a *penalty* on lam near 1: no. The lam(1-lam) parts of V_1 (mix + cross, weights `2W + Gamma C >= 0`) are largest at lam = 1/2 and fall as lam moves toward 1 (or 0) | PROVED for the mix + cross parts of V_1 (H2/H3) in model M; says nothing about the tracking and label parts; open in M2. (Earlier cited H4, a fixed-state comparison, which is the wrong proof) |

---

## 1. Model and assumptions

All of model M2 (`MODEL2.md` sec. 1) with the noise option on: (Q2), (Mix), (HB), (W2), (S2), and
**(N2) minibatch noise**. Each of the b samples at step t is drawn iid from the mixture: old component j
with probability lam_t pi_j, new with probability 1 - lam_t. Population components have Gaussian inputs
x ~ N(0, H_c) and labels y = <x, opt_c> + eps, eps ~ N(0, sigma_c^2). Buffer components draw a uniform
row with replacement. The step uses the minibatch mean of the per-sample gradients x (x.theta - y).

With z = (theta, v) and `xi_t` = minibatch gradient minus expected gradient at theta_t:

    z_{t+1} = A_t z_t + c_t + B_t xi_t,   A_t = [[I - eta_t K_t, -eta_t beta I], [K_t, beta I]],
    c_t = (eta_t f_t, -f_t),  B_t = (-eta_t I; I),  K_t = H_n + lam_t D,  D = H_o - H_n,
    E[xi_t | past] = 0,   Cov(xi_t | theta_t) =: Ncond_t(theta_t) (already divided by b); N_t := E[Ncond_t(theta_t)].

A velocity reset at a phase start applies `z <- J z`, J = diag(I, 0). The objective is
`F(theta) = sum_j w_j L_j(theta)` = `1/2 theta^T Q theta - q.theta + const`, with Q PSD.

**Special case M (shared Hessian), used in H0, H2, H3, H4 and E2.** H_o = H_n = H = sum_i h_i e_i e_i^T,
one old component, x_i = (theta - b)_i, Delta_i = (a - b)_i, c_i = h_i Delta_i^2, y_i = x_i / Delta_i.
G_i(s) is the T1 kernel (`model.G`). **Directions with Delta_i = 0 are not dropped here.** Under noise
they carry variance and add to F. A group of k_i identical such directions is the **bulk** (multiplicity
k_i). The **noise kernel** is `Gamma(s) = sum_i k_i G_i(s)^2`, summed over all directions.

Assumptions used beyond MODEL2.md, each named where it is used:
- **(Gauss)** Gaussian inputs, for the within-task covariance (H0, H2, H4, E2). Buffers keep the
  empirical covariance (H1, H5, H6 hold for them too).
- **(Agg)** and **(Start)** exactly as in E1 (`REGISTRATION-equivalence.md` sec. E1.3): only for the E2
  numbers.
- **(L)** Accuracy is locally affine and decreasing in loss (T1). Only for reading rho, a ratio of loss
  differences, as E2's accuracy ratio.

Not modelled: stratified sampling, sampling without replacement, non-Gaussian fourth moments, buffer
reuse across epochs (E2 confound 1), cross-entropy, BatchNorm.

## 2. Statements

**Lemma H0.** Conditional on theta, Cov(xi) = `[lam Sigma_o + (1-lam) Sigma_n + lam(1-lam) delta delta^T]/b`,
with delta = g_o - g_n (MODEL2.md). In model M under (Gauss), delta = -H Delta is **constant**, and in
the eigenbasis

    b N_ii = h_i^2 [ (x_i - lam Delta_i)^2 + 2 lam(1-lam) Delta_i^2 ] + h_i S(theta),
    S(theta) = sum_j k_j h_j [ (x_j - lam Delta_j)^2 + lam(1-lam) Delta_j^2 ] + lam sigma_o^2 + (1-lam) sigma_n^2
             = 2 L_mix(theta) + s_lam,     L_mix = lam L_o + (1 - lam) L_n.

Averaged over theta with mean mu and covariance C, the same formula holds with `(x_i - lam Delta_i)^2`
replaced by `(mu_i - lam Delta_i)^2 + C_ii`. It involves the diagonal of C only.

**Theorem H1.** In model M2 with (N2) and any components (population or buffer):
(a) `E z_t` equals the deterministic run for every t and every b. Hence `F_det(lam) := F(E theta_R)` does
not depend on b.
(b) Exactly, `E[F] = F_det(lam) + 1/2 sum_{s=0}^{R-1} tr(Pbar_{s+1} B_s N_s B_s^T)`, where
`N_s = E[Cov(xi_s | theta_s)]`, `Pbar_R = diag(Q, 0)`, `Pbar_s = A_s^T Pbar_{s+1} A_s`, with `J^T . J`
inserted at each reset.
(c) There are functions V_k(lam) >= 0, k = 1..R, not depending on b, with
`E[F](lam; b) = F_det(lam) + sum_{k=1}^{R} V_k(lam) b^{-k}`. For any two schedules p, q, the advantage
`Delta(b) = E[F](q;b) - E[F](p;b)` splits into a b-independent persistence part
`F_det(q) - F_det(p)` and a noise part that is a polynomial in 1/b with no constant term. Its leading
coefficient is `V_1(q) - V_1(p)`, and
`V_1 = 1/2 sum_s tr(Pbar_{s+1} B_s N0_s B_s^T)`, with N0_s = b N_s evaluated on the deterministic path
(C = 0).

**Theorem H2 (kernel form, model M; repaired).** Under (Gauss), with the raw residuals on the
deterministic path `r_i(s) = h_i (x_is - lam_s Delta_i)^2` (x_is the deterministic path),

    V_1(lam) = 1/2 sum_s [ sum_i k_i G_i(s)^2 ( r_i(s) + 2 lam_s(1 - lam_s) c_i )
                           + Gamma(s) ( sum_j k_j ( r_j(s) + lam_s(1 - lam_s) c_j ) + s_lam_s ) ].

For Delta_i != 0, `r_i = c_i (y_is - lam_s)^2`. For a bulk direction (Delta_i = 0), `r_i = h_i x_is^2`,
which does not depend on lam and vanishes iff the bulk starts (hence stays) at its optimum. The y-unit
form of the original statement, `c_i (y_is - lam_s)^2` for every i, is the special case x_bulk ≡ 0.
Split into four parts:
- **mix** = `1/2 sum_s lam_s(1-lam_s) sum_i k_i c_i G_i(s)^2`: the mixture term alone;
- **cross** = `1/2 sum_s lam_s(1-lam_s) [sum_i k_i c_i G_i(s)^2 + Gamma(s) C]`, C = sum_j k_j c_j: within-task
  noise at the mixed optimum;
- **track** = the r terms (lag behind the moving target, plus any lam-independent bulk offset), >= 0;
- **label** = the label-noise terms `1/2 sum_s Gamma(s) s_lam_s`.

With beta = 0, `G_i(s)^2 / h_i^2 = eta_s^2 prod_{t>s} (1 - eta_t h_i)^2`. This is exactly the
variance-term weight of Wen et al. (their App. J.1, Eq. 8), here multiplied by a noise level that
depends on the schedule through lam_s(1 - lam_s) and the residuals.

**Corollary H3 (ramp, constant, reversed ramp).** Let W(s) = sum_i k_i c_i G_i(s)^2. For any schedule lam
and the constant 1/2:
- `mix(1/2) - mix(lam) = 1/2 sum_s W(s)(lam_s - 1/2)^2 >= 0`;
- `cross(1/2) - cross(lam) = 1/2 sum_s (W(s) + Gamma(s) C)(lam_s - 1/2)^2 >= 0`;
- hence `(mix + cross)(1/2) - (mix + cross)(lam) = 1/2 sum_s (2W(s) + Gamma(s) C)(lam_s - 1/2)^2 >= 0`;
- for two schedules lam, lam': `label(lam) - label(lam') = 1/2 (sigma_o^2 - sigma_n^2) sum_s Gamma(s)(lam_s - lam'_s)`.

The mix and cross parts depend on lam only through `(lam_s - 1/2)^2`. So the ramp 0.2 -> 0.8 and the
reversed ramp 0.8 -> 0.2 have **identical** mix and cross parts. The label part is identical for them iff
sigma_o^2 = sigma_n^2 or `sum_s Gamma(s)(lam_s - 1/2) = 0` (ramp minus reversed is `2(lam_s - 1/2)`);
otherwise it separates them, since Gamma(s) is not symmetric in s. Example: R = 300, cosine
0.05 -> 1e-4, h = 1, sigma_o^2 = 1, sigma_n^2 = 0 gives label(ramp) - label(reversed) = +3.0e-3. If `|lam_s - 1/2| <= delta` for all s, then
`(mix + cross)(1/2) - (mix + cross)(lam) <= 4 delta^2 (mix + cross)(1/2)`. For the ramp, delta = 0.3, so
the lam(1-lam)-driven noise advantage is at most 36% of the constant schedule's lam(1-lam)-driven noise.

H3 says nothing about the size or sign of the tracking part. That is numerical only (sec. 4 and
Reading 4).

**Proposition H4 (lam = 1 vs lam = 1/2 at a fixed state).** In M2, for every theta:
`b [N(1) - N(1/2)] = (Sigma_o(theta) - Sigma_n(theta))/2 - delta(theta) delta(theta)^T / 4`.
The mixture term contributes `-delta delta^T/4` (it vanishes at lam = 1). In model M under (Gauss), the
diagonal is
`b [N(1) - N(1/2)]_ii = h_i^2 Delta_i^2 (1/4 - y_i) + (h_i/2) sum_j k_j c_j (1 - 2 y_j) + (h_i/2)(sigma_o^2 - sigma_n^2)`.
With one direction this is `h c (3/4 - 2y) + (h/2)(sigma_o^2 - sigma_n^2)` (c = h Delta^2): lam = 1 is
noisier than lam = 1/2 iff `y < 3/8 + (sigma_o^2 - sigma_n^2)/(4c)`. With no label noise (or equal label
noise) the threshold is y < 3/8, i.e. only new-biased states. With sigma_o^2 > sigma_n^2, lam = 1 can be
noisier at old-biased states too (y = 0.9, c = h = 1, sigma_o^2 = 3, sigma_n^2 = 0 gives +0.45). With
several directions no single threshold is claimed.

**Proposition H5.** (a) In M2, for each s, E[F] is a polynomial of degree <= 2 in lam_s (others fixed),
with `d^2 E[F]/dlam_s^2 = 2 (1 - 1/b) Gamma_s` and `Gamma_s >= 0`. At b = 1, E[F] is affine in each
lam_s. In model M, `2 Gamma_s >= sum_i c_i G_i(s)^2`, so
`d^2 E[F]/dlam_s^2 >= (1 - 1/b) sum_i c_i G_i(s)^2`.
(b) The joint Hessian of `F_det + V_1/b` can be indefinite. Example: a 120-step cosine (0.1 -> 1e-3,
indexed t/(R-1)), beta 0.9, one direction with kappa = 100 (h = kappa(1-beta)/(eta_0 R)) and Delta
normalised so that c = h Delta^2 = 1, y_0 = 1, u_0 = 0, w = 1/2, b = 200, no label noise, at the ramp. The
eigenvalues are -1.05e-5 and up to 4.17e-2. (Reviewer: with Delta = 1 instead, -8.8e-6 and 3.49e-2; also
indefinite under stratified sampling and at R = 40.) The function is an exact quadratic in lam, and the finite-difference error is about
1e-15.

**Theorem H6 (selection by noise).** Let Lambda be compact (for example the box [0,1]^R intersected with
a budget hyperplane), S* = argmin_Lambda F_det, and lam_b in argmin_Lambda E[F](.; b). Every limit
point of lam_b as b -> infinity lies in argmin_{S*} V_1.

**Proposition H7 (transport channel, numerical).** With D = H_o - H_n != 0, V_1 depends on when replay
happens through Pbar (later replay changes the contraction A_t^T ... A_t applied to earlier noise).
Examples (R = 200, cosine 0.1 -> 1e-3, beta 0.9, w = 0.6, a = e_1, b = 0), with blocks
diag(shared 0.5, old-specific 0.8, new-specific 0.8):
- (V_1(reversed) - V_1(ramp)) / V_1(const) = +4e-5 when all blocks are shared (D = 0);
- +0.43 with an old-specific block only (noise favours late replay);
- +0.12 with both an old-specific and a new-specific block;
- **-0.31** with a new-specific block only (diag H_o = (0.5, 1e-3, 1e-3), diag H_n = (0.5, 1e-3, 0.8);
  reviewer's case): noise favours **early** replay. The reviewer finds this sign in 47% of 40 random block
  configurations.

So the transport channel exists, but its sign depends on which task's curvature replay adds. No sign is
claimed, and H7 must not be read as "noise rewards late replay".

## 3. Proofs

**Lemma H0.** The decomposition into within-component and mixture covariance is MODEL2.md (N2). It
follows from the law of total covariance over the component label of one sample, divided by b for b iid
samples.

Model M under (Gauss): g_o - g_n = H(theta - a) - H(theta - b) = -H Delta, which does not depend on
theta. Its outer product has diagonal entries h_i^2 Delta_i^2 in the eigenbasis.

The Gaussian per-sample covariance is `Sigma_c = H r_c r_c^T H + (r_c^T H r_c + sigma_c^2) H`
(MODEL2.md; Isserlis), with r_o = theta - a and r_n = theta - b. In the eigenbasis its diagonal is
`h_i^2 r_{c,i}^2 + h_i (sum_j h_j r_{c,j}^2 + sigma_c^2)`.

Weight by lam and 1 - lam and use the identity
`lam (x - Delta)^2 + (1 - lam) x^2 = (x - lam Delta)^2 + lam(1 - lam) Delta^2`
(expand: both sides equal `x^2 - 2 lam Delta x + lam Delta^2`). Coordinate i of the h_i^2 part gives
`(x_i - lam Delta_i)^2 + lam(1-lam) Delta_i^2`. Adding the mixture diagonal `lam(1-lam) Delta_i^2` gives
the 2 lam(1-lam). The scalar part gives S(theta) with multiplicities.

Averaging over theta replaces each `x_j^2`-type term by its expectation:
`E (x_j - lam Delta_j)^2 = (mu_j - lam Delta_j)^2 + C_jj`. Only diagonal C_jj appear. QED

**Theorem H1.**
(a) `E[xi_t | z_t] = 0`, so `E z_{t+1} = A_t E z_t + c_t`. A_t and c_t are deterministic (lam is
open loop), so this is the deterministic recursion, and the reset `z <- J z` is linear. F_det is
F at the deterministic theta_R, which contains no b.

(b) Unroll: `z_R - E z_R = sum_s Phi(R, s+1) B_s xi_s`, where Phi is the product of the A's (and J's)
and z_0 is deterministic. For r < s, `E[xi_s xi_r^T] = E[ E[xi_s | F_s] xi_r^T ] = 0` (tower property;
xi_r is F_s-measurable). Also `E[xi_s xi_s^T] = E[Cov(xi_s | theta_s)] = N_s`. So
`Cov z_R = sum_s Phi(R,s+1) B_s N_s B_s^T Phi(R,s+1)^T`.

F is quadratic, so `E[F] = F(E theta_R) + 1/2 tr(Q Cov theta_R)`. Also
`tr(Q Cov theta_R) = tr(diag(Q,0) Cov z_R)`. Cycling the trace gives Pbar_{s+1} = Phi^T diag(Q,0) Phi,
which satisfies the stated backward recursion.

(c) Cov(xi | theta) is a quadratic function of theta (MODEL2.md: E[xi xi^T] is an explicit quadratic
function of (E theta, E theta theta^T)). Write E theta_s = m_s (b-free by (a)) and C_s = Cov theta_s.
Then `b N_s = N0_s + L_s(C_s)`, with N0_s = b N at theta = m_s and L_s linear. **L_s maps PSD matrices
to PSD matrices:** for C = u u^T, L_s(C) is the covariance, over the sampled component and example, of
`x x^T u` (population: `H u u^T H + (u^T H u) H` for Gaussian inputs) plus `sum_c p_c (H_c - K) u u^T (H_c - K)^T`
from the mixture term. Both are PSD. By linearity, the same holds for C = sum of such rank-one terms.

The covariance recursion (from (b)) is `Cov z_{t+1} = A_t Cov z_t A_t^T + B_t N_t B_t^T`, with
J Cov J^T at resets. Define `C^(1)_{t+1} = A_t C^(1)_t A_t^T + B_t N0_t B_t^T` and
`C^(k+1)_{t+1} = A_t C^(k+1)_t A_t^T + B_t L_t(C^(k)_t) B_t^T` (L_t acting on the theta-block), all
starting at 0 and with J . J^T at resets. By induction on t,
`Cov z_t = sum_{k>=1} b^{-k} C^(k)_t` (substitute and match powers of 1/b). Each C^(k)_t is PSD
(sum of congruences of PSD matrices). C^(k)_t = 0 for k > t, since each order needs one more step.
Set `V_k = 1/2 tr(Q C^(k)_R) >= 0` (trace of a product of PSD matrices). V_1 is the k = 1 term, which
gives the stated formula by the same trace cycling as in (b). QED

**Theorem H2.** Shared Hessian: A_t is block-diagonal over eigen-directions (2x2 blocks), and Q = H is
diagonal there. So `tr(Q Cov theta_R) = sum_i k_i h_i Var(x_{R,i})`, and Var(x_{R,i}) is driven only by
N_ii (off-diagonal noise entries feed only off-diagonal covariances). In direction i, noise enters as
`xi (-eta_s, 1)` in (x, v). T1's kernel is `G_i(s) = h_i e_1^T Phi_i(R,s+1)(eta_s, -1)^T`. Hence the
response of x_R to a unit noise impulse at s is `-G_i(s)/h_i`, and its variance contribution is
`G_i(s)^2 N_ii(s) / h_i^2`.

Multiply by k_i h_i/2, insert N0_ii from H0 on the deterministic path with C = 0, and write
`h_i (x_i - lam Delta_i)^2 = r_i` and `h_i Delta_i^2 = c_i`. The h_i^2 part of N0_ii gives
`(k_i/2) G_i(s)^2 [r_i + 2 lam(1-lam) c_i]`. The h_i S part gives `(k_i/2) G_i(s)^2 S`, with
`S = sum_j k_j (r_j + lam(1-lam) c_j) + s_lam`. Summed over i, the latter is `Gamma(s) S / 2`.
(The original proof then substituted `r_i = c_i (y_i - lam)^2`, which is valid only for Delta_i != 0;
for Delta_i = 0 it silently set `r_i = h_i x_i^2` to 0. That is the gap the review found.) For beta = 0, T1 Thm 1(d) gives
`G = h eta_s prod (1 - eta_t h)`. QED

**Corollary H3.** `lam(1 - lam) = 1/4 - (lam - 1/2)^2`. Substitute into mix and cross. The
weights W(s) and W(s) + Gamma(s) C do not depend on lam: G is schedule-free in model M (T1(a)).
Subtract: the constant 1/2 contributes 1/4 at every s. Reversal maps (lam_s - 1/2)^2 to itself for the
ramp, since `lam_{R-1-s} - 1/2 = -(lam_s - 1/2)`. Bound:
`(lam_s - 1/2)^2 <= delta^2 = 4 delta^2 x (1/4)`, and the constant's weight is
`(mix + cross)(1/2) = 1/2 sum (...) x 1/4`. QED

**Proposition H4.** From Lemma H0 at lam = 1 and lam = 1/2:
`b N(1) = Sigma_o`, and `b N(1/2) = (Sigma_o + Sigma_n)/2 + delta delta^T/4`. Subtract.

In M under (Gauss), the diagonal of `Sigma_o - Sigma_n` is
`h_i^2 Delta_i^2 ((y_i - 1)^2 - y_i^2) + h_i (sum_j k_j c_j ((y_j - 1)^2 - y_j^2) + sigma_o^2 - sigma_n^2)`.
Use `(y - 1)^2 - y^2 = 1 - 2y` and subtract h_i^2 Delta_i^2/4. With one direction:
`h^2 Delta^2 [(1 - 2y)/2 - 1/4 + (1 - 2y)/2] = h^2 Delta^2 (3/4 - 2y)`. QED

**Proposition H5(a).** Fix s and the other lam_t. Let n_o ~ Bin(b, lam_s) be the old count at step s and
r = n_o/b.

*Value function.* Define `V_t(z) = E[F | z_t = z]` for the Markov chain after step s. **Claim: V_t is a
quadratic function of z with PSD Hessian.** This holds at t = R (F is convex quadratic). Assume it at
t+1. Then
`V_t(z) = V_{t+1}(A_t z + c_t) + 1/2 tr(nabla^2 V_{t+1} B_t Ncond_t(theta) B_t^T)`.
The first term is a convex quadratic composed with an affine map. The second is a convex quadratic in
theta: with M = B^T nabla^2 V B PSD, `tr(M Cov(xi | theta))` is a variance (over the sampled example)
of `M^{1/2} g(theta; sample)`. Each g is affine in theta, so this is an expectation of squared norms
of affine functions, centred at an affine function, hence a convex quadratic. A reset is an affine
substitution.

*Step s, conditional on (Z_s = z, n_o).* The post-step mean is `A(r) z + c(r)`, affine in r
(K = H_n + r D, f = f_n + r e). The conditional noise covariance is
`[r Sigma_o(theta) + (1 - r) Sigma_n(theta)]/b`, linear in r: given the count, only within-component
sampling remains. So `E[F | z, n_o] = alpha(z) + beta(z) r + gamma(z) r^2`, with
`gamma(z) = 1/2 u^T nabla^2 V_{s+1} u >= 0` and `u = d/dr [A(r) z + c(r)] = +B_s delta(theta)`
(theta-row `-eta_s delta`, v-row `+delta`; the sign was misprinted as minus before review and is
irrelevant since u enters quadratically).

*Average over n_o.* `E r = lam_s` and `E r^2 = lam_s^2 + lam_s(1 - lam_s)/b`. The law of Z_s does not
involve lam_s. So `E[F] = const + (E beta + E gamma / b) lam_s + (1 - 1/b) E[gamma] lam_s^2`. Set
`Gamma_s = E[gamma(Z_s)]`. At b = 1 the quadratic coefficient vanishes.

*Model M bound.* delta = -H Delta is constant, so gamma is deterministic. From the recursion,
`nabla^2 V_t = A^T nabla^2 V_{t+1} A + (PSD) >= A^T nabla^2 V_{t+1} A`. By induction it is at least
the deterministic `Phi^T diag(Q, 0) Phi`. Hence
`2 gamma >= (B delta)^T Phi^T diag(Q,0) Phi (B delta) = d^2 F_det / dlam_s^2 = sum_i c_i G_i(s)^2`
(T1 Thm 1(b)). QED

(b) is an exhibited example. The function is an exact quadratic in lam: in model M, y is affine in lam
and V_1 is a quadratic polynomial of (y, lam). The Hessian is computed by second differences with step
0.1, which are exact up to roundoff. The negative eigenvalue (-1.05e-5) is 1e10 times the roundoff
level. It arises because `M = sum c_i G_i G_i^T` has rank 1 here, while `-(1/b) diag(W)` from the mixture
term is full rank. Along M's null space, only the (PSD) tracking part can compensate, and here it does
not.

**Theorem H6.** Each V_k is continuous (a polynomial in lam: finite compositions of affine maps and
products), so `K_j := sup_Lambda V_j < infinity`. Let `V(lam; b) = sum_k V_k b^{-k}`. For b >= 2,
`0 <= V <= K'/b` and `|V - V_1/b| <= K''/b^2`, with K' and K'' finite constants (sum of K_j times
geometric weights).

Take lam* in S*. Optimality of lam_b gives `F_det(lam_b) - F* <= V(lam*) - V(lam_b) <= K'/b`. Every
limit point lam_inf therefore has F_det(lam_inf) = F* (continuity), so lam_inf is in S*.

Since F_det(lam_b) >= F*, also V(lam_b) <= V(lam*). So `V_1(lam_b)/b <= V_1(lam*)/b + 2K''/b^2`, i.e.
`V_1(lam_b) <= V_1(lam*) + 2K''/b`. Pass to the limit along the subsequence:
V_1(lam_inf) <= V_1(lam*) for every lam* in S*. QED

**Proposition H7** is numerical: `h_check.py` section (9), V_1 by `b (E[F] - F_det)` at b = 1e7.

**E2-1, E2-2.** By H1(a), the deterministic part of `E(const) - E(ramp)` is the same at b = 200 and
1600, so pure (A) gives rho = 1. By H1(c), a pure noise advantage B(b) satisfies
`B(1600)/B(200) = (V_1/1600 + O(1600^-2)) / (V_1/200 + O(200^-2)) -> 1/8` when the higher V_k are small
relative to V_1 b^{-1}. "Far from the noise-stability edge" means exactly that. Computed values are in
section 5.

## 4. Numerical check

Command, from `theory/`: `python3 pillars/H/checks/h_check.py`, about 40 s, seed 20261118.
It ends with `ALL PASS`. Key output:

| check | result |
|---|---|
| (0) H0 diagonal vs `model2.grad_noise_cov`, 6 random rotated cases with label noise and non-diagonal C | rel 1.0e-15 |
| (1) eigenbasis moment recursion (`h_lib.moments`) vs `model2.moments` (full d x d), beta 0.9 / 0.5 / 0, b = 1 to 32 | rel 1.1e-12 |
| (2) H1(b) identity in M2: three non-commuting two-task cases (\|\|[H_o,H_n]\|\|_F up to 0.82, label noise), a 3-task stream with velocity reset | rel 2.9e-15 |
| (3) H1(c): `F_det + sum_{k<=40} V_k b^-k` vs exact, at b = 2, 10, 200 | rel 1.6e-16 |
| (3) all V_k >= 0; V_1 kernel form (H2, through `model.G`) vs series | min V_k > 0; rel 1.5e-15 |
| (3) b = infinity: E[F] = F_det | exact |
| (3) remainder: `b^2 \|E[F] - F_det - V_1/b\| / V_2` at b = 1e2, 1e3, 1e4 | 1.0101, 1.0010, 1.0001 (-> 1) |
| (3) M2 non-commuting leading order: relative error at b = 1e3, 1e4, 1e5 | 1.0e-3, 1.0e-4, 1.0e-5 |
| (4) literal-minibatch MC, 40000 paths, lr 0.1 (MODEL2.md caveat): ramp b = 4, constant b = 2, random b = 8 | max \|z\| 1.61, 0.90, 1.96 over E[F] and 3 variances; kurtosis <= 3.6 |
| (5) H3 identities, MNIST and CIFAR settings with a bulk: mix and cross differences, reversal symmetry | rel <= 1.0e-15 |
| (5) tracking part (breaks the symmetry) | MNIST: ramp 3.582e-3, reversed 3.582e-3, constant 1e-11 |
| (6) H5(a), model M: third difference in lam_s / E[F]; b = 1 second difference / E[F]; slack of the bound at b = 2, 5, 50 | 1.9e-15; 7.8e-15; >= 4.9e-10 relative (>= 0) |
| (6) H5(a), M2 non-commuting: third difference; b = 1 second difference; min second difference at b = 2, 7 | 2.9e-15; 2.5e-13; > 0 |
| (6) H5(b) joint Hessian | min eigenvalue -1.05e-5, max 4.17e-2 |
| (7) H6, R = 12, one direction (S* is a polytope): b (E[F] - F*) minimized by multistart SLSQP at b = 1e2 to 1e5 | max \|lam_b - argmin_{S*} V_1\| = 1.0e-2, 1.0e-3, 1.0e-4, 9.2e-6 (rate 1/b) |
| (8) H4 identity, 5 random non-commuting states | rel 4.1e-16 |
| (8) one direction, y = 0, .25, .5, .75, 1 | lam = 1 noisier at y = 0 and .25 only (threshold 3/8) |
| (9) H7: (rev - ramp)/const of V_1 | D = 0: +3.9e-5; old-specific block: +0.43; Wen-like blocks: +0.12 |

Repairs (`python3 pillars/H/checks/h_repair.py`, about 10 min (R8 dominates), ends with `ALL PASS`):

| check | result |
|---|---|
| (R1) repaired H2 (raw units) vs exact first-order recursion, reviewer's case (R = 300, cosine 0.05 -> 1e-4, h = (0.4, 0.02), Delta = (1, 0), bulk x_0 = 1) | rel 8.6e-16; the original y-unit form is off by 1.14e-2 (1.743e-3 vs 1.763e-3); with x_bulk,0 = 0 both agree to 5e-16 |
| (R1) same, 5 random cases (3 conflict + 3 off-optimum bulk directions, multiplicities up to 200, label noise, random lam) | rel 1.9e-15 |
| (R2) full lam(1-lam) constant `1/2 sum (2W + Gamma C)(lam - 1/2)^2`, MNIST and CIFAR with a bulk | rel 7.2e-16, 6.2e-16 |
| (R2) label(rev) - label(ramp) closed form, sigma_o^2 = 1, sigma_n^2 = 0 | rel <= 6.6e-16; value -3.16e-2 (MNIST), -3.95e-2 (CIFAR); one direction R = 300: +3.02e-3 (ramp - rev) |
| (R3) H4 one-direction formula with label noise, 2000 random (h, Delta, y, sigma_o^2, sigma_n^2) | rel 1.7e-14; reviewer's case +0.4500 |
| (R4) H7 sign: old-specific block only vs new-specific block only | +0.428 vs -0.313 (opposite signs) |
| (R5) Reading 4 counterexample, MNIST harness, single boundary w = 1/2, kappa = 1 (c = 1), bulk N_b = 1e5 at kappa_b = 2 | rho = 9.69 (iid and stratified); also 1.46 (kappa 0.5, kappa_b 5, N_b 3e4) and 1.78 (kappa 3, kappa_b 1, N_b 1e5); without bulk B(200) = -6e-8 < 0, rho = 1.0000 |
| (R6) E2 table (i) under iid and stratified sampling | stratified f is 0.6-0.97 x the iid f; rho >= 0.9985 under both |
| (R7) old table (ii) "N_b*": rho and A + B(200) at 0.97, 1, 1.03 x N_b*, 4 cells | A + B(200) changes sign in all 4: N_b* was the pole of rho, not a crossing |
| (R8) bulk scan up to the pole, 18 cells x 2 settings, bisection for rho = 0.5 | 10 genuine crossings (kappa_b = 10); noise / F_det there 1.47 to 2.03 (>= 0.5 in all) |

**Counterexample attempts near the hypotheses' boundaries.**
- b = 1 (where the per-coordinate curvature factor 1 - 1/b vanishes): E[F] is exactly affine in lam_s,
  in M and in M2, as proved. It is not concave.
- Non-commuting H_o, H_n, a buffer-free stream with resets, and label noise: the H1 identities hold to
  roundoff.
- Joint convexity, a natural conjecture: false (H5(b)).
- lam outside [0, 1]: the formulas of H0 to H2 are polynomials and hold. `model2.grad_noise_cov` drops
  components with probability <= 0, so model2 is not polynomial outside [0, 1]. The first attempt at the
  M2 cubic test used lam up to 1.4 and "failed" for this reason. The check now stays inside [0, 1]. This
  is a limitation of model2.py worth recording, not a counterexample.
- Near the noise-stability edge, the series in 1/b is still exact (a polynomial of degree <= R), but its
  coefficients grow fast. That is the regime of E2-4, where rho_B departs from 1/8.

## 5. Predictions for E2 (decision rule of REGISTRATION-equivalence.md sec. E2.4)

Command: `python3 pillars/H/checks/h_e2.py` (about 5 s; the bulk scan of table (ii) is `h_repair.py` (R8)). **Nothing is fitted to data.**

Assumed and disclosed:
- the harness lr schedules;
- (Start) and (Agg) as in E1;
- the six E1 spectra, copied verbatim from `checks/equiv_design.py`;
- (Gauss), no label noise;
- tables (i)-(iv) below use **iid** mixture sampling (`h_lib.moments`, mix part included). sr_train's
  `linear`/`fixed` kinds fix the old count per batch. That is **stratified** sampling, which removes the
  mixture term (MODEL2.md). Table (i) is also given under stratified sampling (`h_repair.py` (R6), with
  the old count lam*b treated as exact): the noise share f drops to 0.6-0.97 of its iid value, and every
  rho stays >= 0.9985. The reviewer finds the stratified B is 0.35-0.63 of the iid B in no-bulk cells at
  kappa 5-50, so f depends on the scheme at factor-2 level; the rho conclusion does not;
- a bulk of N_b zero-gap directions at curvature kappa_b. This is **not identified by model M** and is
  scanned.

Statistic: rho = (A + B(1600)) / (A + B(200)) in loss units, read as E2's accuracy ratio under (L).

**(i) Only the conflict directions carry noise (no bulk).**

Rotated-MNIST (R = 1200, cosine 0.01 -> 1e-4). A and B are summed over the 4 boundaries of (Agg). A > 0
and B > 0 both mean the ramp is better.

| spectrum | A (persistence) | B(200) (noise) | f(200) | rho_B | rho | noise / F_det (ramp, b = 200) |
|---|---|---|---|---|---|---|
| single kappa = 50 | 6.265e-2 | 1.557e-6 | 2.5e-5 | 0.1250 | 0.99998 | 3.6e-5 |
| single kappa = 100 | 6.408e-2 | 2.968e-6 | 4.6e-5 | 0.1250 | 0.99996 | 4.2e-5 |
| single kappa = 146 | 6.301e-2 | 3.963e-6 | 6.3e-5 | 0.1250 | 0.99994 | 4.6e-5 |
| log-uniform [20, 400], equal c | 5.355e-1 | 9.880e-5 | 1.8e-4 | 0.1250 | 0.99984 | 1.6e-4 |
| log-uniform [2, 2000], c ~ kappa^-1/2 | 3.334e-2 | 4.572e-5 | 1.4e-3 | 0.1249 | 0.99880 | 2.3e-4 |
| two directions (12, 300), c = (1, 3) | 2.047e-1 | 2.036e-5 | 1.0e-4 | 0.1250 | 0.99991 | 5.7e-5 |

CIFAR setting (R = 1000, cosine 0.1 -> 1e-4): the same pattern. f(200) is 2.9e-5 to 1.7e-3,
rho is 0.99852 to 0.99997, and rho_B is 0.1249 to 0.1250.

**(ii) With a bulk (repaired after review).** The earlier table (ii) was a verbatim copy of table (i),
and the bisection in the earlier `h_e2.py` that produced the quoted "N_b*" bracketed the **pole** of rho
(A + B(200) = 0, where rho jumps from +inf to -inf), not a rho = 0.5 crossing (`h_repair.py` (R7): at
0.97, 1, 1.03 x N_b*, A + B(200) changes sign in all 4 cells tested). Those numbers are withdrawn. The
replacement (`h_repair.py` (R8)) scans N_b on a log grid from 1 to 2e5 **up to the pole** (A + B(200) > 0)
and bisects for a genuine crossing N_x where rho = 0.5. Beyond the pole the constant beats the ramp at
b = 200, so E2's ratio no longer measures a ramp advantage and is not used.

Rotated-MNIST (R = 1200, cosine 0.01 -> 1e-4), (Agg), iid sampling:

| spectrum | kappa_b | min rho before pole | pole N_b | N_x (rho = 0.5) | rho_B at N_x | noise / F_det (ramp, b = 200) | amplification | loss cut 200 -> 1600 |
|---|---|---|---|---|---|---|---|---|
| single kappa = 50 | 10 | 0.119 | 9.8e4 | 5.57e4 | 0.0100 | 1.97 | 5.0 | 65% |
| single kappa = 100 | 10 | 0.002 | 1.5e5 | 5.33e4 | 0.0103 | 1.58 | 4.2 | 59% |
| single kappa = 146 | 10 | 0.0001 | 1.8e5 | 5.25e4 | 0.0105 | 1.47 | 4.0 | 58% |
| log-uniform [20, 400] | 10 | 0.032 | 1.2e5 | 5.41e4 | 0.0101 | 1.71 | 4.5 | 61% |
| log-uniform [2, 2000] | 10 | 0.767 | 4.8e4 | none | | | | |
| two directions (12, 300) | 10 | 0.033 | 1.2e5 | 5.36e4 | 0.0099 | 1.63 | 4.4 | 60% |
| any of the six | 100 | 0.72 to 0.92 | 7.0e3 to 7.7e3 | none | | | | |
| any of the six | 1000 | 0.90 to 0.97 | 6.7e2 to 8.2e2 | none | | | | |

CIFAR setting (R = 1000, cosine 0.1 -> 1e-4): the same pattern. Crossings in the same 5 cells (kappa_b =
10, all spectra except log-uniform [2, 2000]) at N_x = 4.4e4 to 4.7e4, with rho_B 0.009 to 0.010, noise /
F_det 1.54 to 2.03, amplification 4.0 to 5.0, loss cut 59% to 65%. No crossing in the other 13 cells
(min rho before the pole 0.70 to 0.97).

**(iii) What the noise part of the ramp advantage is made of** (`h_e2.py` (iii); log-uniform [20, 400],
bulk kappa_b = 100, N_b = 1000, leading order, per boundary sum, in units of 1/b):

| part | MNIST: const - ramp | MNIST: const - reversed | CIFAR: const - ramp | CIFAR: const - reversed |
|---|---|---|---|---|
| mix | +5.090e-4 | +5.090e-4 | +5.971e-4 | +5.971e-4 |
| cross | +4.687e-1 | +4.687e-1 | +5.489e-1 | +5.489e-1 |
| track | -5.911e-2 | -5.911e-2 | -7.033e-2 | -7.034e-2 |

Mix and cross are identical for the ramp and the reversed ramp (H3). Here the tracking part favours the
constant and is about 13% of cross; ramp and reversed differ in it only in the 5th digit. (No label noise.)

**(iv) Window responses** (`h_e2.py` (iv); E2 optional; base 0.3, +0.3 in window 1, 9 or 11 of 12,
0-based; loss decrease vs fixed 0.3, so > 0 means the window helps; log-uniform [20, 400], bulk kappa_b =
100), Rotated-MNIST:

| N_b | window | det part | noise part, b = 200 | noise part, b = 1600 |
|---|---|---|---|---|
| 0 | 1 | +2.07e-4 | -8.7e-11 | -1.1e-11 |
| 0 | 9 | +9.45e-1 | -7.69e-5 | -9.60e-6 |
| 0 | 11 | +5.12e-1 | -3.57e-5 | -4.46e-6 |
| 1000 | 1 | +2.07e-4 | -1.0e-9 | -1.2e-10 |
| 1000 | 9 | +9.45e-1 | -1.15e-2 | -1.41e-3 |
| 1000 | 11 | +5.12e-1 | -1.34e-3 | -1.68e-4 |
| 10000 | 1 | +2.07e-4 | -3.3e4 (unstable) | -1.1e-9 |
| 10000 | 9 | +9.45e-1 | -1.40e-1 | -1.44e-2 |
| 10000 | 11 | +5.12e-1 | -1.31e-2 | -1.64e-3 |

CIFAR: the same signs in all 9 cells. N_b = 1e4 at kappa_b = 100 lies past the pole of table (ii) and the
b = 200 run is beyond its noise-stability edge (the window-1 entry diverges), so that row is not a
prediction.

### Reading for the decision rule

1. **Model M + noise, harness settings, no unidentified bulk: rho >= 0.9985 (MNIST 0.9988), i.e.
   FAVORS A, and Strong A.** With the MNIST-harness Delta_S = +0.316 pp (r_03e720cf64ee84bf, Rot-5 10%, used only as a
   scale, under (L)):
   - E[T] = (rho - 0.5) Delta_S = +0.158 pp, the registration's own (A) planning value;
   - |Delta_L - Delta_S| <= 0.002 x 0.316 < 0.001 pp.
2. **Pure (B):** rho_B = 0.1250 in table (i), matching the registration's 1/8. A mixture with
   noise share f gives `rho = 1 - 7f/8` to leading order, which is the registration's `(1-f) + f/8`.
   **This formula holds only away from the stability edge.**
3. **FAVORS B (rho < 0.5) is reachable in model M only through a large, low-curvature bulk** (repaired
   table (ii)). Of 18 cells per setting, only the 5 with kappa_b = 10 (and not the log-uniform [2, 2000]
   spectrum) reach rho = 0.5 before the pole, at N_x = 4.4e4 to 5.6e4 bulk directions. At that point:
   - rho_B is about 0.01, not 1/8 (the higher V_k matter);
   - feedback amplification 4.0 to 5.0 (exact noise / (V_1/b));
   - the b = 200 noise excess is 1.5 to 2.0 x F_det;
   - going from b = 200 to b = 1600 at fixed R cuts the final combined loss by 58% to 65%.
   With kappa_b = 100 or 1000 the bulk drives A + B(200) through zero (the constant wins at b = 200)
   before rho reaches 0.5. So in this model FAVORS B comes with a large large-batch gain in overall loss.
   E2's confound proxies (newest-task accuracy, mean old-task accuracy, forgetting, per batch) can check
   this. If they show only a small large-batch gain together with FAVORS B, model M + noise does not
   explain the result. Caveat: at a 58-65% loss change the operating point moves, so reading rho as an
   accuracy ratio needs a common local slope (L) across b = 200 and 1600; this is an extra assumption here.
4. **Sign structure (repaired).** H3 proves that the lam(1-lam) parts (mix + cross) favour the ramp; it
   does not sign the tracking part. Without a bulk, B(200) > 0 and rho < 1 in every E1 cell (table (i)).
   But rho > 1 **is possible inside model M + noise** (`h_repair.py` (R5), no label noise, MNIST harness,
   one boundary w = 1/2): a slow conflict direction (kappa = 1) plus a bulk of 1e5 directions at
   kappa_b = 2 gives rho = 9.69 (iid and stratified); kappa 0.5 with 3e4 at kappa_b 5 gives 1.46; kappa 3
   with 1e5 at kappa_b 1 gives 1.78. Even without a bulk, kappa = 1 gives B(200) < 0 (rho = 1.00000).
   The mechanism is the tracking part, weighted by Gamma(s), which scales with the bulk and favours the
   constant for slow conflict directions. So **rho > 1 does not contradict model M + noise**; it requires
   B(200) < 0, i.e. slow conflict directions plus a noise-carrying bulk (outside the E1 spectra), or a
   cause outside the model such as curvature change at large batch (E2 confound 2). (The earlier sentence
   "rho > 1.1 would contradict model M + noise" was false and is withdrawn.)
5. **Windows (iv), numerical:** in the computed cells (one spectrum, N_b = 0, 1e3 and 1e4, MNIST and
   CIFAR) the noise part of every window response at base 0.3 is negative (raising lam from 0.3 toward 0.6
   raises lam(1-lam)) and largest in magnitude in the late, high-kernel windows, and it is about 8 times
   smaller at b = 1600. So *in these cells* Mechanism B inside model M predicts window responses that are
   larger at b = 1600 than at b = 200. This is a numerical observation, not a theorem: the tracking part
   has no proved sign. If the late-window responses shrink at large batch, that is not M's noise in these
   cells; it could be the transport channel (H7, whose sign depends on which task's curvature replay
   adds, so it can go either way) or buffer saturation.

## 6. Comparison with data

No row of `records/results.tsv` varies the batch size at fixed R and lr. A search for "batch" finds only
unrelated ROUND1 summary and theory-attempt rows. So nothing in H can be compared with data yet. E2 is
the test. The only row used is r_03e720cf64ee84bf (Rot-5 10%, MNIST harness), and only to translate rho into
E2's T statistic. Sign convention: the row records `paired_delta = -0.316` (constant minus ramp, CI
[-0.397, -0.235], 5 seeds); this document uses Delta_S = +0.316 pp for ramp minus constant. No constant is fitted, on any number
of points. The E1 spectra were themselves chosen around a kappa calibrated on 12 points (argmax only;
PREDICTION.md). That calibration is inherited, not redone.

## 7. Literature delta

- **Wen et al. arXiv:2610.29348.**
  - They have the exact bias + variance terminal loss for SGD (App. J.1, Eq. 8), with the variance weight
    `eta_s^2 exp(-2 lambda int eta gamma)`. H2's beta = 0 weight `G^2/h^2 = eta_s^2 prod(1 - eta h)^2` is
    its discrete, per-direction form, and must be cited as such.
  - Their late pull comes from curvature added by the scarce data contracting earlier noise. That is
    one sign of our transport channel (H7), present only when D = H_o - H_n != 0: it holds when replay
    adds curvature (old-specific blocks). When the curvature is new-specific, the same channel favours
    early replay (H7, -0.31), so "noise favours late replay" is not a general consequence.
  - **New here:**
    - (i) the mixture term lam(1-lam) delta delta^T and the within-task mixed-loss term, so the noise
      *level* itself depends on the schedule. Their noise covariance is fixed (additive Sigma);
    - (ii) H3: under a shared Hessian, the schedule-dependent noise is a distance-from-1/2 (Jensen)
      effect, symmetric under reversal, so noise alone does not produce late placement there;
    - (iii) H4: the mixture term favours lam -> 1;
    - (iv) exact multiplicative-noise feedback as a nonnegative polynomial in 1/b (H1(c)), with momentum,
      non-commuting Hessians, and a two-task retention objective;
    - (v) E2's rho predictions (tables (i)-(ii), table (ii) regenerated after review), including the
      departure of rho_B from 1/8 for large bulks (about 0.01 at the rho = 0.5 crossings),
      and the possibility of rho > 1 inside the model (Reading 4).
  - The arXiv identifiers and equation/appendix pointers for Wen, Bergsma and Zhu were not verifiable
    offline by the reviewer; they are to be rechecked before citation.
- **Bergsma et al. arXiv:2509.25380.** They have the coefficient `eta_s h prod(1 - eta h)` (App. J.3),
  which is the kernel G that H2 squares. They do not have a noise decomposition for data placement.
- **Hara et al. 2019 (SGD-influence).** Unrolled per-step influence through prod(I - eta H) is theirs.
  H1(b)'s transported Pbar is the second-moment analogue for injected noise, a standard Lyapunov sum
  (to cite as standard, not claim). New: its use for replay schedules and the PSD-order expansion.
- **Zhu et al. arXiv:2605.25698.** Their model is noise-driven data placement under a budget, with a
  bang-bang threshold on a kernel score, in which label noise depends on data quality. Our label-noise
  part (`Gamma(s) s_lam`) is linear in lam, so it is their mechanism in our notation, and their threshold
  structure applies to it. (This mapping is asserted, not derived here.) New here: the mixture and cross parts are *concave* in lam (Jensen), which
  makes even the per-step problem's curvature `(1 - 1/b)`-scaled (H5) and the joint problem non-convex.
  Also new: the selection theorem H6 tying noise to T3's non-unique optima.
- **Mori et al. arXiv:2409.18061.** Their ODE limit is online SGD in the high-dimensional limit, where
  minibatch noise enters through the order parameters. Their focus-then-revision protocol is
  deterministic in that limit. Nothing in H overlaps beyond the qualitative "replay late".

## 8. Limitations

- **(Gauss) and iid mixture sampling.** sr_train uses fixed old counts per batch (stratified), which
  removes the mix part (MODEL2.md). Cross and track remain, and so do the qualitative conclusions:
  cross has the same lam(1-lam) structure (H3). Cross-entropy and non-Gaussian fourth moments change
  the within-task covariance.
- **The bulk is the crux of any quantitative noise prediction.** Its size and curvature are not
  identified by model M or by any existing row. E2-4 is a scan, not a prediction. A model with a power-law
  spectrum (as in Li et al. 2025 FSL, Wen et al. Assumption I.1) would replace the scan, at the price of
  two exponents.
- **Prop H7 has no general theorem and no sign.** It is a few block examples of both signs. The sign
  of the transport channel depends on which task's curvature replay adds.
- **The tracking part of H2 has no proved sign or size.** Without a bulk it is numerically small and
  favours the constant; with a noise-carrying bulk it can dominate the noise advantage and reverse it
  (Reading 4).
- **Same lr and R across batch sizes**, as in E2. The model has no curvature change with batch size
  (E2 confound 2) and no buffer reuse (confound 1).
- **Prop H4 is local** (a fixed state). It answers whether the mixture term could penalise lam near 1,
  not whether lam near 1 is harmful. The deterministic saturation found by `spread_check.py` is a
  separate (A)-type or M2 effect, not treated here.

## 9. Adversarial review and repairs

Review: `pillars/H/REVIEW.md` (independent implementation `attack.py`). Each finding and what was done.
Repairs are checked by `checks/h_repair.py` (R1)-(R8), which ends with `ALL PASS`; `h_check.py` and
`h_e2.py` were re-run after the repairs.

| finding | review verdict | action | final label |
|---|---|---|---|
| Lemma H0 | holds | none | PROVED (model M + N2) |
| Thm H1 (a)(b)(c) | holds | none | PROVED (M2) |
| Thm H2: y-unit form drops `h_j x_j^2` for bulk (Delta_j = 0) directions off their optimum; 1.1% error in the reviewer's case | gap | **Statement and proof repaired**: written with raw residuals `r_i = h_i (x_is - lam_s Delta_i)^2`; the y-unit form is the special case x_bulk ≡ 0. (R1): repaired formula = exact V_1 to 8.6e-16 in the reviewer's case (old form off by 1.14e-2) and 1.9e-15 in 5 random cases with off-optimum bulks, multiplicities and label noise | PROVED (model M + N2, Gauss) |
| Cor H3: table constant was the mix part only; "only tracking separates ramp and reversed" false with sigma_o^2 != sigma_n^2; "tracking small, favours constant" not proved | label overclaims | Constant corrected to `1/(2b) sum (2W + Gamma C)(lam - 1/2)^2` (R2, rel 7e-16); label-part separation added with its closed form `1/2 (sigma_o^2 - sigma_n^2) sum Gamma (lam - lam')` (R2, +3.02e-3 in the reviewer's instance); tracking statement moved out of the result and marked numerical (it fails with a bulk, Reading 4) | PROVED (identities at leading order in 1/b); tracking part: no claim |
| Prop H4: "lam = 1 noisier only when new-biased" false with label noise | label overclaims | Threshold generalised to `y < 3/8 + (sigma_o^2 - sigma_n^2)/(4c)` (one direction), proved and checked on 2000 random cases (R3, rel 1.7e-14; reviewer's case +0.4500); "y < 3/8" stated only for equal label noise | PROVED (identity in M2; threshold in M, one direction) |
| Prop H5(a): sign slip u = -B delta | holds | corrected to `u = +B_s delta` | PROVED (M2) |
| Prop H5(b): parameters under-specified | holds | c = h Delta^2 = 1 and cosine t/(R-1) stated; reviewer's Delta = 1 values added | PROVED BY EXPLICIT EXAMPLE (numerical) |
| Thm H6 | holds | none | PROVED (M2) |
| Prop H7: sign not general; "noise rewards late replay" used downstream | label overclaims | No sign claimed; both signs exhibited (R4: old-specific +0.428, new-specific -0.313); Reading 5 and the literature delta rewritten so the transport channel can favour early or late replay | NUMERICAL ILLUSTRATION |
| E2-1 | holds | none | PROVED (H1(a)) |
| E2-2 | holds (as a limit) | none | PROVED as b -> infinity (H1(c)); 0.1249-0.1250 numerical |
| E2-3: sampling scheme ambiguous; noise-in-conflict-only is not a physical limit | gap | Table (i) given under iid **and** stratified sampling (R6: stratified f is 0.6-0.97 x iid f; rho >= 0.9985 under both); the no-bulk case is labelled a lower bound on the noise share; the inherited 12-point kappa calibration is in the label | NUMERICAL PREDICTION under stated assumptions |
| E2-4 and Reading 3: tables (ii)-(iv) were copies of table (i); quoted numbers unsupported | gap, serious | Tables (ii)-(iv) regenerated. While regenerating, a second defect was found: the old bisection in `h_e2.py` returned the **pole** of rho (A + B(200) = 0), not a rho = 0.5 crossing (R7, all 4 tested cells), so the old N_b* = 5e2-6e4, amplification 2.9-87, rho_B in [-0.08, 0.01] and 11-90% loss cut are **withdrawn**. New table (ii) from a pre-pole scan (R8): crossings in 5 of 18 cells per setting at N_x = 4.4e4-5.6e4 with rho_B ~ 0.01, amplification 4.0-5.0, noise 1.5-2.0 x F_det, loss cut 58-65%. Slope assumption (L) stated | NUMERICAL, CONDITIONAL on the scanned bulk |
| Reading 4: "rho > 1.1 would contradict model M + noise" | false | **Withdrawn.** Counterexample reproduced (R5: rho = 9.69, 1.46, 1.78; iid and stratified). Replaced by: rho > 1 requires B(200) < 0, which model M produces with slow conflict directions plus a noise-carrying bulk | replaced statement NUMERICAL |
| Reading 5: rests on missing table (iv); H7 contrast mis-signed | unsupported | Table (iv) regenerated (MNIST and CIFAR, N_b = 0, 1e3, 1e4): all noise parts negative and about 8x smaller at b = 1600, in the computed cells only; H7 contrast made sign-neutral; the N_b = 1e4 row flagged as past the stability edge | NUMERICAL (computed cells only) |
| Answer to (3): cited H4 (fixed state) | label overclaims | Now cites H2/H3: the mix + cross weights `2W + Gamma C >= 0` make the lam(1-lam) parts largest at 1/2; says nothing about tracking and label parts | PROVED for the mix + cross parts in model M |
| Data comparison: sign convention | holds | sign flip stated (row records -0.316, constant minus ramp) | unchanged |
| Literature delta | label overclaims in part | Wen et al.'s late pull limited to the old-specific (curvature-adding) sign of H7; Zhu mapping marked "asserted, not derived"; arXiv identifiers and pointers flagged as unverified offline; item (v) updated to the regenerated tables | unchanged structure, claims narrowed |

### Lean candidates

Good candidates are the results that survived review and are finite algebra, finite sums, or
inequalities, with no limits and no numerics:
- **H0 mixture identity**: `lam (x - D)^2 + (1 - lam) x^2 = (x - lam D)^2 + lam(1 - lam) D^2`, and the
  total-covariance form `lam Sigma_o + (1-lam) Sigma_n + lam(1-lam) delta delta^T` for a two-point mixture
  (finite algebra over a Bernoulli label).
- **H3 identities and bound**: `lam(1 - lam) = 1/4 - (lam - 1/2)^2`; for nonnegative weights a_s,
  `sum a_s/4 - sum a_s lam_s(1-lam_s) = sum a_s (lam_s - 1/2)^2 >= 0`; reversal invariance for
  `lam'_s = 1 - lam_s`; the bound `<= 4 delta^2 sum a_s/4` when `|lam_s - 1/2| <= delta`; the label-part
  difference `1/2 (s_o - s_n) sum Gamma_s (lam_s - lam'_s)`.
- **H4**: the matrix identity `N(1) - N(1/2) = (Sigma_o - Sigma_n)/2 - delta delta^T/4` and the
  one-direction threshold `h c (3/4 - 2y) + (h/2)(s_o - s_n) > 0 iff y < 3/8 + (s_o - s_n)/(4c)` (c > 0).
- **H5(a), core step**: for r = n/b with n ~ Bin(b, lam), `E r = lam`, `E r^2 = lam^2 + lam(1-lam)/b`, so
  `E[alpha + beta r + gamma r^2] = alpha + (beta + gamma/b) lam + (1 - 1/b) gamma lam^2` (finite sum).
- **H1(c), algebraic core** (harder, but finite): the order-by-order covariance recursion with a
  PSD-preserving linear map gives `Cov = sum_{k<=t} b^{-k} C^(k)` with each C^(k) PSD and `tr(Q C) >= 0`.
  Finite matrix algebra; needs Mathlib's PSD API.

Not Lean candidates: H1(a)(b) (conditional expectations; possible but measure-theoretic), H2 (finite but
tied to the T1 kernel and the Gaussian fourth-moment input), H6 (limits), E2-2 (limit), H5(b), H7 and
all of sec. 5 (numerical).
