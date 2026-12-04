# Pillar F: the newest-task cost of heavy late replay, and the finite buffer without EQ

Question (from `DIAGNOSIS-span.md`, miss (2) and S2). In the five-domain MNIST span rows, sustained heavy
late replay costs the newest task -1.5 to -13.9 pp, about equally at 2% and 10% buffers. Model M, with
slopes calibrated on the response curve, under-predicts this by about 4.5x (10x for lam = 1). Is there a
quadratic mechanism that produces it, and if not, which natural classes of quadratic models provably
cannot? Which of S2a (sustained level) and S2b (onset after an unreplayed prefix) does each mechanism
predict? What does the finite buffer contribute once EQ is dropped?

Scripts (run from `theory/`, seed 20261118):

| script | what | time |
|---|---|---|
| `python3 pillars/F/checks/f_check.py` | every formula in F1 to F5 to machine precision or Monte Carlo error, plus counterexample hunts at the hypothesis boundaries; ends `ALL PASS` | ~50 s |
| `python3 pillars/F/checks/f_lp.py` | F6/F7: the model-class feasibility LPs on the data, dual certificates, robustness, prediction ranges for proposal A, momentum ablation | ~15 s |
| `python3 pillars/F/checks/f_buffer.py` | candidate (4): the exact buffer formula F4 on the span schedules, averaged over Gaussian buffers | ~8 s |
| `python3 pillars/F/checks/f_repair.py` | repairs after the adversarial review (section 14): F1(f) identity, section-3 lr mass, the non-commuting S2b-sign counterexample, the wider F3-HB hunt, F6 per-buffer robustness, F4-num noise level; ends `REPAIR CHECKS PASS` | ~15 s |
| `pillars/F/checks/f_lib.py` | shared code: commuting two-curvature simulator, the span/late/window schedules (harness `src/schedulers/ramp.py`), loader for `records/results.tsv` | |

`model2.py` was present but is not imported; `f_lib.sim` is checked against `model.simulate` (r = 1, error 1.1e-16).

## Summary of results and labels

| id | result | label |
|---|---|---|
| F1 | Equilibrium level law for arbitrary (non-commuting) Hessians: a constant-replay block at level L has fixed point theta*(L) with newest loss (1/2) sum_j xi_j^2 phi(L; r_j)^2, phi(L; r) = L r/(1 - L + L r), r_j the generalized eigenvalues of (H_o, H_n). Old loss (1/2) sum_j xi_j^2 r_j (1 - phi_j)^2 | PROVED |
| F1(a-f) | phi is linear for r = 1 (model M), convex iff r < 1 (a cliff at L = 1), concave iff r > 1; r = 0 directions never move toward the old task; non-commuting "interference" adds nothing at equilibrium beyond the r_j; along the equilibrium path dL_old/dL_new = -r(1 - phi)/phi = -(1 - L)/L in every direction (Pareto stationarity: the exchange rate does **not** depend on r and does not single out r < 1 directions) | PROVED ((f) relabelled after review: the earlier r-specific reading was false) |
| F2 | Newest loss as an exact function of the late block's level q and length: y_R = phi(q) + (y_tau - phi(q)) prod_{t >= tau}(1 - eta_t h_n(1 - q + q r)) (GD, commuting); under heavy ball the prefix enters only through the homogeneous q-block propagator (any beta) | PROVED |
| F3 | No S2b sign in commuting GD quadratics: if eta_t max(h_o, h_n) <= 1 and y_0 in [0, 1], then y_R is coordinatewise nondecreasing in the schedule, so lowering replay anywhere (e.g. a zero prefix with the same tail) never raises the newest loss of any direction | PROVED (each hypothesis is needed for the monotonicity of y_R: a negative derivative was found when it is dropped) |
| F3-HB | Same statement for heavy ball, beta = 0.9, harness lr: fixed tail 0.8 for 600 updates, prefix 0 vs 0.2. The largest wrong-sign (S2b) effect over 5 x 161 directions is 3.8e-6 of a direction's loss scale; typical right-sign effects are 0.08. A wider commuting HB hunt (tail level 0.5-1, tail length 100-900, prefix 0.05-0.4) reaches +1.2e-2 (q = 1, 100-update tail, p = 0.4, r = 3, kappa_n ~ 1100) | NUMERICAL (not a theorem; the 3.8e-6 is for one tail/prefix pair and is narrow: commuting heavy ball **can** give a small S2b sign elsewhere) |
| F4 | Finite buffer, isotropic T4 model, **any time-varying schedule, no EQ**: E[L_new \| mu] = (h0 d/2) sum_k [Y_k^2 + (nu/mu_k) Psi_k^2], E[L_old \| mu] - sigma^2/2 = (h0 d/2) sum_k [(1 - Y_k)^2 + (nu/mu_k) Psi_k^2], where Y_k, Psi_k are the commuting-model responses with r = mu_k | PROVED (generalizes T4 Theorem 1 from constant lam) |
| F4-num | In this buffer model the newest contrast of the late arms is buffer-independent (as the data are) only when m >> p, where it reduces to M; for m <= p/5 it changes 5-57x between m and 5m. The late/ramp newest ratio exceeds M's by at most ~16% on the scanned grid | NUMERICAL (p = 100, kappa0 in {30, 120}, sigma^2/(h0 d) in {0, 5}; the quoted m-sequence is the sigma^2/(h0 d) = 0 row, 12 buffers, Monte Carlo error ~1-3%) |
| F5 | Non-EQ replacement for T4 T3(b)/P5, constant lam, **w < 1** (Consistency fix (integration, 2026-11-18): hypothesis added; `F5c_exists_lamc` is false at w = 1, lean/README-PillarF.md): the complement summand is exactly (rho(h0(1 - lam)) - w)^2 (freezing). If (p - r) min_{lam <= lam_1}(rho - w)^2 exceeds an explicit bound on the span terms at the freezing level lam_c, every minimizer lies in (lam_1, 1]. At that optimum the newest task pays >= (h0 d/2)(p - r) w^2, decreasing in m | PROVED; the condition reproduces all six T4-REVIEW cases (4 near 1, 2 interior) |
| F6 | Exclusion: no commuting quadratic with r_j >= 1 in every direction (this includes model M with any spectrum), start between the optima, and a linear loss-to-accuracy map fits the newest data (10 span contrasts + 12 response-curve windows per buffer) within tolerance: t* = 3.28 (2%), 3.21 (10%), the smallest tolerance multiple any member can reach. Dropping the lam = 1 arm: per buffer 1.82 (2%) / 2.03 (10%), joint 2.33. Late arms + windows alone: per buffer 3.12 / 2.95, joint 3.28. Excludes commuting members only | COMPUTER-ASSISTED, floating point (LP with a floating-point dual certificate, A^T w >= 0 up to 9e-13 relative; not interval- or rationally verified), on the stated grid of kappa, r, y_0, conditional on (Lin) and the borrowed span tolerances. Continuum version: CONJECTURE WITH NUMERICAL SUPPORT (kappa refinement changes t* by < 0.01; r not refined) |
| F6' | Allowing r < 1 (old curvature below new) makes the class fit: t* = 0.76 (2%), 0.91 (10%). Necessary inside this class: atoms with 0 < r < 1 at kappa_n >= 30 (removing them: t* = 2.67 / 2.49); the particular r is not pinned down (removing r in [0.1, 0.5]: 0.86 / 1.02). With a free start outside [0, 1], r >= 1 also fits once the lam = 1 arm is removed | NUMERICAL (an existence statement; the fit has up to 21 free constants on 22 points, so it is not evidence for the mechanism by itself) |
| F7 | Predictions for proposal A (newest pp vs the 0.2-0.8 ramp) over **all** members of the fitting class: P2Q80 (= mm_up) [-2.6, -1.6]; P2Q80 - P2Q65 [-2.5, -1.1]; P0Q65 - P2Q65 [-0.4, +0.2]; fixed-tail T0Q80 - T2Q80 [+0.09, +0.86] (prefix 0 better; [+0.09, +0.88] if y_0 in [0, 1]). The (commuting) class predicts S2a and excludes S2b; non-commuting quadratics are not in the class and can give the S2b sign (row (5)) | NUMERICAL, under the transfer assumption five-domain -> Rot-5 |
| (3) | Momentum transient: contained exactly in the linear response; dropping momentum (GD at effective lr) changes the fitted model's span predictions by <= 0.26 pp | PROVED (containment) + NUMERICAL (size) |
| S2b-NC | **Non-commuting** fixed-Hessian quadratics **can** produce the S2b sign. Explicit 2D instance at the harness setting (heavy ball 0.9, cosine, R = 1200, T0Q80 vs T2Q80, theta_0 = a): newest loss 0.1334 vs 0.0885, i.e. the zero prefix is worse by 0.47 of L_new(a). In 1500 random 2D pairs the sign appears in 22% above 1e-3 and 4% above 0.1 of L_new(a); the commuting control (angle 0) stays below 7e-6. Under GD with F3's step condition it also appears (up to +0.23) | NUMERICAL (an explicit counterexample, reproducible from the printed instance; frequencies are for one sampling distribution) |
| (5) | What no **commuting** quadratic covered by F3 (GD, step condition, start in [0, 1]) can produce, and the commuting heavy-ball scan (F3-HB) did not produce at size: an S2b sign. What no fixed-Hessian quadratic can produce: a newest cost that depends on how badly the old task is fit at onset through the curvature (state-dependent r), saturating losses | discussion, not a result (corrected after review: the earlier "no quadratic" was false, see S2b-NC) |

The main results are F6 (an impossibility for a natural commuting class), F1/F2 (the mechanism that escapes it),
F3 (S2b is impossible in commuting GD quadratics; it is possible in non-commuting ones, S2b-NC) and F7 (what
experiment A should see if the surviving commuting mechanism is right).

---

## 1. Models and assumptions

Every statement names the assumptions it uses.

- **(Q6) Quadratic tasks, general Hessians** (as T6/MODEL2). L_old(theta) = 1/2 (theta - a)^T H_o (theta - a),
  L_new(theta) = 1/2 (theta - b)^T H_n (theta - b), H_o >= 0, H_n > 0 symmetric. Delta = a - b.
- **(C) Commuting** (used only where stated). H_o and H_n are diagonal in a common basis. Per direction,
  h_n > 0, h_o = r h_n with **r >= 0 the curvature ratio**, y = (theta - b)_i/Delta_i (0 = new optimum,
  1 = old optimum).
- **(Mix)** Replacement replay, expected gradients: g_t = lam_t grad L_old + (1 - lam_t) grad L_new,
  lam_t in [0, 1].
- **(HB)** v_{t+1} = beta v_t + g_t, theta_{t+1} = theta_t - eta_t v_{t+1}; any eta_t > 0. **(GD0)** means
  beta = 0. Harness: beta = 0.9, cosine 0.01 -> 1e-4, R = 1200; kappa_n = h_n eta_0 R/(1 - beta).
- Under (C)+(Mix)+(HB), per direction (T6 normalized form), with h(x) := h_n(1 - x + x r):

      u_{t+1} = beta u_t + lam_t h_o (y_t - 1) + (1 - lam_t) h_n y_t = beta u_t + h(lam_t)(y_t - phi(lam_t; r)),
      y_{t+1} = y_t - eta_t u_{t+1},          phi(x; r) := x r/(1 - x + x r)   (h(x) > 0).

  The second form of u is the identity lam h_o(y - 1) + (1 - lam) h_n y = h(lam) y - lam h_o and
  lam h_o = h(lam) phi(lam). Newest loss of the direction: (1/2) h_n Delta_i^2 y_R^2; old: (1/2) r h_n Delta_i^2 (1 - y_R)^2.
  r = 1 is model M (MODEL.md) exactly.
- **(Start)** y_0 = 1 (the newest task starts at the old optimum, as in M) unless y_0 is stated.
- **(B)** Finite buffer, isotropic: T4's (L), (B), (E_B), theta_0 = a. Buffer spectrum mu_k of Ghat,
  nu = sigma^2/(h0 m d), d = |Delta|^2/p.
- **(Lin)** (data comparisons only). Each direction j contributes to the newest-task accuracy change
  -s_j x (change of its newest loss), s_j >= 0. This is the first-order map M and DIAGNOSIS-span use,
  applied per direction (it is more general than one slope on the total loss).
- **Schedules** (exactly the harness ones, `f_lib.py`): `ramp_E{E}_a{a}` = `src/schedulers/ramp.py`
  ramp_ratios(E, 1200, a); `late_E{E}_s{s}` = 0 for int(1200 s) updates, then E/(1 - s); response-curve
  windows = 0.3 + 0.3 in one of 12 windows; proposal-A arms `PpQq` = p for s R updates then q,
  s = (q - 0.5)/(q - p); `T0Q80`/`T2Q80` = 0 or 0.2 for 600 updates then 0.8 for 600.

The four late arms have post-split level L and length D: (0.667, 720), (0.8, 600), (0.833, 720), (1.0, 600).
The span ramps also end at 0.9-1.0 (ramp_E0.5_a1 is >= 0.65 for its last 420 updates) but cost only
-0.05 to -0.78 pp newest. Any mechanism has to separate "high level late in a ramp" from "high level
sustained from mid-task".

---

## 2. F1: the equilibrium level law (any Hessians)

**Theorem F1. PROVED.** Assume (Q6), (Mix), H_n > 0, L in [0, 1], and H_L := L H_o + (1 - L) H_n > 0
(automatic for L < 1; at L = 1 it needs H_o > 0). Let K = H_n^{-1/2} H_o H_n^{-1/2} = sum_j r_j f_j f_j^T
(r_j >= 0, f_j orthonormal) and xi = F^T H_n^{1/2} Delta. Then:

(i) The constant-L dynamics (any beta in [0, 1), any eta_t > 0) has the unique fixed point theta*(L) = H_L^{-1}(L H_o a + (1 - L) H_n b),
v = 0, and theta*(L) - b = L H_L^{-1} H_o Delta.
(ii) L_new(theta*(L)) = (1/2) sum_j xi_j^2 phi(L; r_j)^2 and L_old(theta*(L)) = (1/2) sum_j xi_j^2 r_j (1 - phi(L; r_j))^2.
(iii) The deviation theta_t - theta*(L) evolves by the homogeneous heavy-ball recursion with Hessian H_L.

*Proof.* (i) A fixed point of v' = beta v + g, theta' = theta - eta v' with eta > 0 has v' = 0 hence g = 0 and
v = beta v + 0 so v = 0 (beta < 1). g(theta) = L H_o(theta - a) + (1 - L) H_n(theta - b) = H_L theta - (L H_o a + (1 - L) H_n b),
zero iff theta = theta*(L). Subtract b: H_L(theta* - b) = L H_o a + (1 - L) H_n b - H_L b = L H_o (a - b).
(iii) g(theta) = H_L(theta - theta*), so (theta - theta*, v) satisfies the recursion with H_L and no forcing.
(ii) H_o = H_n^{1/2} K H_n^{1/2}, H_L = H_n^{1/2}((1 - L) I + L K) H_n^{1/2}. Hence
H_n^{1/2}(theta* - b) = L((1 - L) I + L K)^{-1} K zeta with zeta = H_n^{1/2} Delta, and
L_new = (1/2)|H_n^{1/2}(theta* - b)|^2. In the basis f_j the matrix is diagonal with entries
L r_j/(1 - L + L r_j) = phi(L; r_j); this gives the first formula (the coordinates of zeta are xi_j). For the old
loss, H_n^{1/2}(theta* - a) = (Phi - I) zeta with Phi = diag(phi_j), and L_old = (1/2)(theta* - a)^T H_n^{1/2} K H_n^{1/2}(theta* - a)
= (1/2) zeta^T (Phi - I) K (Phi - I) zeta = (1/2) sum_j xi_j^2 r_j (1 - phi_j)^2. QED

Check (`f_check.py` 1): 200 random pairs (d = 2..7, a quarter with a flat old direction), L in
{0, 0.3, 0.8, 0.95, 0.999, 1}: max relative error 2.8e-14; a 4000-step heavy-ball block converges to theta*(L).

**Corollaries. PROVED** (elementary from F1).
- (a) r = 1 (model M): phi = L, the newest loss at equilibrium is L^2 L_new(a). Linear target, no cliff.
- (b) d^2 phi/dL^2 = 2 r (1 - r)/(1 - L + L r)^3: convex iff r < 1, concave iff r > 1 (check: sign of second
  differences on 99 points for 9 values of r).
- (c) Cliff. phi(1; r) = 1 for every r > 0. For r < 1, phi(L; r) <= L r/(1 - L): the direction stays near the
  new optimum until L approaches 1, then jumps. phi(1)^2/phi(L)^2 = ((1 - L + L r)/(L r))^2: at L = 0.833 it is
  1.44 (r = 1), 2.78 (r = 0.3), 4.01 (r = 0.2), 9.03 (r = 0.1).
- (d) r = 0 (old task flat): phi = 0 for L < 1, and at L = 1 the direction is not driven (h(1) = 0). Replay there
  only slows new learning ("starvation", DIAGNOSIS (b2)); it never pulls toward the old task.
- (e) Non-commuting "interference" (candidate 2) adds nothing at equilibrium: whatever the angles between
  the eigenbases, the equilibrium newest and old losses are those of a commuting model with ratios r_j and
  gaps xi_j. The "negative cross term" of old gradients acting on new directions is exactly what makes some
  generalized eigenvalue r_j < 1 or > 1. Out of equilibrium the non-commuting transient is governed by H_L (iii).
- (f) Trade-off along the equilibrium path: dL_old/dL_new = -r_j (1 - phi_j)/phi_j per direction (check:
  error 1.8e-9). Since phi = Lr/(1 - L + Lr) and 1 - phi = (1 - L)/(1 - L + Lr), this equals **-(1 - L)/L for every
  r** (`f_repair.py` R1, rel. error 2e-12 over r in [1e-3, 1e3]). It is the stationarity condition of
  L L_old + (1 - L) L_new, so every direction, model M included, trades the same old gain per unit newest loss
  at a given L (0.25 at L = 0.8). *Retracted after review:* an earlier version read this ratio as showing that
  r < 1 directions give "a newest cost without a matching old gain". That reading was false. What distinguishes
  r < 1 is the **size** of the newest loss reached at a given L (the cliff, (b)-(c)), not the exchange rate.

**What F1 says about the cost growing "faster than linear in lam".** Shared M already gives L^2 at
equilibrium. Superquadratic growth, and a cliff near L = 1, occurs exactly when there is gap mass xi_j^2 on
directions with r_j < 1. This is a property of the pair (H_o, H_n), not of the schedule.

## 3. F2: newest loss as a function of the late block's level and length

**Theorem F2. PROVED.** Assume (C), (Mix), a two-level schedule lam = p on steps 0..tau-1 and q on tau..R-1.
(a) (GD0) If h(p), h(q) > 0:

    y_tau = phi(p) + (y_0 - phi(p)) P_pre,   P_pre = prod_{t < tau} (1 - eta_t h(p)),
    y_R   = phi(q) + (y_tau - phi(q)) P_post, P_post = prod_{t >= tau} (1 - eta_t h(q)),

and the newest loss of the direction is (1/2) h_n Delta^2 y_R^2. If h(x) = 0 (r = 0, x = 1) the block leaves y unchanged.
(b) (any beta) y_R - phi(q) = e_1^T Phi_q(R, tau) (y_tau - phi(q), u_tau)^T, where Phi_q(R, tau) is the product of the M
transition matrices A_t = [[1 - eta_t h(q), -eta_t beta], [h(q), beta]]. The prefix (its level and the
velocity it leaves) reaches y_R only through Phi_q(R, tau).

*Proof.* (a) With x constant, y_{t+1} = y_t - eta_t h(x)(y_t - phi(x)) (the identity in section 1 with beta = 0), so
y_{t+1} - phi(x) = (1 - eta_t h(x))(y_t - phi(x)); iterate over each block. (b) With e = y - phi(q),
u_{t+1} = beta u_t + h(q) e_t and e_{t+1} = e_t - eta_t u_{t+1}: model M's recursion with lam = 0 and curvature
h(q), which is linear and homogeneous in (e, u). QED. Check (`f_check.py` 2): 400 GD cases including r = 0 and q = 1
(max error 5.0e-15); 100 heavy-ball cases (2.7e-15).

**Level and length.** For a late arm (p = 0, y_0 = 1): y_tau = P_pre(h_n) (the newest task learned in the
prefix), and the late block's level q and length enter only through phi(q) and
P_post = prod_{t >= tau}(1 - eta_t h_n(1 - q + q r)). The block equilibrates (P_post ~ 0) when
h_n (1 - q + q r) sum_{t >= tau} eta_t >> 1. At q = 1 the rate is r h_n: a cliff direction needs both r < 1 (for the
convex level effect) and r kappa_n x (the block's lr-mass fraction) >~ 1 (to reach it). For the late arms the
post-split lr-mass fraction of the cosine is 0.30 (split at 0.4) and **0.19** (split at 0.5), as in DIAGNOSIS-span
(0.19-0.30); for the >= 0.65 tail of ramp_E0.5_a1 (last 420 updates) it is 0.07. *(Corrected after review: an earlier
version said 0.50 at split 0.5 and exponents 4-15.)* The exact exponent r h_n sum_{t >= tau} eta_t/(1 - beta) for
(kappa_n, r) in {40, 100} x {0.2, 0.3} is 0.76-2.85 at split 0.5 and 1.22-4.59 at split 0.4 (`f_repair.py` R2). So such
directions **partly to mostly** equilibrate in a late block (direct runs: kappa_n = 40, r = 0.2 reaches y_R = 0.52 of
phi = 1 in late_E0.5_s0.5; kappa_n = 100, r = 0.3 reaches 0.95), and move much less in a ramp's tail. In the arm with
the largest cost (late_E0.5_s0.5) the slower cliff directions are well short of equilibrium, so its size comes from
the cliff level and the partial approach together; the "equilibrate inside a late block" story is overstated by
2-5x in the exponent. The LP results (F6, F6', F7) are simulation-based and unaffected. The best-fitting members in F6' use such directions
((45, 0.3), (52, 0.3), (112, 0.2) at 2%), and atoms with 0 < r < 1 at kappa_n >= 30 are necessary for any fit in that
class. The particular r is not identified.

## 4. F3: no S2b sign in commuting quadratics

**Theorem F3. PROVED.** Assume (C), (Mix), (GD0), y_0 in [0, 1] and eta_t max(h_o, h_n) <= 1 for every t. Then for
all lam, lam' in [0, 1]^R with lam <= lam' componentwise, y_t(lam) in [0, 1] for all t, and
y_R(lam) <= y_R(lam'). Consequently the newest loss of every direction is nondecreasing and the old loss
nonincreasing in every lam_s. In particular, for two schedules with the same tail, a zero prefix never gives a
larger newest loss than a positive prefix (the S2b sign is impossible), in every direction, hence for any
nonnegative combination of directions.

*Proof.* (1) With h_t = lam_t h_o + (1 - lam_t) h_n, y_{t+1} = (1 - eta_t h_t) y_t + eta_t lam_t h_o x 1 + eta_t (1 - lam_t) h_n x 0.
The three weights are >= 0 (by the step condition, since h_t <= max(h_o, h_n)) and sum to 1, so y_{t+1} is a convex
combination of y_t, 1 and 0, and y stays in [0, 1] by induction. (2) d y_{t+1}/d lam_t = eta_t (h_o (1 - y_t) + h_n y_t) >= 0
(T6's m_s) and d y_{t+1}/d y_t = 1 - eta_t h_t >= 0. y_R depends on lam_s only through y_{s+1} and the later maps, each
affine and nondecreasing in y, so d y_R/d lam_s = eta_s m_s prod_{t > s}(1 - eta_t h_t) >= 0 at every point of the box.
(3) y_R is a polynomial in lam; integrate the gradient along the segment from lam to lam' (inside the box):
y_R(lam') - y_R(lam) = int_0^1 grad y_R . (lam' - lam) >= 0. (4) With y_R in [0, 1], y_R^2 is nondecreasing and (1 - y_R)^2
nonincreasing in y_R. QED

Check (`f_check.py` 3): 300 random cases x 60 steps, 0 negative derivatives. **Each hypothesis is needed**
(hunts, 1000 draws each): eta h_t > 1 gives a negative derivative (-4.8e-8); y_0 = 2 gives one (-7.5e-10);
heavy ball beta = 0.9 inside the GD step condition gives one (-2.6e-2).

**F3-HB. NUMERICAL.** At the harness setting (beta = 0.9, cosine), fixed tail 0.8 for the last 600 updates,
prefix 0 vs 0.2, over kappa_n in [0.1, 2e4] (161 points) and r in {0, 0.1, 0.3, 1, 3}: the largest
y_R^2(T0) - y_R^2(T2) (S2b sign) is +3.8e-6; the smallest is -0.157. Momentum can flip single-step responses,
but not the aggregated prefix effect here. Atoms with eta_0 max(h_n, h_o) > 2.5 are excluded (the heavy-ball limit is
2(1 + beta) = 3.8), so no unstable point enters. **Scope (added after review).** The scan is narrow. A wider commuting
heavy-ball hunt over stable atoms (tail level q in {0.5, ..., 1}, tail length 100-900 updates, prefix p in
{0.05, 0.2, 0.4}, same kappa and r grid; `f_repair.py` R4) finds a positive S2b-sign effect of +1.2e-2 of the direction's
loss scale (q = 1, 100-update tail, p = 0.4, r = 3, kappa_n ~ 1100). So under momentum the commuting class is not
exactly sign-monotone; the effect found is small (below the typical right-sign effect of ~0.08), but 3000x the quoted
F3-HB maximum.

**S2b-NC. NUMERICAL (explicit counterexample). Non-commuting quadratics can produce the S2b sign** (`f_repair.py` R3;
found by the review, attack D/D2/N, and reproduced independently). Setting: d = 2, H_n diagonal, H_o = Q diag Q^T
with a random rotation, eigen-curvatures kappa in F6's range, theta_0 = a, harness heavy ball (beta 0.9, cosine,
R = 1200), arms T0Q80 and T2Q80 exactly as in probe C. Explicit instance (all printed by R3, reproduced by a separate
scalar loop): angle 1.852, kappa_n = (500.9, 2.5), kappa_o = (0.44, 180.6), a = (0.8629, -1.2541),
b = (0.9698, 1.3869): L_new(T0Q80) = 0.1334, L_new(T2Q80) = 0.0885, L_new(a) = 0.0965. The zero prefix is **worse**
by 0.47 of the direction-pair's loss scale. eta_0 h_max = 0.042, far inside the stability range. Over 1500 random pairs
the S2b sign exceeds 1e-3 / 1e-2 / 1e-1 of L_new(a) in 22% / 15% / 4%; the same distribution at angle 0 (commuting)
stays below 6.3e-6. Under GD (beta = 0) with F3's step condition eta_t max eig <= 1 and theta_0 = a, the sign also
appears (largest +0.23, 6% of pairs above 1e-3), so it is not a momentum effect.

*Why F3's proof does not extend.* F3 uses that each coordinate's update is a convex combination of y_t, 0 and 1, so the
order of the states is preserved coordinatewise. For non-commuting pairs the tail acts through the 2x2 (or d x d)
propagator of H_q (F1(iii)), which has no positivity: the newest loss at R is a quadratic form of the tail-entry state
theta_tau - theta*(q) carried by that propagator. The slow modes of H_q are not eigendirections of H_n, so a prefix that
brings theta closer to b in newest loss (prefix 0) can leave it farther from theta*(q) along a slow mode of H_q that the
tail does not remove and that H_n weights heavily. This is a transient: at equilibrium F1(e) still holds.

*Consequence.* Every "no S2b in quadratics" statement holds only for **commuting** quadratics (F3 proved for GD with the
step condition; F3-HB numerical and small for heavy ball). It is false for fixed-Hessian quadratics in general. The size
in accuracy is not identified (c_j unfitted); whether a non-commuting member also fits the F6 data was **not checked**
(F6/F6'/F7 are commuting-only by assumption (C)).

**Candidate (3), momentum.** In every fixed-Hessian linear model the onset "velocity transient" of a jump
0 -> q is part of the exact response (F2(b), and T1's affine identity under (S)). It is not an extra term. Its
size in the fitted class (`f_lp.py` 5): rerunning the best 2% member with beta = 0 at the effective lr
eta/(1 - beta) changes the ten span predictions by 0.02-0.26 pp (largest for ramp_E0.6_a1: -0.25 vs +0.01).
**Momentum is not the mechanism; it did not produce the S2b sign anywhere in the F3-HB scan** (a numerical statement, not a theorem;
a wider commuting hunt finds at most +1.2e-2, see above).

## 5. F4: the finite buffer with any schedule, no EQ

**Theorem F4. PROVED.** Assume (B) (isotropic T4 model), (Mix) with the full-buffer gradient, (HB) with any
beta and eta_t, any schedule lam_t in [0, 1]. Let mu_k, v_k be the eigenpairs of Ghat, delta_k = <v_k, Delta>,
n_k = <v_k, X^+ eps_B>. Let Y_k (resp. Psi_k) be y_R of the commuting model with h_n = h0, h_o = h0 mu_k,
started at y_0 = 1 (resp. y_0 = 0), u_0 = 0, old optimum at y = 1. Then, per draw,

    theta_R - b = sum_k (delta_k Y_k + n_k Psi_k) v_k,     theta_R - a = sum_k (delta_k (Y_k - 1) + n_k Psi_k) v_k,

and
    E[L_new(theta_R) | mu]            = (h0 d/2) sum_k [ Y_k^2 + (nu/mu_k) Psi_k^2 ],
    E[L_old(theta_R) | mu] - sigma^2/2 = (h0 d/2) sum_k [ (1 - Y_k)^2 + (nu/mu_k) Psi_k^2 ]     (Psi_k := 0 if mu_k = 0).

*Proof.* By T4 Lemma 1, grad L_B(theta) = h0 Ghat (theta - ahat), ahat = a + X^+ eps_B. In the basis v_k the mixed
gradient's k-th coordinate is lam_t h0 mu_k (theta_k - a_k - n_k) + (1 - lam_t) h0 (theta_k - b_k), which depends on
theta_k only (T4 Lemma 2). Write theta_k = b_k + z_k. The recursion for (z_k, v_k) is linear with forcing
lam_t h0 mu_k (delta_k + n_k) (the old target in z-coordinates), so by superposition z_R = z_0 A_k + (delta_k + n_k) Psi_k,
where A_k is the zero-forcing response from z_0 = 1 and Psi_k the response to a unit old target from z_0 = 0
(for delta_k != 0, dividing by delta_k gives exactly the normalized commuting model, whose response from y_0 = 1 is
Y_k = A_k + Psi_k). With z_0 = a_k - b_k = delta_k: z_R = delta_k (A_k + Psi_k) + n_k Psi_k = delta_k Y_k + n_k Psi_k.
If mu_k = 0 there is no forcing, so Psi_k = 0. theta_R - a = (theta_R - b) - Delta gives the second identity.
L_new = (h0/2)|theta_R - b|^2 and L_old = (h0/2)|theta_R - a|^2 + sigma^2/2. Take E[. | mu] with T4's facts F1-F3 (they use T4's design x ~ N(0, h0 I); the per-draw identity does not):
E[n_k | X] = 0, E[n_k^2 | X] = sigma^2/(h0 m mu_k), E[delta_k n_k | X] = 0, E[delta_k^2 | mu] = d. QED
For constant lam, Y_k = 1 - (1 - lam) q_k and Psi_k = lam mu_k q_k, which is T4 Theorem 1 / Lemma 2.

Check (`f_check.py` 4): per draw against the p-dimensional heavy ball with the actual buffer gradient, m in
{4, 11, 12, 13, 30}, p = 12, schedules late_E0.5_s0.5, ramp_E0.4_a1, random, constant 1: max relative error 4.9e-15.
Conditional expectations over the buffer noise vs 4000 Monte Carlo draws: z = +0.52 (new), -0.11 (old).

**So the buffer model is the commuting model with r_k = mu_k** (plus a noise term). This ties candidates
(1) and (4): the buffer creates curvature ratios r != 1. For m < p the ratios are 0 (complement: starvation,
Cor. F1(d)) or, asymptotically, near or above the Marchenko-Pastur edge (sqrt(p/m) - 1)^2 (span; > 1 when p > 4m:
concave, saturating, no cliff). This edge is not a per-draw bound: at p = 100 about 14% of draws have their smallest
span ratio below it, by up to ~35% (m = 25: edge 1.0, smallest of 2000 draws 0.67). So ratios below 1 in the span
appear mostly for m > p/4, but also somewhat below it in finite draws. F4-num uses the actual draws, not the edge.

**F4-num. NUMERICAL** (`f_buffer.py`, p = 100, 12 buffers per m). Newest contrast (late arm minus the span-0.6
ramp) per direction, units h0 d/2:
- **Buffer dependence.** For m <= p/5 it is tiny and grows 5-57x from m to 5m (e.g. kappa0 = 120,
  late_E0.5_s0.5: 0.0068, 0.0305, 0.2021, 0.4267 at m = 10, 20, 50, 100, with sigma^2/(h0 d) = 0; at sigma^2/(h0 d) = 5
  the row is 0.0075, 0.0341, 0.2337, 0.4948, same growth). Between m = 100 and 500 the ratio is
  1.1-1.6. It approaches 1 only as m >> p, where the model becomes M (m = inf row equals M).
- **Data.** 10%/2% ratio = 1.15, 1.18, 1.20, 1.03 (rows in section 8). In this model that requires m(2%) >> p.
- **Amplification.** The late/ramp ratio (late_E0.5_s0.4 / ramp_E0.5_a1) is 0.47-0.83 at m = 10, and at most
  2.88-2.91 (kappa0 = 30) or 1.24 (kappa0 = 120) for any scanned m (5 to 2000). M's values are 2.88 and 1.07. Near m = 2p the
  Marchenko-Pastur ratios below 1 raise the lam = 1 arm by about 12% over M (0.546 vs 0.517).

**Verdict on (4).** The finite buffer can neither give the late-arm newest cost its size nor its buffer
independence. Where it is buffer-independent it is M, and M is excluded (F6). It cannot produce the S2b sign
either under GD with the step condition (F3 applies to every direction, since F4 makes the buffer model commuting with
r = mu_k >= 0 and y_0 = 1); under the harness heavy ball this rests on F3-HB (numerical, small effects possible).

## 6. F5: the threshold results of T4 without EQ (constant lam)

T4's T3(b) ("the curve declines past lam*(mu_-)") and P5 rest on EQ, which the T4 review showed can never
hold. The exact T1 formula needs no EQ. Splitting it into complement and span gives a statement that does
not need EQ.

**Proposition F5. PROVED.** Assume (B), constant lam, any beta and eta_t, and **w < 1** (*Consistency fix (integration, 2026-11-18): this hypothesis was implicit; Lean needs it. At w = 1 (Lean's counterexample: rho(x) = x/h0) the only crossing is at lam = 1, so F5c's existence of lam_c fails..*) Let r = rank Ghat, rho(h) be the
transient factor (T4), g_k = 1 - lam + lam mu_k, q_k = (1 - rho(h0 g_k))/g_k, s_k = (1 - lam) q_k.
(a) Exactly, E[F | mu] - C = (h0 d/2)[(p - r)(rho(h0(1 - lam)) - w)^2 + S(lam)] with
S(lam) = sum_{mu_k > 0} [(1 - w - s_k)^2 + nu lam^2 mu_k q_k^2] >= 0.
(b) If rho(h0 g_k) in [0, 1] for the span directions at lam_c, then
S(lam_c) <= sum_{mu_k > 0} [max{(1 - w)^2, (1 - w - (1 - lam_c)/g_k)^2} + nu/mu_k].
(c) Hence, if for some lam_1 < lam_c

    (p - r) min_{lam in [0, lam_1]} (rho(h0(1 - lam)) - w)^2  >  (p - r)(rho(h0(1 - lam_c)) - w)^2 + bound(b),

every minimizer of E[F | mu] over [0, 1] lies in (lam_1, 1]. If rho is continuous, rho(0) = 1 and rho(h0) < w, a
level lam_c in (0, 1) with rho(h0(1 - lam_c)) = w exists (intermediate value theorem), and the first term on the
right vanishes. With (1 - lam_c)/g_k <= 2(1 - w) the bound is r(1 - w)^2 + nu tr Ghat^+.
(d) Newest price. At constant lam, E[L_new | mu] = (h0 d/2) sum_k [(1 - s_k)^2 + nu lam^2 mu_k q_k^2]. The complement
part is (h0 d/2)(p - r) rho(h0(1 - lam))^2, which equals (h0 d/2)(p - r) w^2 at lam_c.

*Proof.* (a) T4 Theorem 1 summands. In the complement mu = 0, g = 1 - lam, (1 - lam) q = 1 - rho(h0(1 - lam)), and the noise
term is 0, so the summand is (rho - w)^2. (b) rho in [0, 1] gives 0 <= q_k <= 1/g_k, so s_k in [0, (1 - lam)/g_k]. A convex
function on an interval is at most its value at an endpoint, which gives the first term. g_k >= lam mu_k gives
nu lam^2 mu_k q_k^2 <= nu lam^2 mu_k/g_k^2 <= nu/mu_k. (c) On [0, lam_1], E[F | mu] - C >= the left side x h0 d/2 because
S >= 0; at lam_c it is <= the right side x h0 d/2; so no point of [0, lam_1] is a minimizer. (d) Theorem F4 with
Y_k = 1 - s_k and Psi_k = lam mu_k q_k. QED
Averaging over buffers is allowed when the bounds hold for every draw: for p >= m + 2,
E tr Ghat^+ = m^2/(p - m - 1) (T4 T2(ii)), so nu E tr Ghat^+ = (sigma^2/(h0 d)) m/(p - m - 1).

Check (`f_check.py` 5), T4-REVIEW cases (p = 100, sigma^2/(h0 d) = 5, kappa0 = 120, 40 buffers, lam_1 = 0.9). The
left side vs the simplified right side, then the actual argmin of the exact curve:
- w = 0.3, m = 10: 8.02 > 5.46, argmin 0.980.
- w = 0.5, m = 10: 22.4 > 3.07, argmin 0.990.
- w = 0.8, m = 10: 57.4 > 0.96, argmin 0.996.
- w = 0.8, m = 50: 31.9 > 7.14, argmin 0.996.
- w = 0.3, m = 50: 4.45 < 29.6, condition silent, argmin 0.15.
- w = 0.5, m = 50: 12.4 < 17.6, condition silent, argmin 0.35.

The condition is consistent in all six, and the attained minima (0.954, 6.98) equal the review's F values.
rho on [1e-4, 2.5] (kappa up to 300) has min -3.5e-12, so the hypothesis rho in [0, 1] of (b) holds to roundoff.

**Reading.** In the EQ-like range (rho ~ 0 for lam <= lam_1), the old-optimal amount sits near 1 when about
(p - m) w^2 > m (1 - w)^2 + (sigma^2/(h0 d)) m/(p - m - 1). This is a non-EQ replacement for T4's small-buffer
threshold claims. The price is paid by the newest task: at least (h0 d/2)(p - m) w^2 (part (d)). That lower bound falls
as m grows, which suggests (heuristic: it is a bound, not the cost) that finite-buffer freezing gives a larger newest
cost at 2% than at 10%. The data show the opposite
(slightly larger at 10%), so **the finite buffer's near-1 trade-off is not what carries S2**. This is consistent
with DIAGNOSIS (c). T4 T3(a) (the bracket for lam <= lam_max) is not redone here without EQ.

## 7. F6, F6': which quadratic classes can fit the newest data at all

**Setup.** A *class* is a set of atoms, i.e. commuting directions with parameters (kappa_n, r, y_0). A member is
any nonnegative combination: a commuting quadratic with that spectrum, any gaps and any per-direction
accuracy slopes under (Lin). Its newest prediction for schedule lam against reference lam' is
-sum_j c_j (y_Rj(lam)^2 - y_Rj(lam')^2), c_j >= 0, which is **linear in c**. So "some member fits every data point
within t x tolerance" is a linear program: t* = min t subject to |A c - obs| <= t tol, c >= 0.

- **Data** (results.tsv only, ids printed by `f_lp.py`). Per buffer: the 10 span newest contrasts (EVAL newest
  rows, arm minus span-0.6 ramp) and the 12 response-curve newest windows (`response_curve/main`, base 0.3).
- **Tolerances.** For the windows, the recorded 95% half-CIs. The span newest rows carry no interval, so I use
  the 95% t half-width with the *largest* paired SD quoted in DIAGNOSIS-span (0.38 pp -> 0.47 pp; 1.8 pp -> 2.24 pp
  for late_E0.5_s0.5). This is generous to every class.
- **Grid.** kappa_n: 81 log points in [0.1, 2e4]. r in {0, .02, .05, .1, .15, .2, .3, .5, .7, 1, 1.5, 2, 5, 10, 30, 100}.
  y_0 in {0, .25, .5, .75, 1} ("between the optima") or {-0.5, ..., 1.5}. Atoms with eta_0 max(h_n, h_o) > 2.5 are
  dropped (heavy-ball stability margin).
- **Certificate.** For multipliers y_1, y_2 >= 0 from HiGHS, w = y_1 - y_2 with A^T w >= 0 gives
  t >= -w.obs / tol.(y_1 + y_2) for every c >= 0 (weak duality). The script recomputes this bound. It equals t* in
  every infeasible case. The relative violation of A^T w >= 0 is at most 9e-13 for the r >= 1 and M classes of F6,
  and up to 2.0e-11 in the joint r <= 1 fits (re-run: 7.1e-12 to 2.0e-11). A fully rational or interval certificate
  was not produced, so the bound is exact only up to floating point.

**Theorem F6. COMPUTER-ASSISTED, floating point (on the grid above; see the certificate caveat).** Assume (C), (Mix), (HB) at the harness setting and
(Lin). No member of the class "every r_j >= 1, y_0 in [0, 1]" fits the newest data within its tolerance.
Smallest attainable t* (`f_lp.py` 1-2):

| class | 2% | 10% | joint |
|---|---|---|---|
| M (r = 1), y_0 = 1 | 3.28 | 3.22 | 3.43 |
| M, y_0 in [0, 1] | 3.28 | 3.22 | 3.43 |
| M, y_0 in [-0.5, 1.5] | 2.85 | 2.87 | 2.99 |
| r >= 1, y_0 in [0, 1] | 3.28 | 3.21 | 3.43 |
| r >= 1, y_0 in [-0.5, 1.5] | 2.46 | 2.48 | 2.69 |
| 0 < r <= 1, y_0 = 1 | **0.87** | 1.03 | 1.26 |
| r <= 1, y_0 = 1 (or y_0 in [0, 1]) | **0.76** | **0.91** | 1.14 |
| all r, y_0 in [-0.5, 1.5] | 0.00 | 0.00 | **0.65** |

Joint fits cannot go below 0.646: a model predicts the same value at both buffers, and late_E0.5_s0.4 differs
by 0.61 pp between them.

Robustness (joint data; M / M with y_0 in [0, 1] / r >= 1 with y_0 in [0, 1]):
- Without the lam = 1 arm: 2.35 / 2.35 / 2.33. **Per buffer** (2% / 10%): 1.83 / 2.04 (M), 1.82 / 2.03 (r >= 1, y_0 in [0, 1]).
- Late arms + windows, no ramps: 3.28 / 3.28 / 3.28. Per buffer: 3.12 / 2.95 (all three classes).
- Span arms only, no windows: 1.16 / 1.08 / 0.65.
- kappa grid 41 or 161 points: M 3.435 / 3.428; r <= 1 1.150 / 1.144.

**What the exclusion says.** The incompatibility is between the small, flat newest cost of +0.3 bursts at
levels <= 0.6 (the windows) and the large cost of sustained levels >= 0.67 (the late arms). It is not a matter of
the lam = 1 arm alone, nor of the ramps. M can nearly fit the span arms on their own (1.0-1.16); it is the
windows that pin the cost per unit of moderate replay. Every r >= 1 member with a start between the optima is
at least 3.2 tolerance-widths off somewhere on each buffer's data; without the lam = 1 arm the floor is 1.8 (2%) /
2.0 (10%) per buffer and 2.3 jointly. The binding set of the best M member at 2% is late_E0.5_s0.5 (whose tolerance is
borrowed from a quoted SD, and where (Lin) is least credible) together with windows 09 and 12 and ramp_E0.6_a1; the
review found 1.57 / 1.46 when that arm and both windows are dropped, and 2.61 / 2.71 when every window tolerance is
widened to the widest one. The exclusion (t* > 1) survived every perturbation tried, but its margin rests largely
on the lam = 1 arm. **Within commuting quadratics, the S2 cost needs directions whose
old-task curvature is below their new-task curvature.** Only a start outside [0, 1] (overshooting the new
optimum) together with dropping the lam = 1 arm lets r >= 1 fit (0.65).

**F6'. NUMERICAL (existence).** The r <= 1 class fits each buffer: t* = 0.76 (2%), 0.91 (10%) (`f_lp.py` 3a).
Best-member supports (kappa_n, r):
- 2%: (13, 0), (45, 0.3), (52, 0.3), (112, 0.2), (240, 1), (812, 0.02).
- 10%: (15, 0), (38, 0.3), (112, 0.2), (130, 0.15), (240, 1), (697, 0.02).
- Joint, 0 < r <= 1: (11, 0.02), (52, 0.3), (61, 0.3), (82, 0.2), (96, 0.2), (240, 1), (598, 0.02), t* = 1.26.

**Which atoms are necessary** (drop a band, re-solve; 2% / 10%):
- dropping every 0 < r < 1 atom at kappa_n >= 30: 2.67 / 2.49 (no fit);
- dropping all 0 < r < 1: 3.13 / 3.11;
- dropping r in [0.1, 0.5]: 0.86 / 1.02 (still about fits);
- dropping 0 < r < 1 at kappa_n in [30, 150]: 0.81 / 0.95;
- dropping r = 0: 0.87 / 1.03.

So the necessary ingredient is **some r < 1 weight on directions fast enough to equilibrate within a late block
(kappa_n >= 30)**; the particular r and kappa_n are not identified. Adding a single r0 to M's atoms (one extra
ratio at all kappa) does not fit jointly: t* = 1.62 (r0 = 0.05) to 3.33 (r0 = 0.9).

**Fitted constants.** Each member is chosen by the LP from the grid, with up to 22 nonzero weights (one per data
point). The reported supports have 6-7 atoms, i.e. up to 21 effective constants on 22 points. Existence of a fit
is therefore weak evidence. The informative parts are the exclusion (F6) and the necessity result above.

## 8. F7: what each mechanism predicts for S2a vs S2b (proposal A)

Ranges are **[min, max] over every member of the fitting class** (`M6 r <= 1`, per buffer, all points inside
tolerance), not a single fit. Newest pp, arm minus the 0.2 -> 0.8 ramp at mean 0.5, five-domain spectrum
transferred to Rot-5 (an **assumption**):

| contrast | 2% | 10% | S2a predicts | S2b predicts |
|---|---|---|---|---|
| P0Q65 - ramp | [-0.93, +0.19] | [-0.59, +0.12] | small | <= -1 |
| P0Q80 - ramp | [-2.96, -1.95] | [-3.31, -2.84] | <= -1.5 | <= -1.5 |
| P2Q65 - ramp | [-0.62, +0.02] | [-0.40, -0.01] | small | small |
| P2Q80 (= mm_up) - ramp | [-2.31, -1.61] | [-2.61, -2.14] | <= -1.5 | about M |
| P0Q80 - P2Q80 | [-1.30, -0.17] | [-1.13, -0.52] | | <= -1 |
| P0Q65 - P2Q65 | [-0.33, +0.17] | [-0.21, +0.13] | small | <= -1 |
| P2Q80 - P2Q65 | [-2.26, -1.10] | [-2.47, -1.80] | <= -1.5 | about M |
| T0Q80 - T2Q80 (fixed tail) | [+0.09, +0.86] | [+0.10, +0.61] | | < 0 |

The infeasible classes' best members (M: P2Q80 - ramp -2.25 / -2.27, T0Q80 - T2Q80 +0.18) are listed in
`f_lp.py` 4 for reference only.

**Mechanism -> S2a/S2b:**
- **(1) r < 1 (different Hessians).** A pure level-and-duration effect (F1, F2). It predicts **S2a**:
  P0Q65 - P2Q65 near 0, P2Q80 - P2Q65 <= -1.1. By F3 a zero prefix can only help.
- **(2) Non-commuting interference.** At equilibrium identical to (1) with the generalized ratios (F1(e)). Out of
  equilibrium it **can produce the S2b sign** (S2b-NC, section 4: an explicit instance at the harness setting with the
  exact T0Q80/T2Q80 arms, zero prefix worse by 0.47 of L_new(a)). So it does not share (1)'s S2a-only prediction.
  Whether a non-commuting member fits the F6 data and what it predicts for proposal A were not computed.
  *(Corrected after review: this item said "Same prediction".)*
- **(3) Momentum.** Inside every linear model; <= 0.26 pp. It did not produce the S2b sign in the F3-HB scan
  (numerical, one tail/prefix pair); a wider commuting hunt reaches +1.2e-2 of a direction's loss scale.
- **(4) Finite buffer.** A commuting model with r = mu_k (F4). It predicts a buffer-dependent cost, not seen.
  No S2b (F3).
- **(5) Cross-entropy / feature learning (outside quadratics).** A route to S2b through state-dependent curvature
  (section 9). Not the only one: (2) is another.

**Consequences for the registration (not an amendment).**
1. If the r < 1 mechanism is right, **mm_up (P2Q80) costs about -1.6 to -2.6 pp newest**, roughly 4x M's
   -0.45/-0.53 (DIAGNOSIS-span section 9). That matches the DIAGNOSIS warning that E1's mm_up direction test is
   confounded by a non-M newest cost.
2. **Cheapest discriminating probe ("C").** Run T0Q80 vs T2Q80: identical tails, prefix 0 vs 0.2. Every commuting
   GD quadratic satisfying F3's hypotheses (step condition, start in [0, 1]) predicts that T0Q80 is not worse on newest,
   the heavy-ball harness setting agrees on the F3-HB scan (numerical), and the fitting class predicts it is better by
   0.1-0.9 pp. A T0Q80 newest loss >= 1 pp larger than T2Q80's would be inconsistent with every commuting quadratic
   covered by F3 under (Lin) (and with the commuting heavy-ball scans, whose largest wrong-sign effect is 1.2e-2 of a
   direction's scale), and would point to a **non-commuting or non-quadratic** onset mechanism. It does not
   discriminate against non-commuting quadratics, which give the S2b sign at exactly this setting (S2b-NC).
   *(Corrected after review: this said "non-quadratic".)* Caveat: the two arms differ in mean (0.4 vs 0.5), so their
   old-side and accuracy contrasts are not interpretable as timing effects; only newest is.

## 9. What a quadratic model cannot capture (candidate 5)

Out of scope for proofs. Stated so that a refutation of F7 is read correctly.
- **Gradient size does not change curvature.** In a quadratic, an old task that is "badly fit at onset" (S2b) has
  a large gradient but the same Hessian. Its effect is linear in the error, so it is fully in the kernel (F2(b)).
  Under cross-entropy the Hessian is softmax-weighted (p(1 - p) terms). A badly fit old task has larger, different
  curvature, and the shared features move more per unit of replay. That is a state-dependent r. F3 shows that within
  commuting quadratics the S2b sign needs something of this kind. It does not show this for quadratics in general:
  a fixed-Hessian non-commuting pair already gives the S2b sign (S2b-NC). *(Corrected after review.)*
- **Saturation.** CE losses saturate and accuracy is a margin threshold. The per-direction linear link (Lin) cannot
  represent a newest task whose accuracy holds until margins cross zero and then collapses. That would give
  another cliff, in the link rather than in phi. The lam = 1 arm (-13.5 pp) is where (Lin) is least credible.
- **Head and BatchNorm effects.** A replay-only regime (lam = 1 for 600 updates) can re-bias a shared head or
  re-estimate normalization statistics. These are not quadratic phenomena. BatchNorm running statistics (short
  EMA) would also hit ramps that end at 1.0, which lose only 0.4-0.8 pp, so that specific version is unlikely.
- **Peak depression (DIAGNOSIS f).** The same newest cost, paid when each old task was newest, lowers old peaks.
  A one-boundary model with (Start) cannot express it. A stream version (MODEL2 (S2)) would carry r < 1 directions
  forward, but this was not computed.

## 10. Data comparison (rows used)

All values from `records/results.tsv`; `f_lp.py` prints every row id next to its value. Span newest rows
(benchmark five, phase eval). Arm row minus reference row; reference ramp_E{E}_a0.6, 2% / 10%:

| E | reference rows (2% / 10%) |
|---|---|
| 0.4 | r_34184ca516001c4d / r_21b69490dfe377ba |
| 0.5 | r_80407b12b6f64289 / r_770f83ecfa7b1bd0 |
| 0.6 | r_d3ce631bb64e5aec / r_e964027b598220b6 |

| arm | 2% row | 10% row | d newest 2% / 10% |
|---|---|---|---|
| ramp_E0.4_a0.8 | r_266f3fc47cda9e01 | r_39e22628064adae0 | -0.05 / -0.16 |
| ramp_E0.4_a1 | r_337dd2a30015be3e | r_0295475624b5aaf7 | -0.50 / -0.51 |
| late_E0.4_s0.4 | r_6106fe1cbd6b4324 | r_eff1ad23d4aec96e | -1.53 / -1.76 |
| late_E0.4_s0.5 | r_e8c31e75d1aad7be | r_1ee807420168ad54 | -3.21 / -3.80 |
| ramp_E0.5_a0.8 | r_3c4cf5700997acca | r_e4a7e14a3a55a648 | -0.19 / -0.10 |
| ramp_E0.5_a1 | r_7eecd1cf6c19d169 | r_e0076b2e7eaf70f0 | -0.38 / -0.70 |
| late_E0.5_s0.4 | r_d177d73aef19171d | r_a7d0757f77f7e3f4 | -3.11 / -3.72 |
| late_E0.5_s0.5 | r_d0876541bbf3d318 | r_c3fdae0158eab291 | -13.50 / -13.92 |
| ramp_E0.6_a0.8 | r_ee177df864eb121d | r_2dc83d27de6676c1 | -0.07 / -0.24 |
| ramp_E0.6_a1 | r_b5df484b0321e2f1 | r_727a1918e1865269 | -0.36 / -0.78 |

These reproduce DIAGNOSIS-span's newest column.

Response-curve newest windows (`response_curve/main`, base 0.3, +0.3, values with recorded CIs):
- 2%: window_01..12 = r_96f243ee90154c39, r_bec6bea85fe692c3, r_d0920e194a0c3ca9, r_1110f90dd5bed822,
  r_61ec0faaedbc41f7, r_10f9a03f2b7b1174, r_fa44f7e450e9b2f8, r_71f01e4e3bf26ab8, r_4f1764ee522bec72,
  r_6f38bbcd8bb49472, r_203424b2c7b85043, r_227d6bc08f2913a7.
- 10%: r_e8954cb03b27fbee, r_8229b6ba0b9a78ab, r_df51d1450566d42c, r_500cde2fd570ae87, r_9eaf7c4a836332bb,
  r_374e170aa945414d, r_aef47d5ac0a6755b, r_fab24f5b4cee9219, r_614e2f2f8c7d4885, r_4eb5c4abf2999723,
  r_2c7ca477014301e7, r_d56640d19bfbb24b.

**Fitted constants, disclosed.**
- F6 fits nothing. It is a statement about all members of a class.
- F6' and F7 choose nonnegative weights over the grid by LP (up to 22 nonzero per buffer). F7 reports the full
  range over all members within tolerance, so no single fit is selected.
- The span tolerances use SDs quoted in DIAGNOSIS-span (computed there from `per_seed.tsv.gz`), not from these
  rows.
- No fit-free magnitude prediction exists in any class: the scale c_j (gap x accuracy slope) is not identified.
  Fit-free statements are the signs and orderings (F3) and the exclusion (F6).

## 11. Literature delta (vs LITERATURE.md and lit/*.md)

- **F1** is the classical weighted-sum (Pareto) solution of two convex quadratics. Its newest/old form through
  the generalized eigenvalues of (H_o, H_n) is a standard simultaneous-diagonalization step. **KNOWN in
  substance.** New only as the replay-level law with the cliff criterion r < 1. (The trade-off ratio r(1 - phi)/phi
  was listed here; it equals (1 - L)/L, the standard Pareto stationarity, so it is not new. Withdrawn after review.)
- **S2b-NC** (non-commuting transients reversing a prefix ordering) is an elementary non-normal-dynamics effect;
  no novelty claimed.
- **F2/F3.** The block formula is elementary. The monotonicity theorem (no S2b sign in commuting GD quadratics,
  with each hypothesis shown necessary) was not found in LITERATURE.md's sources. Mori et al. 2025 (focus then
  revision) and Deng et al. 2025 (sequential rehearsal) are the closest "replay later" results and make no prefix
  claim. Wen et al. 2610.29348 (lit/wen) has the curvature channel but no two-optima level law or monotonicity.
  **NOT FOUND.**
- **F4** extends T4 T1 (and Banayeeanzade et al. 2025, Mahdaviyeh et al. 2025, cited there for C7) from a
  constant ratio to any schedule. It is the same superposition argument. **Routine extension.**
- **F5** replaces T4's EQ claims with an exact sufficient condition. The "freezing optimum near 1" was
  numerical in T4 P5 and the T4 review. **New to the package**, standard technique.
- **F6** uses linear-programming feasibility over a dictionary of model atoms to *exclude* a model class
  against data. I know of no use of this in the replay literature. It is a generic technique (moment/LP
  certificates). **Method not new; application NOT FOUND.**
- "Old-task curvature lower than new-task curvature makes heavy replay starve the new task" connects to
  Ding et al. 2024 (task order by covariance eigenvalues) and to T6's curvature channel. No paper was found that
  states the r < 1 cliff for the replay ratio. No new search was run for this pillar; these verdicts are relative
  to the existing files only.

## 12. Limits

- One boundary, (Start) or a start between the optima; newest task only. The old side (S1) and peak depression
  are not modelled.
- F6 is exact only for its grid of (kappa, r, y_0) and for (Lin). A continuum class or a nonlinear
  loss-to-accuracy link could change t*. Grid refinement in kappa changes t* by < 0.01. Refinement in r was not
  done beyond the 16 values.
- The span rows are post hoc, on burned seeds, n = 5. The span tolerances are borrowed from DIAGNOSIS-span.
- F7 assumes the newest-relevant spectrum of five-domain MNIST transfers to Rot-5 (proposal A's benchmark).
  If it does not, only the fit-free parts carry over: F3's sign for T0Q80 vs T2Q80, and "S2a, not S2b" for every
  commuting GD quadratic under F3's hypotheses (numerically, and only approximately, for commuting heavy ball).
- F6, F6' and F7 assume commuting Hessians (C). Non-commuting quadratics are not excluded by F6 and can give the
  S2b sign (S2b-NC); a non-commuting fitting class was not built.
- r < 1 is a property the networks' Hessians would need: in directions the newest task uses, the replayed old
  tasks must have lower but nonzero curvature. This is not measured. A direct test is a Hessian-vector-product
  estimate of r on the newest task's top curvature directions at the split. That would be a measurement, not a
  run of the replay harness.

## 13. Self-audit (before the external review)

**Status.** This pass ran before `pillars/F/REVIEW.md` existed. It was a self-audit aimed at overclaims and at numbers
not reproduced by the re-run. The external review and its repairs are in section 14. Every change below was a
weakening; nothing was strengthened.

**Re-run (2026-11-18, seed 20261118).** `f_check.py`: ALL PASS. `f_lp.py`: every t*, dual bound, robustness value,
necessity value and F7 range quoted in sections 7-8 reproduced to the printed digits. `f_buffer.py`: all quoted
values reproduced.

**Repairs.**
1. *F6 label (overclaim).* "PROVED, computer-assisted" relabelled **COMPUTER-ASSISTED, floating point**. The dual
   certificate is a floating-point vector with A^T w >= 0 only to 9e-13 relative, the matrix A itself comes from
   floating-point simulation, and no interval or rational verification was done. The result is also conditional on
   (Lin), the grid, and tolerances borrowed from DIAGNOSIS-span. The numbers are unchanged.
2. *Certificate violation (false as stated).* The text said the violation of A^T w >= 0 was "at most 9e-13" in
   every infeasible case. The joint r <= 1 fits (t* = 1.15, 1.26, infeasible) have 7.1e-12 to 2.0e-11. Corrected;
   the 9e-13 figure holds for the M and r >= 1 classes that F6 is about.
3. *Marchenko-Pastur edge in section 5 (false as a per-draw statement).* "For m < p the span ratios are
   >= (sqrt(p/m) - 1)^2" is only asymptotic. Direct check (p = 100, 2000 draws per m in {5, 10, 20, 25, 50}): 12-15% of
   draws have their smallest nonzero ratio below the edge, by up to ~35% (m = 25: edge 1.0, minimum 0.67). Restated as
   asymptotic. F4-num and the verdict on candidate (4) used actual draws and are unaffected.
4. *F4-num ranges.* "5-50x from m to 5m for m <= p" corrected to "5-57x for m <= p/5" (the printed ratios are 5.2-14.5
   for m = 20 -> 100 and 15-57 for m = 10 -> 50; for m = 100 -> 500 they are 1.1-1.6). "~15%" corrected to "~16%"
   (1.24 vs 1.07), and limited to the scanned m.
5. *F3 hypothesis necessity (wording).* The hunts show that dropping a hypothesis gives a negative derivative of
   y_R, i.e. the monotonicity fails. They do not each exhibit a full S2b contrast in loss. Relabelled accordingly.
6. *Momentum and F3-HB (overclaim).* "Momentum cannot produce S2b at the harness setting" was a theorem-sounding
   conclusion from a numerical scan of one tail/prefix pair and five r values. Restated as "did not, in the scan".
7. *Probe C (overclaim).* "Every commuting GD quadratic predicts ... would refute the whole commuting quadratic
   class" ignored that the harness is heavy ball (F3 covers GD under a step condition; HB is F3-HB, numerical) and
   that F3 needs y_0 in [0, 1] and (Lin). Restated with these conditions, and noted that non-commuting quadratics are
   not covered.
8. *F5 reading (overclaim).* The "price falls with m, so 2% should cost more" step used a lower bound as if it were
   the cost. Marked heuristic. F5 itself is unchanged.
9. *F7 summary (inconsistency).* The summary gave T0Q80 - T2Q80 as [+0.09, +0.88]; section 8 (class r <= 1, y_0 = 1)
   gives [+0.09, +0.86]. The +0.88 is the y_0 in [0, 1] class. Both are now stated.

**Checked and kept.** F1 (fixed point, generalized-eigenvalue form, convexity of phi, cliff ratios, trade-off
ratio), F2 (block formula; heavy-ball propagator form), F3 (proof re-read: the step condition makes all three
weights nonnegative; the derivative eta_t(h_o(1 - y_t) + h_n y_t) is >= 0 on [0, 1]; the segment argument stays in the
box), F4 (per-coordinate superposition; the conditional moments are T4's), F5 (the endpoint-convexity bound and
nu lam^2 mu q^2 <= nu/mu; check uses (1 + |min rho|)^2 for the -3.5e-12 heavy-ball undershoot).

**Lean candidates** (superseded by section 14; finite algebra that survived): F1(ii) in the diagonal (commuting) form and Corollaries
F1(a)-(c), (f) (rational-function identities in L, r); F2(a) (two-block affine recursion); F3 (finite-horizon
monotonicity under the step condition: induction plus a product of nonnegative factors); F4's per-draw identity in a
fixed eigenbasis (superposition for a scalar linear recursion, without the expectation step); F5(b)-(c) (scalar
inequalities). Not candidates: F3-HB, F4-num, F6/F6'/F7 (floating-point LP on data), (3), (5).

## 14. Adversarial review and repairs

Review: `pillars/F/REVIEW.md`, independent simulator `pillars/F/attack.py` (not edited here). Repairs are checked by
`checks/f_repair.py` (new; ends `REPAIR CHECKS PASS`). Re-run 2026-11-18, seed 20261118: `f_check.py` ALL PASS;
`f_lp.py` reproduces every t*, dual bound and robustness value of section 7 (3.278 / 3.217 / 3.428 for M; 2.846 / 2.866 /
2.985 with y_0 in [-0.5, 1.5]; 0.758 / 0.906 / 1.145 for r <= 1); `f_buffer.py` reproduces the F4-num values;
`f_repair.py` REPAIR CHECKS PASS.

| review item | verdict | repair |
|---|---|---|
| F1 | holds | "any beta" made explicit as beta in [0, 1) (the fixed-point step v = beta v needs beta < 1). |
| F1(a-f) | label overclaims | (f) kept as a formula; added r(1 - phi)/phi = (1 - L)/L for all r (R1, 2e-12). The r < 1 reading in section 2 is **retracted**, and the section 11 novelty claim for the ratio is withdrawn. Summary row relabelled. |
| F2 | holds | none. |
| Section 3 lr mass / equilibration | false | **Fixed.** Post-split lr mass 0.30 / 0.19 (not 0.50), exponents 0.76-2.85 (split 0.5) and 1.22-4.59 (split 0.4), not 4-15 (R2). "Equilibrate inside a late block" softened to "partly to mostly", with direct y_R values. LP results unaffected. |
| F3 | holds | none. |
| F3-HB | holds (as scoped) | Scope added: a wider commuting HB hunt reaches +1.22e-2 (R4 reproduces the review's value); the quoted 3.8e-6 is for one tail/prefix pair. The f_check scan already drops atoms with eta_0 h > 2.5 (< 3.8, the HB limit), so it contains no unstable points. |
| "No quadratic can produce S2b" (summary (5), sec. 8 (2), sec. 9, probe C) | false | **Fixed by downgrading.** New result S2b-NC (section 4): explicit non-commuting 2D instance at the harness setting with the exact probe-C arms, zero prefix worse by 0.47 of L_new(a); 22% / 4% of random pairs above 1e-3 / 1e-1; commuting control <= 6.3e-6; GD under the step condition up to +0.23 (R3, independent of attack.py). All "no quadratic" wording restricted to commuting quadratics; sec. 8 (2) now "can produce the S2b sign out of equilibrium"; probe C now "non-commuting or non-quadratic"; limits (sec. 12) note that F6/F7 are commuting-only and that a non-commuting fitting class was not built. |
| F4 | holds | Noted that the conditional moments use T4's x ~ N(0, h0 I) design; the per-draw identity does not. |
| F4-num | holds | Stated that the quoted m-sequence is sigma^2/(h0 d) = 0 and added the sigma^2/(h0 d) = 5 row (0.0075, 0.0341, 0.2337, 0.4948). |
| F5 | holds | none (the review's wider rho range to h = 40 and side-condition margin strengthen the check; not re-run here). |
| F6 | label overclaims | Summary row and section 7 now separate per-buffer and joint values: without the lam = 1 arm 1.82 / 2.03 per buffer (joint 2.33); late arms + windows 3.12 / 2.95 (joint 3.28) (R5). The "at least 2.3 tolerance-widths" sentence restated per buffer, with the review's binding-set perturbations (1.57 / 1.46 dropping lam = 1 and windows 09, 12; quoted from the review, not re-run). Added "excludes commuting members only". Label COMPUTER-ASSISTED, floating point unchanged. |
| F6' | holds | none. |
| F7 | holds (ranges) | Summary row notes that the class is commuting and that non-commuting quadratics can give the S2b sign. Consequence 2 corrected (probe C). |
| (3) momentum | holds (containment) | Size 0.26 pp kept as NUMERICAL (the review did not refit best-member weights). Added the +1.2e-2 commuting HB sign. |

**Final labels after repair.**
- PROVED: F1 (beta < 1), F1(a)-(e), F1(f) as the identity dL_old/dL_new = -(1 - L)/L (no r-specific reading), F2, F3,
  F4, F5, (3) containment.
- NUMERICAL: F3-HB (narrow scan; wider hunt +1.2e-2), S2b-NC (explicit counterexample), F4-num (sigma^2/(h0 d) = 0
  for the quoted row), F6' (existence), F7 (commuting class), (3) size.
- COMPUTER-ASSISTED, floating point: F6 (commuting only; per-buffer margins 1.8-2.0 without the lam = 1 arm).
- Discussion: (5), now restricted to commuting quadratics for the S2b sign.

**Lean candidates** (finite algebra that survived review): F1(ii) in the diagonal (commuting) form; Corollaries
F1(a)-(c) and the identity F1(f) r(1 - phi)/phi = (1 - L)/L (rational-function identities in L, r); F2(a) (two-block affine
recursion); F3 (finite-horizon monotonicity under the step condition: induction plus a product of nonnegative factors);
F4's per-draw identity in a fixed eigenbasis (superposition for a scalar linear recursion, without the expectation step);
F5(b)-(c) (scalar inequalities). Not candidates: F1 general (needs matrix square roots and the spectral theorem; possible
but not finite algebra), F3-HB, S2b-NC (floating-point simulation; a rational re-run of the explicit instance would be a
checkable certificate, not done), F4-num, F6/F6'/F7 (floating-point LP on data), (3), (5).
