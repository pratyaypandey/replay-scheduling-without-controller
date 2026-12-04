# Pillar E: single crossing of the replay response

T1 Prop B says that, at one task boundary, extra replay early in the task can only hurt before it helps. It
was proved under narrow conditions: beta = 0, eta_t h < 1, a constant base, every direction starting at the
old optimum (y_0 = 1), and only for the derivative D(s) = dF/dlam_s. This pillar asks which parts survive
when each of those conditions is dropped:

1. finite +delta windows (as in the experiments);
2. unequal starts;
3. non-constant bases (the 0.2 -> 0.8 ramp);
4. multi-task streams;
5. momentum.

Checks: `pillars/E/checks/e_check.py` (helpers in `e_lib.py`). Run from `theory/` with
`python3 pillars/E/checks/e_check.py`. It takes about 45 s, uses seed 20261118 and ends with
`ALL CHECKS PASS`. Its last block (`REPAIRS`, lines R1 to R7) reproduces every counterexample from the
adversarial review (`REVIEW.md`); see the section "Adversarial review and repairs". It imports `model.py` (schedules, windows) and `model2.py` (streams, costate), and
checks its own vectorized kernel against both.

## Summary of results and labels

| id | result | label |
|---|---|---|
| E0(a) | Positive kernels that are TP2 in h, combined with sign-ordered residual coefficients (+ on slower directions, - on faster ones), give a single crossing hurts -> helps. Holds for any index set (steps or windows) and any magnitudes. | PROVED. This is the variation-diminishing property of TP2 kernels (Karlin); new here only as applied to the replay kernels |
| E0(b) | Threshold form S(k) = B(k)(omega(k) - w). If the final positions are nonincreasing in h, then omega is nonincreasing. | PROVED (standard: MLR implies first-order dominance) |
| E0(c) | Exact failure set: S is single-crossing at w iff w is not in W_bad = union of (omega_j, omega_{j+1}] over the up-steps of omega. Lebesgue measure <= sum of up-steps. | PROVED (elementary fact about sequences) |
| E1-L | Window masses g_h(k) are positive and TP2 in (h, k). | PROVED (beta = 0, eta h < 1) |
| E1(a) | Exact window response dF_k = delta B_k (omega0_k + tau_k - w), where tau_k = (delta/2) sum c g^2 / sum c g. | PROVED (shared H, any beta, base and start) |
| E1(b) | Windows single-cross at (w, delta) iff w is not in W_bad(delta). They do so for every w iff omega_k is nonincreasing. | PROVED |
| E1(c) | Margin condition (General form, any F convex quadratic in lam: any beta, streams): if the first-order responses L_k have {k : L_k < 0} terminal and no window is marginal (0 < -L_k <= delta Q_k/2), then {k : dF_k < 0} = {k : L_k < 0} and the windows single-cross. Model M form: when every B_k > 0 (automatic under GD0/Step), marginal iff 0 < w - omega0_k <= tau_k. | PROVED (repaired: B_k > 0 and the terminal hypothesis are now stated) |
| E1(d) | Size and location of the flip set (under E2's hypotheses): \|W_bad(delta)\| <= TV+(tau) = (delta/2) TV+(gbar); if gbar is unimodal this is further <= (delta/2) max g (false without unimodality, R2). Every bad w lies within tau of a linear threshold. For one direction with unimodal g it is the wedge delta g_1/2 < w - y_R <= delta g_max/2. | PROVED (summary chain repaired: the max-g bound needs unimodal gbar). Harness numbers (exact model computations): width 0.04 to 0.085 for one kappa, 0.016 to 0.035 for a log-uniform spectrum, 0 for c ~ 1/kappa |
| E2-L | Abel formula: y_R = lam_{R-1} + (y_0 - lam_0) P(h) - sum_s (lam_{s+1} - lam_s) Pi_s(h). | PROVED (beta = 0) |
| E2 | Base nonincreasing in time, and y_0 - lam_0 >= 0 nonincreasing in h, together give single crossing for every w. | PROVED (beta = 0, eta h < 1, shared H) |
| E2-R | Reversal: equal starts below a constant base give help -> hurt only. | PROVED |
| E2-S | Starts produced by a drifting collinear stream satisfy E2's hypothesis. | PROVED (collinear optima, beta = 0). Its "Example" is repaired: it needs equal replay weights pi, or more generally sbar_k nondecreasing |
| E2-X | The equal-start or ordered-start hypothesis cannot be dropped: the review's example (y_0 increasing in h) and a returning stream (s = 0, 2, 1.2) both fail. | FAILED outside the hypotheses (explicit counterexamples) |
| E3 | Single crossing survives an increasing (ramp) base. | **FAILED**. Explicit counterexample at w = 2/3 (hurts, helps, hurts). For a log-uniform spectrum with equal c, the failure band is w in (0.591, 0.740] (MNIST) or (0.586, 0.697] (CIFAR). With c ~ 1/kappa the band is about 0.004 wide or empty (beta = 0). At beta = 0.9 the band's upper end depends on the spectrum top (0.733 vs 0.794 on MNIST). Nonincreasing bases are covered by E2 at beta = 0 only: at beta = 0.9, with the spectrum reaching the stability limit, the reversed ramp also fails (w in about [0.2335, 0.2500], MNIST, equal c). |
| E4(a) | Exact multi-task stream (shared H, collinear drifting optima, beta = 0, the same lr in every phase): the response summed over phases at the same in-task step single-crosses hurts -> helps, for **every** choice of objective weights. | PROVED UNDER ASSUMPTION (collinear drifting optima) |
| E4(b) | Boundary-sum approximation (each boundary its own model M, any w_k): single crossing (i) if the gaps are proportional across boundaries and every y_ik is nonincreasing in h, or (ii) if all boundaries share the same final positions y_i, y_i is nonincreasing in h, and the effective weight wbar_i is nondecreasing in h. (ii) is a separate case, not a generalization of (i). | PROVED (repaired: "y_i nonincreasing" added to (ii); "more generally" dropped) |
| E4(c) | Summed response single-crosses in general. | FAILED: explicit counterexample with non-proportional gaps; 6/200 returning-collinear and 19/200 random-optima streams violate it |
| E5 | Momentum: with constant base and y_0 = 1, u_0 = 0, single crossing holds for any beta whenever (K+) holds (which gives B > 0): kernels positive and TP2 in h, and free response nonincreasing in h. | PROVED UNDER ASSUMPTION (K+) |
| E5-K | (K+) at beta = 0.9 in the overdamped regime (kappa <= 31.6 MNIST, <= 13.2 CIFAR). | PROVED UNDER ASSUMPTION (OD), via pillar C C1-C2 (originally CONJECTURE WITH NUMERICAL SUPPORT: 300-curvature grids; 0/600 random violations; written before pillar C existed). Consistency fix (integration, 2026-11-18): relabeled after reading C1-C2; see the note under E5 "Status of (K+)". |
| E5-F | Single crossing at beta = 0.9 outside the overdamped regime. | FAILED (MNIST 2/300 cases at kappa 1 to 146 and 38/300 at kappa 1 to 1000; CIFAR 55/300 and 126/300) |
| E6 | Non-shared Hessians (model2): only a probe. | Numerical observation only: 0 to 4 of 150 violations at beta = 0; 0/150 at beta = 0.9 (overdamped) |

---

## 1. Model and assumptions

Model M2 (`MODEL2.md`) specialized as follows. Each assumption is named and used by name below.

- **(Q) Quadratic tasks.** `L_j(theta) = 1/2 (theta - opt_j)^T H_j (theta - opt_j)`.
- **(S) Shared Hessian.** `H_j = H` for every task, symmetric positive definite, with eigenpairs (h_i, e_i).
  E0 to E5 assume (S). E6 drops it and is numerical only.
- **(E) Expected gradients.** No minibatch noise. No finite buffer.
- **(Mix) Replacement replay.** The gradient is `lam_t g_old + (1 - lam_t) g_new`. g_old uses the
  pi-mixture of the old pool. Under (S) it equals `H(theta - abar)` with `abar = sum pi_j opt_j`.
- **(GD0) beta = 0** (plain gradient descent) for every proof except E1(a), E1(c)-general and E5. E5
  allows any beta, under assumption (K+).
- **(Step) `eta_t h_i < 1` for every step t and direction i.** This makes every factor `1 - eta_t h` lie in
  (0, 1). T1 Prop A needs it only for t >= 1. The Abel identity (Lemma E2-L) is algebraic and does not need (Step);
  Theorem E2 needs (Step) at every t, including t = 0, for the positivity and monotonicity of P(h) and Pi_s(h).
- **(W) Objective.** One boundary: `F = w L_old + (1 - w) L_new`. Streams: `F = sum_j w_j L_j` with any
  w_j >= 0 and W = sum w_j > 0.

**Reduction (MODEL.md).** Under (S), at one boundary, direction i has normalized position
`y = (theta - b)_i / Delta_i`, with 0 the new optimum and 1 the old. Its weight is `c_i = h_i Delta_i^2`.
The objective is `F = 1/2 sum_i c_i (y_{R,i} - w)^2 + const`. Write `x_t = eta_t h` and use the T1 kernel
`G_h(s)`. Under (GD0), `G_h(s) = x_s Pi_s(h)` with `Pi_s(h) = prod_{t=s+1}^{R-1} (1 - x_t)`, for
s = -1..R-1. So Pi_{R-1} = 1 and Pi_{-1} = P(h) = prod_{t=0}^{R-1} (1 - x_t). The first-order response is
`D(s) = sum_i c_i (y_{R,i} - w) G_i(s)` (T1 Thm 1(c)).

**Windows.** W_1, ..., W_K are consecutive blocks of steps, with every step of W_k before every step of
W_{k+1}. A window perturbation adds `delta > 0` on W_k. Its response is
`dF_k(delta) = F(lam + delta 1_{W_k}) - F(lam)`. The window mass is `g_ik = sum_{s in W_k} G_i(s)`.

**Sign conventions.** "Hurts" means the change in loss is > 0 and "helps" means < 0. Accuracy is any strictly
decreasing function of F. For window responses at a fixed base, a strictly decreasing map preserves every sign
here, because each comparison is with the same base point F(lam). So the sign statements transfer to accuracy
without T1's assumption (L).

A sequence x_k is **single-crossing (hurts -> helps)** if `{k : x_k < 0}` is a terminal segment (possibly
empty or everything). In words, once replay helps, it helps at every later index. The reversed property
(help -> hurt) means `{k : x_k > 0}` is a terminal segment.

**TP2.** Order directions by curvature, h_1 <= ... <= h_n. A positive family K_i(k) is TP2 if
`K_j(k')/K_i(k') >= K_j(k)/K_i(k)` whenever i < j and k < k'. Faster directions put relatively more weight
later. T1 Prop A proves this for G under (GD0) and (Step). Equal curvatures give identical kernels, so the
ratio is 1.

---

## 2. Statements and proofs

### E0. Abstract single crossing

**Setting.** K_i(k) > 0 is TP2 on an ordered index set, and b_i >= 0 are weights, not all zero.

**(a) Statement.** Let the coefficients a_i be sign-ordered: there is an m with a_i >= 0 for i <= m and
a_i <= 0 for i > m. Then `S(k) = sum_i a_i K_i(k)` satisfies the following for every k < k':
S(k) <= 0 implies S(k') <= 0, and S(k) < 0 implies S(k') < 0. So S single-crosses hurts -> helps.

*Proof.* If m = 0 or m = n, every a_i has one sign and so does S. Otherwise fix k < k' and set
`q_i = K_i(k')/K_i(k) > 0`. TP2 says q_i is nondecreasing in i.
- For i <= m: a_i >= 0 and q_i <= q_m, so `a_i q_i <= a_i q_m`.
- For i > m: a_i <= 0 and q_i >= q_m, so `a_i q_i <= a_i q_m` again.

Multiply by K_i(k) > 0 and sum over i:
`S(k') = sum a_i q_i K_i(k) <= q_m sum a_i K_i(k) = q_m S(k)`, with q_m > 0. QED

(T1 Prop B's proof is this argument with K = G and a_i = c_i (y_{R,i} - w). Its ρ is a different but
equivalent choice.)

**(b) Statement.** Let φ_i be nonincreasing in i (ties in h are merged; see the remark below). Set
`B(k) = sum b_i K_i(k) > 0` and `omega(k) = sum_i b_i K_i(k) φ_i / B(k)`. Then omega(k) is nonincreasing
in k. Consequently `S_w(k) = sum b_i K_i(k)(φ_i - w) = B(k)(omega(k) - w)` single-crosses hurts -> helps
for every real w. If φ is nondecreasing, omega is nondecreasing and every S_w single-crosses help -> hurt.

*Proof.* Fix k < k'. Let p(i) = b_i K_i(k)/B(k) and p'(i) = b_i K_i(k')/B(k'). Both are probability vectors
with the same support I+ = {i : b_i > 0}. On I+ the ratio `r_i = p'(i)/p(i) = (B(k)/B(k')) q_i` is
nondecreasing in i.

*Step 1: p' dominates p.* Let `T(m) = sum_{i >= m} p(i)`, and define T' the same way from p'. We show
T'(m) >= T(m) for every m.
- If r_i >= 1 for every i >= m in I+, then `T'(m) = sum_{i >= m} r_i p(i) >= T(m)`.
- Otherwise some i >= m has r_i < 1. Since r is nondecreasing, r_j < 1 for every j < m. Then
  `sum_{j<m} p'(j) <= sum_{j<m} p(j)`, so `T'(m) = 1 - sum_{j<m} p' >= 1 - sum_{j<m} p = T(m)`.

*Step 2: Abel summation.* `sum_i p(i) φ_i = φ_1 + sum_{m=2}^n (φ_m - φ_{m-1}) T(m)`. This holds because
`sum_{m=2}^{i} (φ_m - φ_{m-1}) = φ_i - φ_1` and T(1) = 1. So
`omega(k') - omega(k) = sum_{m>=2} (φ_m - φ_{m-1}) (T'(m) - T(m)) <= 0`: the first factor is <= 0 and
the second is >= 0.

*Step 3.* Since B > 0, `S_w(k) < 0` iff `omega(k) < w`. The set {k : omega(k) < w} is a terminal segment
because omega is nonincreasing. The nondecreasing case follows by symmetry. QED

*Ties.* Directions with equal h have equal kernels. Merging them gives one direction with weight
sum b_i and value equal to their b-weighted mean of φ. That mean lies between the neighbours' values when
"h_i < h_j implies φ_i >= φ_j" holds.

**(c) Statement (exact failure set).** Let B(k) > 0 and let omega be any sequence. S_w fails to single-cross
hurts -> helps exactly when

    w in W_bad = union_{k<k'} (omega(k), omega(k')] = union_{j : omega(j) < omega(j+1)} (omega(j), omega(j+1)],

and `|W_bad| <= sum_j (omega(j+1) - omega(j))^+`. In particular, S_w single-crosses for every w iff omega is
nonincreasing.

*Proof.* Failure means some k < k' has S_w(k) < 0 <= S_w(k'), that is, omega(k) < w <= omega(k'). This
gives the first union.
- The second union is contained in the first: take the pair (j, j+1).
- The first is contained in the second: if omega(k) < w <= omega(k'), let j be the largest index in
  [k, k'-1] with omega(j) < w. Such a j exists because j = k qualifies. By maximality, omega(j+1) >= w
  (if j+1 = k' this is the hypothesis). So w lies in (omega(j), omega(j+1)] and that is an up-step.

The measure bound is subadditivity over the up-step intervals. QED

### E1. Finite windows

**Lemma E1-L (window kernels are TP2).** Assume (GD0) and (Step). Then g_h(k) > 0 and g_h(k) is TP2 in
(h, k).

*Proof.* Positivity holds because each G_h(s) > 0 (T1 Prop A). For h < h' and k < k':

    g_{h'}(k') g_h(k) - g_{h'}(k) g_h(k') = sum_{s in W_{k'}} sum_{t in W_k} [G_{h'}(s) G_h(t) - G_{h'}(t) G_h(s)].

Every s in W_{k'} exceeds every t in W_k. TP2 of G (Prop A) gives `G_{h'}(s)/G_h(s) >= G_{h'}(t)/G_h(t)`,
so each bracket is >= 0. QED

**E1(a) Statement (exact window response).** Assume model M ((Q), (S), (E), any beta, any base lam, any start
(y_0, u_0)). Then for every window k and every real delta,

    dF_k(delta) = delta sum_i c_i g_ik (ybar_ik - w),    ybar_ik = y_{R,i} + (delta/2) g_ik,

and, when `B_k = sum_i c_i g_ik != 0`,

    dF_k(delta) = delta B_k (omega_k - w),   omega_k = omega0_k + tau_k,
    omega0_k = sum c_i g_ik y_{R,i} / B_k,   tau_k = (delta/2) sum c_i g_ik^2 / B_k.

ybar_ik is the final position of direction i under half the dose. omega0_k is the first-order window
threshold. tau_k is half the dose times the (c g)-weighted mean window mass.

*Proof.* Apply T1 Thm 1(b) (exact for any beta) with perturbation d = delta 1_{W_k}. Then
`<G_i, d> = delta g_ik` and `sum_s D(s) d_s = delta sum_i c_i (y_{R,i} - w) g_ik`. Hence
`dF_k = delta sum_i c_i (y_{R,i} - w) g_ik + (delta^2/2) sum_i c_i g_ik^2`. Factor out delta c_i g_ik, then
divide and multiply by B_k. QED

**E1(b) Statement.** Assume (GD0) and (Step), and let delta > 0. Then B_k > 0, and the window responses
single-cross hurts -> helps at w iff w is not in `W_bad(delta) = union_{j: omega_j < omega_{j+1}} (omega_j, omega_{j+1}]`.
This holds for every w iff omega_k is nonincreasing. Under E2's hypotheses, omega0_k is nonincreasing.

*Proof.* B_k > 0 by E1-L. Apply E0(c) to the sequence omega_k. For the last claim, y_{R,i} is nonincreasing in
h (E2), the window kernels are TP2 (E1-L), and E0(b) applies with K = g, b = c and φ = y_R. QED

**E1(c) Statement (margin condition).** Let delta > 0.

*General form.* Let F be any convex quadratic function of the schedule. This includes model M at any beta,
and any shared-H stream, where theta_end is jointly affine in all lam. Then
`dF_k(delta) = delta L_k + (delta^2/2) Q_k` with Q_k >= 0. Call window k *marginal* if `0 < -L_k <= delta Q_k / 2`.
If no window is marginal, then {k : dF_k < 0} = {k : L_k < 0}. If, in addition, {k : L_k < 0} is a terminal
segment (the first-order responses single-cross), then the window responses single-cross. (The helps-sets agree;
the signs need not agree elsewhere: L_k = 0 < Q_k gives dF_k > 0.) Without the terminal hypothesis the
conclusion fails: the E3 ramp case with delta = 1e-4 has no marginal window and windows `+---------++` (check R1b).

*Model M form (requires B_k > 0).* In model M, `L_k = B_k (omega0_k - w)` and `Q_k = sum_i c_i g_ik^2`, so
`delta Q_k / 2 = B_k tau_k`. In general window k is marginal iff `0 < B_k (w - omega0_k) <= B_k tau_k`. When
B_k > 0 this is `0 < w - omega0_k <= tau_k(delta)`. In words: the c g-weighted mean deficit (w - y_R) of the
directions the window acts on is positive but at most half the displacement that the dose produces in them.
B_k > 0 holds under (GD0) and (Step) (E1-L) and under (K+) (E5). At beta > 0 without (K+) a window mass sum
can be negative, and the B_k-free test is then wrong (check R1: MNIST cosine, beta = 0.9, one direction with
kappa = 3306, c = 1, base 0.3, y_0 = 1, u_0 = 0, delta = 0.3, window 11 of 12 has B_11 = -0.00914; at
w = 0.299305, L_11 = -6.4e-6 but the exact dF_11 = +1.9e-6; the General test calls it marginal, the B_k-free
test does not).

*Proof.* Q_k >= 0 and delta > 0. If L_k >= 0, then dF_k >= 0. If L_k < 0, then dF_k < 0 iff
`-L_k > delta Q_k / 2`, which is the non-marginal case. So when no window is marginal, dF_k < 0 iff L_k < 0, and
a terminal {L_k < 0} gives a terminal {dF_k < 0}. For the Model M form, substitute and divide by B_k > 0. QED

**E1(d) Statement (size and location of the flip set).** Assume E2's hypotheses and delta > 0.

1. Size: `|W_bad(delta)| <= sum_j (tau_{j+1} - tau_j)^+ = (delta/2) TV+(gbar)`, where
   `gbar_k = sum c g_k^2 / sum c g_k` lies in [min_i g_ik, max_i g_ik]. If gbar is unimodal this is
   `(delta/2)(max gbar - gbar_1) <= (delta/2) max_{i,k} g_ik`.
2. Location: every w in W_bad satisfies `0 < w - omega0_{j+1} <= tau_{j+1}` for some j. That is, window j+1
   is marginal.
3. One direction with unimodal window masses g_1 < ... < g_p > ... > g_K:
   `W_bad(delta) = (y_R + delta g_1/2, y_R + delta g_p/2]`. In the (w, delta) plane the flip region is the
   wedge `delta g_1/2 < w - y_R <= delta g_max/2`.

*Proof.*
1. omega0 is nonincreasing (E1(b)), so
   `(omega_{j+1} - omega_j)^+ = (omega0_{j+1} - omega0_j + tau_{j+1} - tau_j)^+ <= (tau_{j+1} - tau_j)^+`.
   Sum and use E0(c).
2. If w is in (omega_j, omega_{j+1}], then `omega0_{j+1} <= omega0_j <= omega_j < w <= omega_{j+1} = omega0_{j+1} + tau_{j+1}`.
3. With one direction, omega0_k = y_R for all k and tau_k = delta g_k / 2. The up-steps are exactly
   j < p, and their intervals chain into (y_R + delta g_1/2, y_R + delta g_p/2]. QED

**Answer to target (1).** The flip region is not measure zero. For a fixed delta it is an interval of w of
length O(delta g_max), and it shrinks linearly as delta -> 0. It sits just above the first-order window
thresholds omega0: those windows' linear help is smaller than the quadratic penalty.
- For directions that equilibrate within the task (y_R ~ lam0 under a constant base), the region sits
  just above lam0.
- The review's case (kappa = 100, base 0.3, delta = 0.3, 12 windows, beta = 0, y_R = 0.300000) gives exactly
  W_bad = (0.30000, 0.36007] with the cosine run to floor 0 (`m1.cosine(1200, 0.01, 0)`, as in the check
  script). With the harness floor 1e-4 it is (0.30000, 0.35368] (check R3). The review's w = 0.31001 lies
  inside both.
- With a spread of curvatures, slower directions raise omega0 in the windows where tau rises, so the band
  moves up: (0.349, 0.365] at base 0.3 (width 0.016).
- When the weight sits in slow directions (c ~ 1/kappa), the band is empty: omega0 falls faster than tau
  rises.

### E2. Unequal starts and non-constant bases (beta = 0)

**Lemma E2-L.** Assume (GD0) and any lam and y_0. Then

    y_R(h) = lam_{R-1} + (y_0 - lam_0) P(h) - sum_{s=0}^{R-2} (lam_{s+1} - lam_s) Pi_s(h).

*Proof.* By T1 Thm 1(a,d), `y_R = P y_0 + sum_s G(s) lam_s`, since y_R^free = P y_0. Because
`Pi_{s-1} = (1 - x_s) Pi_s`, we have `G(s) = x_s Pi_s = Pi_s - Pi_{s-1}`. Summation by parts,
`sum_{s=0}^{N} a_s (b_s - b_{s-1}) = a_N b_N - a_0 b_{-1} - sum_{s=0}^{N-1} (a_{s+1} - a_s) b_s`, is proved
by induction on N:
- N = 0 is the identity.
- Going from N to N+1 adds `a_{N+1}(b_{N+1} - b_N)` to both sides.

Use a = lam, b = Pi, N = R-1, Pi_{R-1} = 1 and Pi_{-1} = P. QED

**Theorem E2.** Assume (Q), (S), (E), (GD0), (Step) and the following:
- (i) the base is nonincreasing in time: lam_{s+1} <= lam_s (a constant base qualifies);
- (ii) the starts satisfy y_{0,i} >= lam_0, and h_i < h_j implies y_{0,i} >= y_{0,j}.

Then y_{R,i} is nonincreasing in h_i. For every w:
- D(s) single-crosses hurts -> helps;
- its threshold omega(s) is nonincreasing;
- the first-order window sums single-cross;
- the finite windows behave as in E1(b) to E1(d).

*Proof.* Each factor `1 - eta_t h` lies in (0, 1) by (Step) and is nonincreasing in h. So Pi_s(h) and
P(h) are positive and nonincreasing in h. In Lemma E2-L:
- `-(lam_{s+1} - lam_s) Pi_s = (lam_s - lam_{s+1}) Pi_s` is a nonnegative constant times a nonincreasing
  function;
- for h_i < h_j, `(y_{0,i} - lam_0) P(h_i) >= (y_{0,j} - lam_0) P(h_j) >= 0`, a product of two nonnegative
  nonincreasing factors.

So y_R is nonincreasing. Then E0(b) with K = G (positive and TP2 by Prop A), b = c and φ = y_R gives the
claims about D. E1-L and E0(b) give the window claims. QED

T1 Prop B is the special case lam constant, y_0 = 1.

**Proposition E2-R (reversal).** Assume (GD0), (Step), a constant base lam_0 and equal starts y_0 < lam_0.
Then y_R is nondecreasing in h, and for every w the set {s : D(s) > 0} is a terminal segment: help -> hurt,
never the reverse. If omega(0) < omega(R-1), then every w in (omega(0), omega(R-1)) gives exactly one change,
from help to hurt.

*Proof.* `y_R = lam_0 + (y_0 - lam_0) P(h)` is a negative constant times a nonincreasing function, plus a
constant, so it is nondecreasing. Apply the nondecreasing case of E0(b). QED

**Corollary E2-S (starts produced by a drifting stream).**

*Setting.* Assume (S), (GD0) and (Step) along the whole stream. Optima are collinear:
`opt_j = o + s_j u`. The stream starts at opt_0, and phase k replays a pool with mean position sbar_k. In
eigendirection i, `theta_i(t) = o_i + sigma(t) u_i`. Here sigma (the same recursion for every direction with
the same h) follows `sigma_{t+1} = (1 - x_t) sigma_t + x_t T_t`, with target `T_t = s_k + lam_t (sbar_k - s_k)`
in phase k.

*Derivation.* The mixed gradient is `H(theta - [lam abar + (1 - lam) opt_k])` and
`abar = o + sbar_k u`.

*Hypothesis (DS), drifting.*
- (i) s_k > sbar_k in the current phase k;
- (ii) along all earlier steps, s_0 <= T_0 <= T_1 <= ... (targets nondecreasing in global time);
- (iii) every earlier target is <= T_0^{(k)}, the current phase's first target.

*Conclusion.* The current-phase starts `y_0(h) = (sigma(h) - s_k)/(sbar_k - s_k)` satisfy hypothesis (ii) of
Theorem E2. If the current base is also nonincreasing, the last phase's D single-crosses for every objective
weighting.

*Proof.*
1. *sigma is a convex combination.* Unrolling, `sigma(h) = q_h(-1) s_0 + sum_t q_h(t) T_t` with
   `q_h(-1) = prod_t (1 - x_t)` and `q_h(t) = x_t prod_{u>t} (1 - x_u)`. These are positive and sum to 1 by
   telescoping.
2. *TP2 in (h, t).* Consecutive ratios are increasing in h:
   - `q_h(t+1)/q_h(t) = eta_{t+1} / (eta_t (1 - eta_{t+1} h))`;
   - `q_h(0)/q_h(-1) = x_0/(1 - x_0)`.

   So q is TP2 in (h, t) with the start as the earliest atom.
3. *sigma is nondecreasing in h.* The sequence (s_0, T_0, T_1, ...) is nondecreasing, so E0(b) applies in
   its nondecreasing form.
4. *Ordered starts.* Since sbar_k - s_k < 0, y_0 is nonincreasing in h.
5. *Starts at or above the base.* `y_0 - lam_0 = (sigma - T_0^{(k)})/(sbar_k - s_k) >= 0`, because sigma is
   a convex combination of numbers <= T_0^{(k)}.
6. *The objective is model M.* `F = sum_j w_j L_j` equals `1/2 sum_i c_i (y_i - y*)^2` + const, with
   `c_i = W h_i u_i^2 (sbar_k - s_k)^2` and `y* = (s* - s_k)/(sbar_k - s_k)`, where `s* = sum w_j s_j / W`.
   This is model M with w = y*, and Theorem E2 holds for every w. QED

*Example (repaired).* Increasing positions s_0 < s_1 < ... with one constant base lam in [0, 1) for all phases
and **replay pools whose means sbar_j are nondecreasing in j** satisfy (DS): (i) sbar_j is a pi-mean of earlier
positions, so sbar_j < s_j; (ii)-(iii) `T^{(j)} = (1 - lam) s_j + lam sbar_j` is increasing in j and
T^{(1)} >= s_0. Equal replay weights pi (sbar_j = mean of s_0..s_{j-1}) qualify, because the running mean of an
increasing sequence is nondecreasing. This covers equally spaced drift s_j = j. Without the sbar condition the
example fails: s = (0, 1, 1.1, 1.2), lam = 0.5, pi^(2) equal and pi^(3) = (1, 0, 0) give targets
0.5, 0.8, 0.6 (check R4). No single-crossing failure from this was found (0/400 random unequal-pi streams in the
review), but the corollary does not cover it.

**E2-X (the hypotheses are needed).** Both are explicit and checked.
1. *The review's example.* Cosine with R = 120, eta_0 = 1, floor 0.01; h = (0.0012, 0.0718, 0.3543);
   y_0 = (-0.395, 0.435, 0.883), which increases in h and is below lam_0 = 0.623; w = 0.231;
   c = (75.3, 61.6, 2.03). D goes help -> hurt (12-window signs `-+++++++++++`). With c = (1, 1, 1) the signs
   are the same (check R5).
2. *A returning collinear stream.* Positions s = (0, 2, 1.2), so the third task lies between the first two;
   lam_0 = 0.3; cosine with R = 150, eta_0 = 1, floor 0.01; H = diag(0.0014, 0.0319, 0.5); weights
   (0.3, 0.38, 0.32). The last-phase starts are y_0 = (5.295, -0.393, -1.000). They are ordered, but the fast
   directions start below lam_0, so (DS)(iii) fails. D by 12 windows is `++----++++++`: hurts, helps, hurts.

*Boundary attacks* (600 random cases each, with w scanned):
- one adjacent inversion of y_0: 3/600 cases violate;
- one +0.05 up-step in the base: 9/600;
- the fastest start 0.05 below lam_0: 0/600 (the violation needs a larger deficit, as in the returning stream).

*Generic random-optima streams* (not collinear): the summed response violates single crossing in 19/200
cases (E4(c)).

### E3. A ramp base (target 3)

**Statement.** For an increasing base, y_R(h) need not be monotone. Lemma E2-L contains the term
`-sum (lam_{s+1} - lam_s) Pi_s(h)`, which is *increasing* in h when the base rises. So single crossing does
**not** survive a ramp base in general.

*Counterexample (exact, checked).* MNIST schedule (cosine 0.01 -> 1e-4, R = 1200), beta = 0, ramp 0.2 -> 0.8,
y_0 = 1, three directions with kappa = h eta_0 R = (0.5, 6, 1000) and c = (1, 1, 1), w = 2/3. Then
y_R = (0.8638, 0.5068, 0.7647), and D by 12 windows is `+---------++` (+ = hurts): two sign changes, hurts,
helps, hurts. With beta = 0.9 (kappa in the effective-lr convention) the pattern is the same.

*Mechanism.*
- Slow directions barely move (y_R ~ 1).
- Directions with kappa ~ 6 equilibrate early to the low early ratio, then freeze as the lr decays
  (y_R ~ 0.51).
- Fast directions track the ramp up to about 0.77.

Under a ramp, y_R(kappa) dips: minimum 0.507 at kappa ~ 6 (MNIST), 0.503 (CIFAR); the fastest directions
end at 0.77 (MNIST) and 0.73 (CIFAR). By E0(c), the step responses fail to single-cross exactly for w in the
band between the low thresholds of mid-task steps and the higher threshold of the last steps.

*Size of the failure band* (derivative, exact model computation; spectrum: 120 log-uniform kappa from 0.1 to a
top kappa_max). At beta = 0, kappa = h eta_0 R and kappa_max = 0.99 R (just inside eta_0 h < 1). At beta = 0.9,
kappa is the effective-lr convention kappa = h eta_0 R/(1 - beta); the heavy-ball stability limit
eta_0 h < 2(1 + beta) is kappa = 2(1 + beta) R/(1 - beta) (45600 MNIST, 19000 CIFAR).

| setting | kappa_max | equal c | c ~ 1/kappa |
|---|---|---|---|
| MNIST, beta = 0 | 0.99 R | (0.591, 0.740] | (0.706, 0.710] |
| CIFAR, beta = 0 | 0.99 R | (0.586, 0.697] | empty |
| MNIST, beta = 0.9 | 1000 | (0.587, 0.733] | (0.705, 0.708] |
| CIFAR, beta = 0.9 | 1000 | (0.577, 0.715] | (0.698, 0.700] |
| MNIST, beta = 0.9 | 0.999 x limit | about [0.588, 0.795] | about [0.706, 0.732] |
| CIFAR, beta = 0.9 | 0.999 x limit | about [0.578, 0.771] | about [0.699, 0.716] |

The last two rows are from a w-grid of spacing 5e-4 (check R6) and agree with the review. The earlier version
said "to the stability limit" for the beta = 0.9 rows, which was wrong: those rows stop at kappa = 1000. At
beta = 0.9 the upper end of the band depends on how close the spectrum comes to the stability limit, where the
kernels are strongly underdamped.

The band contains w = 2/3, the k = 2 weight, when the weight is spread evenly over curvatures. It is
negligible when slow directions dominate.

*What survives.*
- Any nonincreasing base at beta = 0: Theorem E2, PROVED. This includes the reversed ramp 0.8 -> 0.2 and
  step-downs; the band is empty in the beta = 0 settings above and in the beta = 0.9 settings with
  kappa_max = 1000. It is **not** empty at beta = 0.9 when the spectrum reaches the stability limit: MNIST,
  reversed ramp, equal c, y_0 = 1 fails single crossing for w in about [0.2335, 0.2500] (check R6; the review
  found the failure present from a top kappa of 22800 and absent at 4560). This does not contradict E2, which
  needs beta = 0; it is the E5-F mechanism (negative kernel lobes).
- For any base, E0(a) still applies whenever the residuals are sign-ordered in h. That is the operational
  test: no direction that ends below w may be faster than one that ends above w.

*Reading.* Under a ramp base, replay added in the last steps over-shoots the fast directions, which end above
w. So late marginal replay can hurt again. This is T2's "late but not last" seen in the response curve.

### E4. Multi-task streams (target 4)

**E4(a) Theorem (exact stream).**

*Hypotheses.*
- (Q), (S), (E), (GD0), (Step), collinear optima `opt_j = o + s_j u`, start at opt_0;
- the same lr schedule eta (length R) in every phase k = 1..K-1;
- (DS) for the whole stream: s_k > sbar_k in every phase, and the global target sequence starting from s_0 is
  nondecreasing (for example, constant bases with increasing positions);
- any objective weights w_j >= 0 with W = sum w_j > 0.

*Statement.* Let `S(s) = sum_{k=1}^{K-1} dF/dlam_s^{(k)}`: the first-order response to extra replay at
in-task step s of every phase. Then

    S(s) = - sum_i b_i M(h_i) (sigma_i - s*) G_{h_i}(s),
    b_i = W h_i u_i^2,  M(h) = sum_{k=1}^{K-1} (s_k - sbar_k) P(h)^{K-1-k} > 0,  s* = sum w_j s_j / W,

where u_i is the eigen-coordinate of u and sigma_i is the final position. S single-crosses hurts -> helps for
every choice of weights.

*Proof.*
1. *Response of the final position.* Raising lam_s^{(k)} moves the phase-k target at step s by
   `(sbar_k - s_k)` along u. Under (GD0), direction i's final sigma moves by
   `(sbar_k - s_k) G_{h_i}(s)` at the end of phase k. Each of the K-1-k later phases multiplies a displacement
   by P(h_i), its persistence; it is the same factor in every phase because the lr is the same.
2. *Gradient of F.* `F = 1/2 sum_i h_i u_i^2 sum_j w_j (sigma_i - s_j)^2`, so
   `dF/dsigma_i = W h_i u_i^2 (sigma_i - s*)`.
3. *Chain rule.* Summing over k gives the displayed formula.
4. *Sign ordering.* By step 3 of the proof of E2-S, sigma_i is nondecreasing in h. So the coefficient
   `a_i = b_i M(h_i)(s* - sigma_i)` is nonnegative for slow directions and nonpositive for fast ones. E0(a)
   applies. QED

The checks confirm the closed form against model2's costate to 3.2e-14 and find 0/150 violations with random
weights.

*Finite windows in the stream.* F is a convex quadratic in all the lam jointly, so E1(c)-general applies.
Flips need a marginal window. With +0.3 in the same window of every phase (12 windows), 3/150 drifting
streams flip.

**E4(b) Proposition (boundary-sum approximation, with w_k = k/(k+1) or any w_k).**

*Setting.* Each boundary k is its own model M with weights c_ik, final positions y_ik and weight w_k. All
boundaries share one lr schedule and so share the kernels G_i. The summed response is
`S(s) = sum_i A_i G_i(s)` with `A_i = sum_k c_ik (y_ik - w_k)`.

*Statement.*
- (i) If c_ik = gamma_k c_i (proportional gaps) and every y_ik is nonincreasing in h (for example, each
  boundary satisfies Theorem E2), then S single-crosses hurts -> helps for any (w_k).
- (ii) If every boundary has the same final positions y_i (for example, all idealized with y_0 = 1 and the
  same constant base), then `A_i = C_i (y_i - wbar_i)` with `C_i = sum_k c_ik` and
  `wbar_i = sum_k c_ik w_k / C_i`. In that case S single-crosses whenever **y_i is nonincreasing in h** (for
  example, Theorem E2's hypotheses) and wbar_i is nondecreasing in h.

(ii) is not a generalization of (i): it needs identical y across boundaries, which (i) does not. Without
"y_i nonincreasing", (ii) fails: identical y = (0.8638, 0.5068, 0.7647) from the E3 ramp case, c_ik = 1/2,
w_k = 2/3 (wbar constant) give S by 12 windows `+---------++` (check R7).

*Proof.*
- (i) `A_i = c_i sum_k gamma_k (y_ik - w_k)` is c_i times a nonincreasing function of h, so it is
  sign-ordered. Apply E0(a).
- (ii) y_i is nonincreasing and wbar_i is nondecreasing, so y_i - wbar_i is nonincreasing and C_i > 0; hence
  A is sign-ordered. Apply E0(a). QED

**E4(c) Counterexample (non-proportional gaps).** Boundaries k = 1 (w = 1/2) and k = 9 (w = 9/10).
Boundary 1 loads the slow and fast directions, and boundary 9 loads the middle one, so
wbar = (0.5, 0.9, 0.5) at kappa = (0.5, 3, 1000). Base 0.7, y_0 = 1, MNIST schedule, beta = 0. Then
y = (0.933, 0.766, 0.700), the coefficients are (+0.433, -0.134, +0.200), and S by 12 windows is
`+++-------++`.

With a base <= 1/2, a pattern like this cannot start at the fast end. A fully equilibrated fast direction ends
at lam_0 <= 1/2 <= wbar, so its coefficient is <= 0.

*Exact streams outside (DS)* (numerical): the summed response violates single crossing in 6/200
returning-collinear streams and in 19/200 streams with random (non-collinear) optima.

### E5. Momentum (target 5)

**Theorem E5 (conditional).** Assume (Q), (S), (E), any beta, a constant base lam_0 < 1, and equal starts
(y_0, u_0) = (1, 0). Assume also:

**(K+)** For the schedule and the curvatures present, G_h > 0, G is TP2 in (h, s), and the free response
P^beta(h) (y_R from (1, 0) with lam = 0) is nonincreasing in h.

Then:
- D single-crosses hurts -> helps for every w;
- omega(s) is nonincreasing;
- if the window masses are also TP2, E1(b) to E1(d) hold.

*Proof.* With lam constant, the pair (y - lam_0, u) follows the homogeneous heavy-ball recursion. So
`y_R = lam_0 + (1 - lam_0) P^beta(h)`, which is nonincreasing by (K+). Apply E0(b). Window masses are TP2
whenever G is, by the proof of E1-L, which does not use beta. They are positive because G is, so every B_k > 0
and the window threshold form (E1(b), E1(c) Model M form) applies. QED

**Status of (K+) at beta = 0.9.** Pillar C's defect bound (`pillars/C/THM.md`) did not exist when this was
written; only `pillars/C/checks/c_lib.py` was present. So the status is numerical only.
- On 300-curvature grids covering the overdamped regime eta_t h <= (1 - sqrt beta)^2 (kappa <= 31.6 on MNIST,
  <= 13.2 on CIFAR), every kernel is positive, every adjacent pair is TP2, and the free response is strictly
  decreasing.
- Random tests in that regime (2 to 6 directions, random c, lam_0, w): 0/300 violations on MNIST and 0/300 on
  CIFAR. The same holds with a small carried velocity, u_0 ~ N(0, 0.01^2) in normalized units, a case the
  theorem does not cover: 0/300 on each.

Label (original, before pillar C): CONJECTURE WITH NUMERICAL SUPPORT.

*Consistency fix (integration, 2026-11-18).* Relabeled **PROVED UNDER ASSUMPTION (OD), via pillar C C1-C2.**
Checked by reading `pillars/C/THM.md` C1, C2 and their proofs against (K+): (i) G_h > 0 is C1(c) under (OD-tail)
(beta in (0,1), eta_t h <= (1 - sqrt beta)^2 = x_- at every step, which is the kappa <= 31.6 MNIST /
<= 13.2 CIFAR regime, any lr); (ii) G TP2 in (h, s) is C2(A) (strict, all of [0, R-1] under (OD)); (iii) the
free response is nonincreasing in h: under (B-start) (constant base lam_0 < 1, y_0 = 1, u_0 = 0, exactly E5's
setting) y_R = lam_0 + (1 - lam_0) P_{-1}(h), strictly decreasing in h (C2(B) proof). The proved statement is
for beta in (0,1) and every curvature present overdamped at every step; it does not cover a nonzero carried
velocity u_0 (still only numerical: 0/300 violations), nor the non-overdamped regime (E5-F FAILED).

**Outside the overdamped regime the kernels have negative lobes (T1 Prop A), and single crossing fails**
(FAILED). Cases with some violating w, out of 300, per step and summed over 12 windows:

| schedule | kappa 1 to 146 | kappa 1 to 1000 |
|---|---|---|
| MNIST | 2 and 1 | 38 and 21 |
| CIFAR | 55 and 40 | 126 and 96 |

These rates are for w drawn in [0.3, 0.95]. Finite windows at beta = 0.9 (MNIST, base 0.3, delta = 0.3):
- kappa = 86: W_bad = (0.300, 0.355], width 0.055. Here B(s) changes sign, so the derivative threshold
  form does not apply.
- Log-uniform spectrum: (0.350, 0.363], width 0.013.

### E6. Probe without the shared Hessian (numerical only)

Setting: model2, H_o = H_n + eps ||H_n|| E with random symmetric E (non-commuting), start at a, constant base,
d = 5, R = 150. Violations of single crossing for D (out of 150):

| | eps = 0 | eps = 0.1 | eps = 0.3 | eps = 1 |
|---|---|---|---|---|
| beta = 0 (eta h <= 0.45) | 0 | 1 | 1 | 4 |
| beta = 0.9 (H_n overdamped) | 0 | 0 | 0 | 0 |

No kernel-sum form is available here (D(s) = q_s . delta_s is state-dependent). Nothing is proved.

---

## 3. Numerical check

Command, from `theory/`: `python3 pillars/E/checks/e_check.py`. It takes about 45 s, exits 0 and
prints `ALL CHECKS PASS`. Key lines:

```
[PASS] E0(b) omega(k) nonincreasing when phi nonincreasing in h (6 lr types, near-ties): 0/1500 violations
[PASS] E0(c) single crossing at w  <=>  w not in W_bad (brute force over w): 0/60000 mismatches
[PASS] E0(a) sign-ordered coefficients (+ on slow, - on fast) give single crossing: 0/1500
[PASS] E1(a) dF_k = delta B_k (omega0_k + tau_k - w) vs direct simulation (beta in 0,.5,.9,.99): max rel err 2.8e-11
[PASS] E1 Lemma: window masses positive and TP2 in (h, window): 0/1000
[PASS] E1(c) review example reproduced: window signs (+ = hurts): --------+++-
[PASS] E1(c) single direction, unimodal g: W_bad = (y_R + delta g_1/2, y_R + delta g_max/2]: ... W_bad = (0.30000, 0.36007] ... w = 0.31001 inside: True
[PASS] E1(c) window single crossing at (w, delta)  <=>  w not in W_bad(delta): 0/24000
[PASS] E1(d) no marginal window (w - omega0_k not in (0, tau_k]) => single crossing: 0/16539
[PASS] E1(d) |W_bad(delta)| <= upward variation of tau (under E2 hypotheses): 0/400
[PASS] E2 Lemma: y_R = lam_{R-1} + (y0 - lam0) P - sum (lam_{s+1} - lam_s) Pi_s: 4.2e-14
[PASS] E2 Thm: y_R nonincreasing / omega nonincreasing / D single crossing: 0/1500, 0/1500, 0/10500
[PASS] E2 reversal ...: 0/4800 violations; 2196/4800 cases show an actual help -> hurt crossing
[PASS] E2 Cor (drifting collinear stream): starts satisfy the hypothesis 0/150; last-phase D single crossing 0/150
[PASS] E2 returning stream s = (0, 2, 1.2) ...: D by 12 windows (+ = hurts) ++----++++++
[PASS] E3 counterexample ... ramp, w = 2/3 -> hurts, helps, hurts: ... +---------++; sign changes 2
[PASS] E3 MNIST/CIFAR beta=0 reversed ramp and constant 0.5: no w violates single crossing
[PASS] E4(a) closed form S(s) vs model2 costate: max rel err 3.2e-14; sigma nondecreasing 0/150; single crossing 0/150
[PASS] E4(c) boundary sum, proportional gaps, w_k = k/(k+1): single crossing: 0/600
[PASS] E4(c) counterexample, non-proportional gaps ...: D by 12 windows +++-------++
[PASS] E5 MNIST/CIFAR overdamped grid: G > 0, adjacent TP2, free response decreasing in h
[PASS] R1 E1(c): B_k < 0 at beta = 0.9 ...: window 11/12: B_k = g = -0.00914, y_R = 0.300000, L_k = -6.36e-06, exact dF_k = 1.86e-06; Model M test (no B>0) says marginal: False; General test says marginal: True
[PASS] R1b E1(c): no marginal window but first-order signs not terminal ...: marginal windows 0; window signs +---------++
[PASS] R2 E1(d): ... |W_bad| = 0.0359, TV+(tau) = 0.0703, (delta/2) max g = 0.0307
[info] R3 single kappa = 100 ... cosine floor 0 (as quoted): W_bad = (0.30000, 0.36007]; ... floor 1e-4 (harness): W_bad = (0.30000, 0.35368]
[PASS] R4 E2-S Example: unequal pi breaks (DS)(ii); equal pi keeps it: targets unequal pi [0.5 0.8 0.6], equal pi [0.5  0.8  0.95]
[PASS] R5 E2-X(1) with c = (1, 1, 1): still help -> hurt: D by 12 windows -+++++++++++
[PASS] R6 E3: reversed ramp at beta = 0.9, MNIST, spectrum to the stability limit, equal c: single crossing fails: violating w in [0.2335, 0.2500]
[PASS] R7 E4(b)(ii) without 'y_i nonincreasing': ... S by 12 windows +---------++
```

Random tests cover:
- six lr schedule types (cosine, constant, step, warmup-cosine, reversed cosine, random positive);
- 1 to 8 directions with curvatures over four decades up to the (Step) limit;
- c over six decades;
- near-ties in the starts;
- the boundary case where the fastest start equals the base;
- w scanned across the full range of final positions.

E1(a) is checked against direct forward simulation at beta in {0, 0.5, 0.9, 0.99} with random starts and
velocities. E2-S and E4 use `model2.stream` and `model2.grad_lam`. Every "info" line, which is a statement
outside the proofs, is listed in sections E2 to E6 above.

Flip sets in harness-like settings (E1(e) output, beta = 0, MNIST schedule, y_0 = 1, constant base,
delta = 0.3):

| spectrum | base 0.3, 12 windows | base 0.1, 6 windows | base 0.5, 6 windows |
|---|---|---|---|
| one kappa = 50 | (0.300, 0.343] | (0.100, 0.184] | (0.500, 0.584] |
| one kappa = 86 | (0.300, 0.353] | (0.100, 0.185] | (0.500, 0.585] |
| one kappa = 146 | (0.300, 0.356] | (0.100, 0.182] | (0.500, 0.582] |
| log-uniform 0.1 to 1000, equal c | (0.349, 0.365] | (0.184, 0.210] | (0.573, 0.608] |
| log-uniform, c ~ 1/kappa | empty | empty | empty |

For one kappa the E1(d) bound is attained exactly. For the spectrum it is loose by 2.6 to 3.5x (base 0.3:
0.057 vs 0.0167; base 0.1: 0.091 vs 0.026; base 0.5: 0.091 vs 0.035).

## 4. Comparison with data

The only comparison uses existing rows of `records/results.tsv`, the four MNIST response curves already used
by T1 (`checks/t1_data.py`):
- base 0.3 at 2%: `r_a4c361551fe8986d` ... `r_7a01e868abbb081d`;
- base 0.3 at 10%: `r_01f276f52ea57824` ... `r_1f8bfa24971917e9`;
- base 0.1: `r_0f7751c016df0159` ... `r_65b5ec10d382a891`;
- base 0.5: `r_71e9b10f77eb91bd` ... `r_c6bdc56db098a068`.

No constant was fitted in this pillar. The kappa values 50 to 146 in the flip-set table are T1's calibration
(1 constant, 12 points, argmax only).

- **Signs.** All four curves have at most one sign change of the means, from hurts to helps, and no
  CI-resolved helps-then-hurts pair (T1). E1 now says what a violation would have required: w inside
  W_bad(0.3), a band of width <= 0.085 just above lam_0 for one curvature. So the observed pattern is
  *consistent* with E2 plus E1 and is still not a sharp test. The data are in accuracy; per section 1, the
  window sign statements transfer through any strictly decreasing loss-to-accuracy map.
  Two caveats (from the review): the band width <= 0.085 is a beta = 0 computation, while the harness runs at
  beta = 0.9 (the beta = 0.9 single-kappa band at kappa = 86 is 0.055, section E5); and the transfer argument
  is for the deterministic model, whereas the measured values are seed means with CIs, so the sign of a mean
  near 0 is not a model sign (base 0.3 at 10%, window_02, is -2.8e-15, a float zero).
- **Hypotheses versus the harness.** The MNIST harness uses beta = 0.9 and carries the velocity across tasks.
  Its later tasks do not start at an old optimum. So E2 and E5 apply only under their stated assumptions,
  which are not checked on the data.
- **Ramp base (E3).** E3 implies that a response curve measured around the 0.2 -> 0.8 ramp base can go
  hurts -> helps -> hurts when weight is spread evenly over curvatures (equal c), for w in roughly (0.59, 0.74).
  No existing row tests this. The response-curve experiments in `results.tsv` (`response_curve/main`,
  `followup/part1`) use constant bases 0.1, 0.3 and 0.5. `followup/part2` compares whole schedules, not
  windows. This is a model statement, not a registered prediction.

## 5. Literature delta

- **Bergsma et al. (arXiv:2509.25380, App. J.3).** They have the beta = 0 kernel eta_s h prod(1 - eta_t h)
  and use it to place data. In their setting the coefficient is positive, there is no residual sign, and
  so there is no crossing.
- **Hara et al. 2019 (SGD-influence).** They give the first-order counterfactual effect of a step through
  the same products. They do not have the exact finite-dose (quadratic) remainder, a sign structure across
  curvatures, or windows.
- **Wen et al. (arXiv:2610.29348; `lit/wen-2610.29348.md`).** Their marginal value M is positive everywhere,
  so extra mid-training data always helps and there is no harmful-early analogue. The close read records
  "TP2 single crossing: NOT THERE".
- **Zhu et al. (arXiv:2605.25698).** A bang-bang threshold rule for a noise-driven, constant-lr data budget.
  It has no two-task interference and no sign change of the marginal value.
- **Mori et al. (arXiv:2409.18061).** Focus-then-revision (replay late) by numerical PMP in a nonlinear
  model. It is the qualitative cousin of "hurts early, helps late", with no sign-crossing statement and no
  conditions.
- **Classical tools (standard results; not in LITERATURE.md and not re-verified here).** "TP2 kernels
  preserve sign ordering" is the variation-diminishing property of totally positive kernels (Karlin,
  *Total Positivity*, 1968). "MLR implies first-order dominance" is standard stochastic ordering. Both must
  be cited, not claimed.

**Elementary or standard, new only as applications** (stated here so the reader does not mistake them for
contributions):
- E0(a)/(b): Karlin's variation diminishing and "MLR implies first-order dominance";
- E0(c): W_bad as a union of up-steps, a one-line fact about sequences;
- E1(a): the half-dose identity is the exact second-order expansion of a quadratic; E1(c) is its sign reading.

**Specific to this pillar** (no prior art found in `LITERATURE.md` or `lit/*.md`):
- the Abel formula for y_R with its ordered-start condition (nonincreasing base, ordered starts at or above the
  base);
- the reversal for starts below the base;
- the drifting-stream corollary E2-S and the exact stream theorem E4(a), valid for all objective weights;
- the explicit failure under a ramp base, with its band, and the beta = 0.9 reversed-ramp failure;
- the window flip-set computations (wedge, size bound) for the harness settings.

## Adversarial review and repairs

An independent referee (`REVIEW.md`, with its own implementation `attack.py`) checked every result. Each
finding and what was done is listed below. Every counterexample the review raised is now reproduced by the
`REPAIRS` block of `checks/e_check.py` (lines R1 to R7), and the full script still ends with `ALL CHECKS PASS`.

| finding | review verdict | action | check |
|---|---|---|---|
| E0(a), E0(b), E0(c) | hold; novelty should be framed as application | Labels now name the standard results (Karlin's variation diminishing; MLR implies FOSD; a sequence fact). Section 5 reworded. | existing |
| E1-L, E1(a), E1(b) | hold | none | existing |
| E1(c) Model M form | **gap**: the test `0 < w - omega0_k <= tau_k` divides by B_k, false when B_k < 0 (beta > 0) | Model M form now requires B_k > 0, with the B_k-free form `0 < B_k(w - omega0_k) <= B_k tau_k`; noted that GD0/Step and (K+) give B_k > 0. The review's counterexample is reproduced exactly (B_11 = -0.00914, L_11 = -6.4e-6, dF_11 = +1.9e-6). | R1 |
| E1(c) summary row | **gap**: dropped "first-order terminal" | Row and statement now state both hypotheses separately; the L_k = 0 imprecision ("same signs") is replaced by equality of the helps-sets. The review's delta = 1e-4 ramp case reproduced (`+---------++`, 0 marginal windows). | R1b |
| E1(d) summary chain | **label overclaims**: `<= (delta/2) max g` is false without unimodal gbar | Table now says `<= TV+(tau)`, with the max-g bound only for unimodal gbar (the body already said so). Review counterexample reproduced: \|W_bad\| = 0.0359 > 0.0307, <= TV+(tau) = 0.0703. | R2 |
| E1(d) quoted (0.30000, 0.36007] | not reproduced by the review | The quoted value uses the cosine run to floor 0, which is now stated; with floor 1e-4 it is (0.30000, 0.35368]. w = 0.31001 lies inside both. Width "0.017" corrected to 0.016. | R3 |
| E2-L | holds; (Step) not needed for the identity | Section 1 corrected. | existing |
| E2, E2-R | hold | none | existing |
| E2-S "Example" | **gap**: unequal pi can make targets decrease | Example now requires sbar_j nondecreasing (equal pi qualifies, proved in one line); the review's (0.5, 0.8, 0.6) target sequence is reproduced. The corollary itself is unchanged. | R4 |
| E2-X(1) | holds; c unstated | c = (75.3, 61.6, 2.03) stated; c = (1, 1, 1) gives the same signs. | R5 |
| E3 side claim | **false**: "band empty for every nonincreasing base in every setting" fails at beta = 0.9 | Claim restricted to beta = 0 (and beta = 0.9 with kappa_max = 1000). The beta = 0.9 reversed-ramp failure is reproduced (MNIST, equal c, w in about [0.2335, 0.2500]) and recorded as a result. | R6 |
| E3 beta = 0.9 bands | not reproduced | The spectrum top is now defined: the quoted rows stop at kappa_eff = 1000, not at the stability limit as the text said. Rows to 0.999 x the stability limit added; they match the review (0.795 MNIST, 0.771 CIFAR). | R6 |
| E3 counterexample | holds | none | existing |
| E4(a) | holds | none | existing |
| E4(b)(ii) | **gap**: omits "y_i nonincreasing"; "more generally" overclaims | Hypothesis added to (ii) and its proof; "more generally" dropped and (ii) described as a separate case. Review counterexample reproduced (`+---------++`). | R7 |
| E4(c) | holds | none | existing |
| E5 | holds (needs B > 0) | Proof now states that (K+) gives B_k > 0. | existing |
| E5-K, E5-F, E6 | hold at their labels | none | existing |
| Data comparison | holds, with notes | Notes added below in section 4. | n/a |
| Literature delta | mild overclaim | Section 5 split into "standard, new only as applications" and "specific to this pillar". | n/a |

Final labels after repair:
- PROVED: E0(a), E0(b), E0(c), E1-L, E1(a), E1(b), E1(c) (repaired), E1(d) (summary repaired), E2-L, E2,
  E2-R, E2-S (Example repaired), E4(b) (repaired).
- PROVED UNDER ASSUMPTION: E4(a) (collinear drifting optima, same lr per phase), E5 ((K+)).
- CONJECTURE WITH NUMERICAL SUPPORT: none left in E5 (E5-K was relabeled PROVED UNDER ASSUMPTION (OD) via pillar C C1-C2; consistency fix (integration, 2026-11-18)).
- FAILED (explicit counterexamples): E2-X, E3 (including the beta = 0.9 reversed ramp), E4(c), E5-F.
- Numerical observation only: E6.

## Lean candidates

Good candidates are statements about finite sums, finite products and inequalities that survived review. In
each, the model enters only through finite products `prod (1 - eta_t h)` and finite sums; no limits are taken.

| id | Lean candidate | why |
|---|---|---|
| E0(a) | yes | Finite sum of sign-ordered terms times ratios; one inequality chain. |
| E0(b) | yes | Finite Abel summation and tail-sum dominance from a monotone likelihood ratio. |
| E0(c) | yes | Combinatorial set equality over a finite sequence; the measure bound is subadditivity over finitely many intervals. |
| E1-L | yes | Double finite sum of 2x2 minors, given TP2 of the explicit product kernel (itself a finite-product inequality, T1 Prop A). |
| E1(a) | yes | Exact expansion of a quadratic in an affine map; pure algebra. |
| E1(b) | yes | Composition of E1-L and E0(c). |
| E1(c) (repaired) | yes | Sign of delta L + delta^2 Q/2 with Q >= 0; elementary. |
| E1(d) (repaired) | yes | Finite up-variation inequalities; part 3 is a chain of intervals. |
| E2-L | yes | Summation by parts on finite products. |
| E2 | yes | Monotonicity of finite products in h plus E0(b). |
| E2-R | yes | Same as E2 with the sign flipped. |
| E2-S | yes | Convex combination by telescoping, ratio monotonicity, then E0(b); finite. |
| E4(a) | yes, with more work | Closed form is a finite chain rule through affine phase maps; sign part is E0(a). |
| E4(b) (repaired) | yes | Sign-ordering of A_i plus E0(a); trivial. |
| E5 | yes (conditional) | (K+) as hypothesis; then E0(b). |
| E2-X, E3, E4(c), E5-F | no | Counterexamples evaluated in floating point; they could be certified with exact rationals but are not finite-algebra theorems. |
| E5-K | no | Now a consequence of pillar C C1-C2 under (OD) (consistency fix (integration, 2026-11-18)); the relevant Lean names are [C] `C2_A` (TP2) and `C2_B`, not re-stated in pillar E. The beta = 0.9 u_0 != 0 variant is numerical only. |
| E6 | no | Numerical only. |


## 6. Limitations

- Every proof uses the shared Hessian (S) and deterministic gradients (E). Proofs other than E1(a), E1(c) and
  conditional E5 need beta = 0 and eta h < 1. E6 shows that dropping (S) can create violations (up to 4/150
  at beta = 0), and nothing is proved there. Minibatch noise and finite buffers (model2's N2 and B2) are not
  treated.
- E2-S and E4(a) need collinear optima, a strong assumption. They make every direction share one normalized
  coordinate. For random optima, the summed response fails single crossing in 19/200 random streams.
- E4(a) needs the same lr schedule in every phase and no velocity. The MNIST harness has momentum and carries
  velocity; the CIFAR runner resets it.
- The momentum statement is conditional on (K+). (K+) is only checked numerically in the overdamped regime,
  and it fails outside it, including at T1's calibrated MNIST kappa (2/300 cases there). Pillar C's defect
  bound was not available to replace the numerics.
- The ramp-failure band (E3) depends on the assumed spectrum. It is wide for equal c and nearly empty for
  c ~ 1/kappa. The real spectrum and weights are unknown.
- The flip-set numbers in E1(e) are exact computations in the model for assumed spectra. They are not
  estimates from data. Comparison with data is consistency only. The stream model treats the experiments'
  "+0.3 in one window of every task" as the same in-task window in every phase, as stated in E4(a).
