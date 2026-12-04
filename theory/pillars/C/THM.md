# Pillar C: heavy-ball momentum in the replay kernel

Files: this file; `pillars/C/checks/c_lib.py` (every formula below as code); `pillars/C/checks/c_check.py`
(checks; run from `theory/` with `python3 pillars/C/checks/c_check.py`, about 30 s,
seed 20261118, prints `ALL PASS`); `pillars/C/checks/c_repair.py` (the repairs of section 8, seed 20261119,
prints `ALL PASS`). Nothing outside `theory/pillars/C/` was written. No results file
was opened.

## Status of results

| id | result | label |
|---|---|---|
| C0 | Persistence P_t obeys a Polyak heavy ball run backwards in time from rest at 1; G(s) = P_s - P_{s-1}; Volterra form G(s) = h sum_{t>=s} beta^{t-s} eta_t P_t; total mass 1 - P_{-1} | PROVED (any real beta, any lr) |
| C1 | Overdamped tail: if eta_t h <= (1 - sqrt beta)^2 for all t >= s0 (beta in (0,1)), or eta_t h < 1 (beta = 0), then G > 0 on [s0, R-1], 0 < P <= 1 is increasing there, and the one-step persistence ratio lies in [mu_1(X), 1 - eta_t h] with mu_1(X) > 0. Sharp: no larger constant works uniformly in R | PROVED (repaired assumption (OD-tail), section 8 R1; any lr) |
| C2 | Props A (TP2, strict), B (single crossing hurts -> helps), B' and C of T1 hold for heavy ball when every direction is overdamped at every step | PROVED UNDER ASSUMPTION (OD) (repaired (OD) as in C1; any lr; B, B' also need T1's constant base, y_0 = 1, u_0 = 0) |
| C3 (a)-(d) | Momentum kernel vs the beta = 0 kernel at lr eta/(1-beta) (repairs T1 Thm 1(e)): exact factorization of G/G_eff, two-sided bounds in terms of eta h, beta and max\|eta_{t+1} - eta_t\| | PROVED on the overdamped tail with non-increasing lr there (assumptions (OD-tail), (D)). Outside that regime no comparison is claimed |
| C3 (e) | Last-step factor exactly 1 - beta; G_eff has exactly #{t >= 1 : h eta_t > 1 - beta} sign changes (corrected: t >= 1); the sentence "the heavy ball stays bounded for every x_t < 2(1 + beta)" is withdrawn (false for time-varying lr) | (i), (ii) PROVED (elementary); boundedness claim FAILED for varying lr, kept only for constant lr (C7(a)) |
| C4 (a)-(c) | Terminal layer: exact last-steps formula; sandwich h eta~_s P_s <= G(s) <= h eta~_s with eta~ the delivered lr; delivered fraction 1 - beta^{R-s} up to explicit lr-variation terms | PROVED ((a) any lr; (b) (OD-tail); (c) plus (D)) |
| C4 (d) | The kernel is strictly decreasing on the last n steps whenever M_n < beta^n (schedule only). L >= 1 iff h eta_{R-1} < beta, so in particular for beta > 1/4 under (OD); for beta < 1/4 it can fail and the kernel can increase at the last step | PROVED (main implication); the old "L >= 1 for every beta > 0" is FALSE and replaced (section 8 R4) |
| C5 | Underdamped head: explicit, schedule-only bounds on \|P\| in the head, on the negative kernel mass, on the head mass and on \|P_{-1}\|; sign persistence for K* steps past the critical point | PROVED UNDER ASSUMPTION (D) and head inside (x_-, x_+ - gamma). Rigorous but loose: at MNIST kappa = 100 the bound is 1.75e-3 of the positive mass, the truth 7.5e-6 |
| C6 | With underdamped heads: Prop A holds exactly on each direction's overdamped tail; Prop B holds exactly on the common tail T* under a margin condition \|w - lam0\| > (1 - lam0) eps_P; B' on T* needs in addition eps_P < 1; Prop C holds up to an additive defect sum_i c_i \|u\|_inf \|delta\|_inf N^-_i M^+_i | PROVED UNDER ASSUMPTION (D) ((B'_delta) also eps_P < 1; without it FALSE, section 8 R5) |
| C7 | T2.4(b) repaired for every eta h > (1 - sqrt beta)^2 (incl. real negative roots); T2.4(c) corrected: non-decreasing optimum iff floor(B) > N or N = 0 (needs a tie-free unimodal kernel, any lr, and T2's equality budget sum lam = B) | PROVED ((b) for the equality budget of T2 (B); FALSE for sum lam <= B with negative kernel entries, section 8 R6) |
| C8 | T2.5 repaired (restricted to 0 < beta < 1, see note after the table): under a schedule-only condition (SC) the momentum kernel is unimodal (peak possibly at s = 0). (SC) holds for cosine, warmup-cosine and reversed cosine at every one of 401 overdamped kappa values tested on each harness schedule | PROVED UNDER ASSUMPTION (SC) for 0 < beta < 1 (with P > 0, a < 1, which (OD) implies in its repaired form; strict increase FAILS at beta = 0); its application to the harness schedules is a finite computation on a kappa grid, not a proof for the continuum |
| — | T1 Thm 1(e) as originally stated ("close for kappa < R") | superseded by C3; outside C3's regime it stays a CONJECTURE and is FALSE for kappa > R (C3(e)) |

What this pillar does **not** settle: the underdamped head bound (C5) is 30x to 300x loose and is
vacuous for CIFAR at kappa >= 100; Props A to C in the head itself are not claimed; everything is per
eigendirection of a shared Hessian (model M), not the non-commuting model M2.

---

## 1. Model and assumptions

**Model (M), one eigendirection.** This is MODEL.md / `model.py`, and equally `model2.py` with
H_o = H_n (check C0 confirms the reduction on a 1-d instance). Curvature h > 0, momentum beta,
learning rates eta_0, ..., eta_{R-1} > 0 (every assumption below says which beta it needs), replay
schedule lam_t. Normalized position y and velocity u, PyTorch heavy ball:

    u_{t+1} = beta u_t + h (y_t - lam_t),    y_{t+1} = y_t - eta_t u_{t+1},    t = 0..R-1.

The kernel is G(s) = d y_R / d lam_s. By T1 Thm 1(a), G(s) = h e1^T A_{R-1} ... A_{s+1} (eta_s, -1)^T with
A_t = [[1 - eta_t h, -eta_t beta], [h, beta]], and G does not depend on (y_0, u_0) or on lam. For several
directions, D(s) = dF/dlam_s = sum_i c_i (y_{R,i} - w) G_i(s) (T1 Thm 1(c)); a fresh optimizer per task
(CIFAR runner) is u_0 = 0 and does not change G.

**Notation.**
- x_t := h eta_t (dimensionless step). x_- := (1 - sqrt beta)^2, x_+ := (1 + sqrt beta)^2.
- Reversed index n := R - 1 - s, and xr_n := x_{R-1-n} (the schedule read backwards).
- For 0 <= x <= x_-: mu_1(x) >= mu_2(x) > 0 are the roots of mu^2 - (1 + beta - x) mu + beta = 0;
  v_-(x) := 1 - mu_1(x); r_-(x) := v_-(x)/(1 - v_-(x)); theta(x) := mu_2/mu_1 = beta/mu_1^2;
  e^+(x) := (1 - beta) v_-(x)/x - 1.
- For x_- < x < x_+: T := 1 + beta - x, phi(x) := arccos(T/(2 sqrt beta)) in (0, pi),
  D(x) := (x - x_-)(x_+ - x) = 4 beta - T^2 > 0, d(x) := min(x - x_-, x_+ - x) = 2 sqrt beta - |T|.
- Effective-lr kernel (T1 Thm 1(e)): G_eff(s) = h (eta_s/(1-beta)) prod_{t>s} (1 - h eta_t/(1-beta)).
  a_t := h eta_t/(1 - beta).
- Delivered lr: eta~_s := sum_{t=s}^{R-1} beta^{t-s} eta_t. delta := max_t |eta_{t+1} - eta_t| over the
  range named in each statement.

**Assumptions** (each result names the ones it uses).
- **(OD-tail at s0)** with X := max_{t >= s0} x_t: either beta in (0, 1) and X <= x_-, or beta = 0 and
  X < 1 = x_-. (Repaired after review: the first version allowed beta = 0 with X = x_- = 1, where
  G can vanish; section 8 R1.) The tail of direction h is
  T(h) := {s : x_t <= x_- for all t >= s} (strict inequality if beta = 0), an interval [sigma(h), R-1]
  (possibly empty).
- **(OD)** (OD-tail at 0) for every direction with c_i > 0: every direction is overdamped at every step.
- **(D)** eta is non-increasing on the range named (cosine with or without floor, step, constant).
- **(B-start)** (for Props B, B') constant base lam_t = lam0 in [0, 1), y_{0,i} = 1 and u_{0,i} = 0 for all i.
- **(SC)** in C8, a schedule-only condition stated there.

Harness parametrization used for numbers: MNIST R = 1200, cosine 0.01 -> 1e-4; CIFAR R = 500, cosine
0.1 -> 1e-4; beta = 0.9; kappa = h eta_0 R/(1 - beta). So eta_0 h = kappa (1 - beta)/R and the
overdamped condition eta_0 h <= x_- = 0.002634 reads kappa <= 31.6 (MNIST), 13.2 (CIFAR).

---

## 2. Statements

### C0 (representation). PROVED, any real beta, any eta.
Define P_{R} := P_{R-1} := 1 and, for t = R-1, ..., 0,

    P_{t-1} = (1 + beta - x_t) P_t - beta P_{t+1}.                                   (C0.1)

Then (a) G(s) = P_s - P_{s-1} for s = 0..R-1, and P_t = d y_R / d y_{t+1} at fixed u_{t+1};
(b) sum_s G(s) = 1 - P_{-1}, and P_{-1} = d y_R/d y_0 at u_0 fixed;
(c) G(s) = h sum_{t=s}^{R-1} beta^{t-s} eta_t P_t;
(d) in reversed time Q_n := P_{R-1-n}, V_n := G(R-1-n):
`Q_{n+1} = Q_n - xr_n Q_n + beta (Q_n - Q_{n-1})`, Q_0 = Q_{-1} = 1, i.e. Q is a Polyak heavy ball on
the quadratic Q^2/2 with steps xr_n (the lr schedule reversed) and momentum beta, started at rest at 1;
the kernel is its progress per step, V_n = Q_n - Q_{n+1} = beta V_{n-1} + xr_n Q_n (V_{-1} = 0).

*Reading.* An impulse at step s is delivered over the next ~1/(1 - beta) steps (factor beta^{t-s}) and each
delivered displacement survives with persistence P_t. The terminal layer is the start-up of the reversed
heavy ball (it begins at rest), and the underdamped negative lobes are its oscillation.

### C1 (overdamped tail). PROVED under (OD-tail) (beta in (0,1) with X <= x_-, or beta = 0 with X < 1), any eta.
Assume (OD-tail at s0) and let N := R - 1 - s0. Put r_n := V_{n-1}/Q_n (r_0 = 0) and
psi_x(r) := (x + beta r)/(1 - x - beta r). For n = 0..N:
(a) Q_{n+1} = Q_n (1 - xr_n - beta r_n) and r_{n+1} = psi_{xr_n}(r_n);
(b) 0 <= r_n <= r_-(X) and mu_1(X) <= Q_{n+1}/Q_n <= 1 - xr_n < 1, with mu_1(X) > 0 (mu_1(X) >= sqrt beta
if beta > 0; mu_1(X) = 1 - X if beta = 0);
(c) G(s) > 0 for s >= s0, and 0 < P_{s0-1} < ... < P_{R-1} = 1;
(d) V_n = rho_n Q_n with rho_n := xr_n + beta r_n in [xr_n, v_-(X)].
(e) Sharpness. For constant x = x_-(1 + eps), any eps > 0, G has a negative entry iff R > pi/phi(x)
(C7(a)); so x_- cannot be replaced by any larger constant uniformly in R.

### C2 (Props A, B, B', C with momentum). PROVED UNDER (OD) (and (B-start) for B, B').
(A) Let h < h' and s in T(h') (so s in T(h) too). Then for s <= R-2 with s, s+1 in T(h'),
`G_{h'}(s+1)/G_{h'}(s) > G_h(s+1)/G_h(s)`: the family is strictly TP2 on T(h'); under (OD) on all of [0, R-1].
(B) Under (OD) and (B-start): D has at most one sign change on s = 0..R-1, and only from D > 0 (replay hurts)
to D <= 0 (helps).
(B') Under the same assumptions dD(s)/dlam0 = sum_i c_i (1 - P_{-1,i}) G_i(s) > 0, so the crossing moves
later as the base ratio rises.
(C) Under (OD) every G_i >= 0, so T1 Prop C holds verbatim (replay at different times are substitutes).

### C3 (effective-lr comparison; T1 Thm 1(e) repaired). PROVED on the overdamped non-increasing tail.
Assume (OD-tail at s) and (D) on [s, R-1]. Let n = R - 1 - s and define e_k by rho_k = a_k (1 + e_k),
k = 0..n, where a_k = xr_k/(1 - beta). Then a_k(1 + e_k) <= v_-(X) < 1 (v_-(X) <= 1 - sqrt beta if beta > 0),
a_k < 1, and
(a) **exact factorization**

    G(s)/G_eff(s) = (1 + e_n) prod_{k<n} (1 - a_k (1 + e_k))/(1 - a_k);                 (C3.1)

(b) **upper bound** e_k <= e^+(xr_k), with the closed form and bounds

    e^+(x) = 4 beta x / [((1-beta-x) + sqrt Delta)((1-beta+x) + sqrt Delta)],  Delta = (1-beta+x)^2 - 4x,
    beta x/((1-beta)^2 - x^2) <= e^+(x) <= 4 beta x/((1-beta)^2 - x^2),  e^+(x_-) = sqrt beta;

(c) **lower bound** e_0 = -beta exactly, e_k >= -beta for all k, and for every 1 <= m <= k

    e_k >= beta [ (1-beta) r_-(xr_{k-m}) (1 - theta(xr_{k-m})^m)/xr_k - 1 ]
        >= -beta [ theta(xr_k)^m + m delta/eta_{R-1-k} ],                                  (C3.2)

with delta = max|eta_{t+1} - eta_t| over [s, R-1]. The first term is the undelivered start-up (terminal
layer), the second the lag behind a changing lr.
(d) **envelope.** (C3.1) is increasing in e_n and decreasing in each e_k, k < n, so with e^-_k the best
bound in (C3.2) (max over m, and -beta),

    L^-(s) := log(1 + e^-_n) + sum_{k<n} log(1 - a_k e^+_k/(1 - a_k))
           <= log(G(s)/G_eff(s)) <=
    L^+(s) := log(1 + e^+_n) + sum_{k<n} log(1 - a_k e^-_k/(1 - a_k)).

In particular |log(G/G_eff)(s)| <= |log(1 + e_n)| + sum_{k<n} a_k max(e^+_k/mu_1(xr_k), |e^-_k|/(1 - a_k)),
and to leading order in the bulk (m large, delta small) the error is
eps_s - (beta/(1-beta)) sum_{t>s} a_t^2 with eps_s = beta h eta_s/(1-beta)^2: the small parameter is
beta eta h/(1 - beta)^2, which is <= beta/(1 + sqrt beta)^2 = 0.237 exactly on the overdamped set.
(e) **Why Thm 1(e) fails where it does.** (i) Last step: G(R-1) = h eta_{R-1} and
G(R-1)/G_eff(R-1) = 1 - beta exactly (the "factor 10"); more generally the delivered fraction is
1 - beta^{R-s} (C4(c)). (ii) [corrected after review] G_eff(s) = a_s prod_{t>s} (1 - a_t), so only the
factors with t >= 1 enter, and (if no a_t equals 1) the number of sign changes of s -> G_eff(s) is
exactly #{t in [1, R-1] : a_t > 1}; |1 - a_t| > 1 iff a_t > 2. In harness units a_0 = kappa/R and a_t < a_0
for t >= 1 (cosine), so G_eff changes sign iff a_1 > 1, i.e. kappa > R eta_0/eta_1 (slightly above R:
MNIST kappa = 1200.001 has a_0 > 1 but no sign change), and grows geometrically on the steps with
a_t > 2 (kappa > 2R). The first version also said "the heavy ball itself stays bounded for every
x_t < 2(1 + beta)". That is withdrawn: it is the frozen-coefficient criterion, true for constant lr (C7(a))
but false for a time-varying lr (beta = 0.9, x alternating 0.010, 3.790, both < 3.8, gives a two-step map
of spectral radius 5.22 and |P_{-1}| = 6.5e71 at R = 200). No boundedness claim is made for varying lr. (iii) Between the
overdamped tail and kappa = R (0.026 < max a_t < 1 at beta = 0.9) both kernels are positive somewhere,
but the comparison of (a) to (d) applies only on the tail; for MNIST kappa = 1000 the peak (s* = 1140)
lies 54 steps inside the tail (s_tail = 1086) and for CIFAR kappa >= 300 the peak is in the head, where no
bound is claimed.

### C4 (terminal layer). PROVED.
(a) Any beta, any eta: G(R-1-n) = h sum_{k=0}^{n} beta^{n-k} eta_{R-1-k} P_{R-1-k}; G(R-1) = h eta_{R-1},
G(R-2) = h[eta_{R-2}(1 - h eta_{R-1}) + beta eta_{R-1}].
(b) Under (OD-tail at s): h eta~_s P_s <= G(s) <= h eta~_s.
(c) Under (D) on [s, R-1], with n = R-1-s, the delivered fraction omega_s := (1-beta) eta~_s/eta_s satisfies

    max{ (1 - beta^{n+1}) eta_{R-1}/eta_s ,  (1 - beta^{n+1}) - beta delta/((1-beta) eta_s) } <= omega_s <= 1 - beta^{n+1},

so G(s) = (h eta_s/(1-beta)) omega_s theta_s with theta_s in [P_s, 1].
(d) Under (OD-tail at R-1-n) and (D) on the last n+1 steps, with
M_n := sum_{k<n} xr_k (1 - beta^{k+1})/(1 - beta) (computable from the schedule):
if 1 - P_{R-1-n} < beta^n, in particular if M_n < beta^n, then G(R-1-n) > G(R-n).
Consequently G is strictly decreasing on the last L steps, L := max{n : M_n < beta^n} (L := 0 if M_1 >= beta).
[Corrected after review.] L >= 1 iff M_1 = xr_0 = h eta_{R-1} < beta. Under (OD) xr_0 <= x_- = (1 - sqrt beta)^2,
which is < beta iff beta > 1/4, so L >= 1 for every beta > 1/4 (the harness beta = 0.9 included). For
beta < 1/4 it can fail genuinely: beta = 0.1, constant x = 0.4 <= x_- = 0.4675 gives
G(R-2) = h eta (1 + beta - x) = 0.70 G(R-1), so the kernel increases at the last step. (The exact
last-step criterion, from (a): G(R-2) > G(R-1) iff eta_{R-2}(1 - x_{R-1}) + beta eta_{R-1} > eta_{R-1}.)

### C5 (underdamped head: negative lobes). PROVED UNDER (D), beta in (0,1).
Let n1 := min{n : xr_n > x_-} (the tail has n1 steps, the head is s <= R - 1 - n1), assume
x_t < x_+ - gamma for all t for some gamma in (0, x_+ - x_-), and let r^low_k be the best bound in C3(c)
on the tail (r^low_0 = 0, r^low_k = max(0, max_{1<=m<=k} r_-(xr_{k-m})(1 - theta(xr_{k-m})^m))). Then:
(a) **entry.** Q_{n1-1} <= Pi := prod_{k <= n1-2} (1 - xr_k - beta r^low_k) and
sqrt beta <= Q_{n1}/Q_{n1-1} <= 1. The positive mass satisfies N^+ >= 1 - Pi.
(b) **sign persistence.** Let K* be the largest integer K with K < pi/(2 phi(xbar_K)) - 3/2, where
xbar_K := max_{n1 <= n <= n1+K} xr_n. Then Q_n > 0 (P_t > 0) for all n <= n1 + K* + 1: the first possible
sign change of P is at least K* + 2 steps past the critical point.
(c) **decay on the positive segment.** For 0 <= i <= K* + 1: Q_{n1+i} <= Q_{n1-1} beta^{i/2}(1 + (1 - sqrt beta) i).
(d) **frozen-form envelope.** For xi in (x_-, x_+) let ||(Q, Q')||_xi^2 := 2Q^2 - 2 T(xi) Q Q' + 2 beta Q'^2.
Choose xi_n := max(xr_n, x_- + gamma) for n <= R-1, xi_R := xi_{R-1} (needed for B_R; review note), and
w_n := (Q_n, Q_{n-1}). Then for every n >= n1:

    ||w_{n+1}||_{xi_{n+1}} <= q_n ||w_n||_{xi_n},
    q_n := sqrt beta (1 + 2|xr_n - xi_n|/sqrt D(xi_n)) sqrt(1 + |xi_{n+1} - xi_n|/d(xi_n)),
    |Q_n| <= sqrt(2 beta/D(xi_n)) ||w_n||_{xi_n},

and at any entry index n0 = n1 + j (0 <= j <= K*+2) whose ratio Q_{n0}/Q_{n0-1} is known to lie in an
interval [l, u] with l > 0 (lower end from the sequence varrho of (b), upper end from (c)),
||w_{n0}||^2 <= Q_{n0-1}^2 max(f(l), f(u)) with f(r) = 2r^2 - 2T(xi_{n0}) r + 2 beta. The check takes the
entry index that gives the smallest final bound (each choice is valid).
Together (a) to (d) give explicit bounds B_n >= |Q_n| for all n >= n1 - 1.
(e) **masses.** With these B_n,

    N^- := sum_s max(-G(s), 0) <= (1/(1-beta)) sum_{n = n1+K*+2}^{R-1} xr_n B_n,
    head mass  sum_{s <= R-1-n1} |G(s)| <= [beta (1 - sqrt beta) Pi + sum_{n=n1}^{R-1} xr_n B_n]/(1-beta),
    |P_{-1}| <= B_R.

So N^-/N^+ <= (that)/(1 - Pi). As a function of the schedule the bound is driven by three things: the
persistence of the overdamped tail (Pi ~ exp(-sum_tail h eta/(1-beta))); the steps K* during which the
critical-point solution stays positive, which is long when the lr crosses x_-/h slowly (for a crossing slope
h delta_c per step, K* ~ (pi^2 sqrt beta/(4 h delta_c))^{1/3}); and the decay beta^{1/2} per step after it.

### C6 (Props A, B, B', C with underdamped heads). PROVED UNDER (D).
Let directions i = 1..k have c_i > 0, T* := T(h_max) = [sigma*, R-1] (the common overdamped tail), and
eps_P := max |P_{-1,i}| over the directions whose head is nonempty (0 if none; eps_P <= B_R by C5(e)).
(A) For h < h', TP2 (C2(A)) holds exactly on T(h') ⊇ T*.
(B_delta) Under (B-start), if |w - lam0| > (1 - lam0) eps_P, then D restricted to T* has at most one sign
change, from > 0 to <= 0. In the head, sum_{s < sigma*} |D(s)| <= sum_i c_i |y_{R,i} - w| H_i with H_i the
head mass of direction i on [0, sigma*) (<= 1 for overdamped directions, <= C5(e) otherwise).
(B'_delta) [corrected after review] Under the same margin **and eps_P < 1**, dD(s)/dlam0 > 0 on T*.
Without eps_P < 1 it is false: beta = 0.9, eta = (3.5, 3.5, 0.002), h = (1, 7e-4), c = (1, 1), lam0 = 0.95,
w = 0.5 satisfies (D), the margin (0.45 > 0.155) and gamma = 0.1, but P_{-1} = (3.097, 0.993) and
dD(2)/dlam0 = -0.0042.
(C_delta) For lam <= lam' and delta >= 0, with u := lam' - lam, N^-_i, M^+_i the negative and positive
kernel masses of direction i:

    [F(lam'+delta) - F(lam')] - [F(lam+delta) - F(lam)] >= - sum_i c_i ||u||_inf ||delta||_inf N^-_i M^+_i.

### C7 (T2.4 repaired; constant lr). PROVED.
Constant eta, beta in (0,1), x = eta h, G(s) = h eta U_{R-1-s} (T2.4).
(a) [replaces T2.4(b)] If x_- < x < x_+: U_k = beta^{k/2} sin((k+1)phi)/sin phi, and G has a negative entry
iff R phi > pi. If x = x_+: U_k = (k+1)(-sqrt beta)^k. If x > x_+: the roots are real and negative,
U_k has the sign (-1)^k. In both last cases G alternates strictly in sign as soon as R >= 2. The dynamics
are stable iff x < 2(1 + beta) (|mu| = sqrt beta < 1 on (x_-, x_+); |mu_2| < 1 iff x < 2(1+beta) beyond).
So every x > x_- gives a sign-changing kernel once R > pi/phi (complex case) or R >= 2 (real negative case).
(b) [replaces T2.4(c)] Let G be unimodal (strictly increasing then strictly decreasing) with no ties, any lr
schedule, one direction with r* > 0 at the optimum (e.g. (BL) of T2), budget 0 < B < R with T2's
**equality** convention (B): lam in [0,1]^R, sum_t lam_t = B (an inequality budget sum lam <= B is not
covered: with negative kernel entries the optimum can leave budget unused and the criterion fails, section 8 R6), and
N := #{s : G(s) > G(R-1)}. Then the optimum is unique and is non-decreasing **iff floor(B) > N or N = 0**.
(T2.4(c) said ceil(B) > N; that fails for N >= 1 and N < B < N + 1, the review's counterexample.)

### C8 (T2.5 repaired: unimodality of the momentum kernel). PROVED UNDER (SC), for 0 < beta < 1.
*Consistency fix (integration, 2026-11-18): the statement was for beta in [0,1) with strict increase on [0, s_p]. At beta = 0 the strict
increase fails: R = 4, x = (1/5, 1/10, 1/9, 1/20) (reversed index) satisfies every hypothesis, (SC) included, yet
G = (4/125, 2/25, 2/25, 1/5) has a flat step in the increasing part (lean/README-pillarC.md, item 1; Lean
`C8` is compiled for 0 < beta < 1 only). At beta = 0 only weak unimodality is known there; the label is not
upgraded. The remark "For beta = 0 the condition at s is T2.1's criterion" below is about the criterion, not
the strict conclusion.*
Let 0 < beta < 1, P_t > 0 for all t >= 0 and a_t < 1 for all t (both hold under (OD)). Call step
s in {1..R-1} *failing* if 1/eta_s - 1/eta_{s-1} > h/(1 - beta), and let F_h be the failing set.
**(SC):** F_h is empty, or F_h = [s_a, R-1-n_b] is an interval with n_b >= 0, and if n_b >= 1 then eta is
non-increasing on the last n_b + 1 steps and M_{n_b} <= beta^{n_b} (M as in C4(d)).
Then G is unimodal: there is s_p with G strictly increasing on [0, s_p] and non-increasing on [s_p, R-1]
(s_p = 0 allowed). Lemma U (the engine): if s is not failing and G(s) < G(s+1) then G(s-1) < G(s); if s is
failing and G(s) >= G(s+1) then G(s-1) > G(s).
For beta = 0 the condition at s is T2.1's criterion; momentum replaces h by h/(1 - beta) in it.
For the harness schedules 1/eta_s - 1/eta_{s-1} is quasi-concave in s (cosine, warmup-cosine) or <= 0
(reversed cosine), so F_h is an interval for every h, and (SC) was verified at 401 values of kappa covering
each overdamped range. The old T2.5 ("one interior peak") is false for kappa <= 0.04 (MNIST): the peak is
at s = 0 there (111 of 401 grid values on MNIST cosine, 165 on CIFAR), which C8 allows.

---

## 3. Proofs

### C0
By T1 Thm 1(a), G(t) = h pi_t (eta_t, -1)^T with the row vector pi_t = (pi^y_t, pi^u_t) := e1^T A_{R-1} ... A_{t+1},
pi_{R-1} = (1, 0). Set P_t := pi^y_t and g_t := G(t)/h = eta_t P_t - pi^u_t. From pi_{t-1} = pi_t A_t:

    pi^y_{t-1} = pi^y_t (1 - x_t) + h pi^u_t,      pi^u_{t-1} = -beta eta_t pi^y_t + beta pi^u_t = -beta g_t.

So pi^u_t = -beta g_{t+1} for t <= R-2, and also for t = R-1 with g_R := 0. Hence

    g_t = eta_t P_t + beta g_{t+1},       P_{t-1} = P_t - x_t P_t - h beta g_{t+1} = P_t - h g_t.     (*)

The second identity gives G(t) = h g_t = P_t - P_{t-1} (part (a)); with P_R := P_{R-1} it also holds at
t = R (h g_R = 0). Substituting h g_{t+1} = P_{t+1} - P_t into (*): P_{t-1} = (1 + beta - x_t) P_t - beta P_{t+1},
which is (C0.1). P_t = pi^y_t is the (y,y) entry of A_{R-1}...A_{t+1}, i.e. d y_R/d y_{t+1} at fixed
u_{t+1}. (b) telescopes (a): sum_{s=0}^{R-1} (P_s - P_{s-1}) = P_{R-1} - P_{-1}. (c) unrolls the first
identity of (*): g_s = sum_{t>=s} beta^{t-s} eta_t P_t. (d) is (C0.1) and (c) rewritten with n = R-1-t:
V_n = h g_{R-1-n} = beta V_{n-1} + xr_n Q_n, and Q_{n+1} = Q_n - V_n is G = P_s - P_{s-1}. ∎

### C1
*Frozen facts (x in [0, x_-], and x < 1 if beta = 0).* The discriminant (1 + beta - x)^2 - 4 beta is >= 0 iff
1 + beta - x >= 2 sqrt beta iff x <= x_-, so mu_1 >= mu_2 are real. If beta > 0: mu_1 mu_2 = beta > 0 and
mu_1 + mu_2 > 0, so both are positive. If beta = 0: mu_1 = 1 - x > 0 (here x < 1 is used; at x = 1 the
statement fails, review counterexample beta = 0, x = (0.5, 1, 0.3), G = (0, 0.7, 0.3)) and mu_2 = 0.
mu_1 = [(1 + beta - x) + sqrt((1 + beta - x)^2 - 4 beta)]/2 is decreasing in x, equals 1 at x = 0 and
sqrt beta at x = x_- (beta > 0). With v = 1 - mu, mu^2 - (1+beta-x) mu + beta = 0 becomes v^2 - (1 - beta + x) v + x = 0,
so v_- = 1 - mu_1 in [0, 1 - sqrt beta] is increasing in x, and so is r_-(x) = v_-/(1 - v_-).
Fixed point: with u := x + beta r, psi_x(r) = u/(1 - u). If r = r_-(x) = v_-/(1 - v_-) then
x + beta r = v_- (substitute: v_-(1 - v_-) = x(1 - v_-) + beta v_- is the v-quadratic), so
psi_x(r_-) = v_-/(1 - v_-) = r_-. psi_x is increasing in r and in x wherever 1 - x - beta r > 0, and at
r <= r_-(x) we have 1 - x - beta r >= 1 - v_-(x) = mu_1(x) > 0.

(a) From C0(d): V_n = beta V_{n-1} + xr_n Q_n = Q_n (xr_n + beta r_n), so Q_{n+1} = Q_n - V_n =
Q_n (1 - xr_n - beta r_n) and r_{n+1} = V_n/Q_{n+1} = (xr_n + beta r_n)/(1 - xr_n - beta r_n), provided Q_n,
Q_{n+1} != 0, which (b) establishes inductively.
(b) Induction on n. r_0 = 0 <= r_-(X), Q_0 = 1 > 0. If 0 <= r_n <= r_-(X) and Q_n > 0, then
1 - xr_n - beta r_n >= 1 - X - beta r_-(X) = mu_1(X) > 0 (monotonicity in x and r; frozen facts),
so Q_{n+1} > 0, and r_{n+1} = psi_{xr_n}(r_n) <= psi_X(r_-(X)) = r_-(X), r_{n+1} >= 0. Also
1 - xr_n - beta r_n <= 1 - xr_n.
(c) V_n = Q_n(xr_n + beta r_n) > 0 since xr_n > 0 (eta > 0, h > 0); P decreasing backwards by (b).
(d) is (a)-(b): rho_n <= X + beta r_-(X) = v_-(X).
(e) is C7(a) with constant schedule. ∎

### C2
(A) Let c_n(h) := r_n(h)/h (reversed index, n = R-1-s; c has lr units). By C1(a),
c_{n+1} = phi_n(c_n, h) := (eta_{R-1-n} + beta c_n)/(1 - h(eta_{R-1-n} + beta c_n)), c_0 = 0. On T(h'),
both directions satisfy C1, so all denominators are positive. phi_n is increasing in c and in h when the
denominator is positive, and strictly increasing in h (numerator > 0). Induction: c_0(h) = c_0(h') = 0;
if c_n(h) <= c_n(h') then c_{n+1}(h') = phi_n(c_n(h'), h') >= phi_n(c_n(h), h') > phi_n(c_n(h), h) = c_{n+1}(h)
(the middle step uses 1 - h'(eta + beta c_n(h)) >= 1 - h'(eta + beta c_n(h')) > 0). So c_n(h') > c_n(h) for n >= 1.
Now G(s+1)/G(s) = V_{n-1}/V_n = r_n Q_n/((xr_n + beta r_n) Q_n) = c_n/(eta_s + beta c_n), which is strictly
increasing in c_n (eta_s > 0). With n >= 1 iff s <= R-2, the claim follows.
(B) Under (B-start), y_{t,i} - lam0 follows the lam = 0 dynamics from (1 - lam0, 0), so by linearity
y_{R,i} = lam0 + (1 - lam0) P_{-1,i}, and by C1(a) P_{-1}(h) = prod_{n=0}^{R-1} (1 - h(eta_{R-1-n} + beta c_n(h))),
each factor in (0,1) and strictly decreasing in h (by (A)'s induction). So y_{R,i} is strictly decreasing in
h_i, and a_i := c_i (y_{R,i} - w) changes sign at most once along increasing h, from >= 0 to <= 0. All
G_i > 0 (C1) and q_i := G_i(s')/G_i(s) is non-decreasing in h_i for s < s' (iterate (A)). T1's proof of Prop B
now applies line by line: with rho := max{q_i : a_i > 0}, every term satisfies a_i G_i(s') <= rho a_i G_i(s),
so D(s') <= rho D(s), and D(s) <= 0 implies D(s') <= 0.
(B') dy_{R,i}/dlam0 = 1 - P_{-1,i} in (0,1) and G_i > 0. (C) T1 Prop C's proof uses only G_i >= 0. ∎

### C3
(a) By C0(d) and C1, G(s) = V_n = rho_n Q_n with Q_n = prod_{k<n}(1 - rho_k). By T1 Thm 1(d) at lr eta/(1-beta),
G_eff(s) = a_n prod_{t>s}(1 - a_t) = a_n prod_{k<n}(1 - a_k). Divide and use rho_k = a_k(1 + e_k).
a_k(1 + e_k) = rho_k <= v_-(X) < 1 (C1(d); v_-(X) <= 1 - sqrt beta if beta > 0, v_-(X) = X < 1 if beta = 0), and
a_k <= x_-/(1-beta) = (1 - sqrt beta)/(1 + sqrt beta) < 1 if beta > 0, a_k = xr_k <= X < 1 if beta = 0.
(b) Under (D), xr_k is non-decreasing in k. Claim r_k <= r_-(xr_{k-1}) (xr_{-1} := xr_0): r_0 = 0; if
r_k <= r_-(xr_{k-1}) <= r_-(xr_k), then r_{k+1} = psi_{xr_k}(r_k) <= psi_{xr_k}(r_-(xr_k)) = r_-(xr_k). So
rho_k <= xr_k + beta r_-(xr_k) = v_-(xr_k) and e_k = rho_k/a_k - 1 <= (1-beta) v_-(xr_k)/xr_k - 1 = e^+(xr_k).
Closed form: rationalizing, v_- = 2x/((1-beta+x) + sqrt Delta), so e^+ = [(1-beta-x) - sqrt Delta]/[(1-beta+x) + sqrt Delta];
and (1-beta-x)^2 - Delta = 4 beta x, so (1-beta-x) - sqrt Delta = 4 beta x/((1-beta-x) + sqrt Delta), giving the
formula. Bounds: 0 <= sqrt Delta <= 1 - beta - x (Delta = (1-beta-x)^2 - 4 beta x). At x = x_-, Delta = 0,
v_- = 1 - sqrt beta, a = (1 - sqrt beta)/(1 + sqrt beta), so e^+ = sqrt beta.
(c) r_k >= 0 gives rho_k >= xr_k, e_k >= (1-beta) - 1 = -beta; r_0 = 0 gives e_0 = -beta. For m <= k:
xr_j >= xr_{k-m} for j >= k-m, and psi is increasing in x and r, so r_k >= psi_{xr_{k-m}}^m(r_{k-m}) >=
psi_{xr_{k-m}}^m(0) =: r^(m). psi_x is convex in r on [0, r_-(x)] (u/(1-u) is convex in u), so it lies above its
tangent at r_-: r_- - psi_x(r) <= psi_x'(r_-)(r_- - r), and psi_x'(r_-) = beta/(1 - v_-)^2 = beta/mu_1^2 = theta(x) < 1
for x < x_-. Iterating, r_-(x) - r^(m) <= theta(x)^m r_-(x). Hence r_k >= r_-(xr_{k-m})(1 - theta(xr_{k-m})^m), the
first inequality of (C3.2). For the second: (1-beta) r_-(y) >= (1-beta) v_-(y) >= y (from v = y + beta v/(1-v) >= y + beta v),
theta is increasing in x (mu_1 decreasing), (1-A)(1-B) >= 1 - A - B for A, B in [0,1], and
(xr_k - xr_{k-m})/xr_k <= m h delta/(h eta_{R-1-k}).
(d) Each factor (1 - a_k(1+e_k))/(1 - a_k) is decreasing in e_k and positive by (a); insert the bounds.
For the scalar form use |log(1 - y)| <= y/(1-y) for y >= 0 and |log(1-y)| <= |y| for y < 0. At the
extreme y = a_k e^+_k/(1 - a_k), 1 - y = (1 - v_-(xr_k))/(1 - a_k) = mu_1(xr_k)/(1 - a_k), so
y/(1-y) = a_k e^+_k/mu_1(xr_k); at y = a_k e^-_k/(1-a_k) < 0, |y| = a_k |e^-_k|/(1 - a_k).
(e)(i) is C0(a): G(R-1) = h eta_{R-1} P_{R-1} = h eta_{R-1}; G_eff(R-1) = h eta_{R-1}/(1-beta).
(ii) sign G_eff(s) = prod_{t>s} sign(1 - a_t) (a_s > 0). Moving s from R-1 down to 0, the sign flips exactly
when s passes below a t with a_t > 1, and every t in [1, R-1] is passed; t = 0 never enters. (iii) is a
computation (check C3). ∎

### C4
(a) is C0(c) with n = R-1-s; the two closed forms follow with P_{R-1} = 1, P_{R-2} = 1 - h eta_{R-1}.
(b) Under (OD-tail at s), C1 gives P_s <= P_t <= 1 for t >= s, so h P_s sum beta^{t-s} eta_t <= G(s) <= h sum beta^{t-s} eta_t.
(c) omega_s = (1-beta) sum_{k=0}^{n} beta^k eta_{s+k}/eta_s. Upper: eta_{s+k} <= eta_s. Lower: eta_{s+k} >= eta_{R-1};
and eta_{s+k} >= eta_s - k delta with sum_k k beta^k <= beta/(1-beta)^2.
(d) V_n - V_{n-1} = xr_n Q_n - (1-beta) V_{n-1} (C0(d)), and G(R-1-n) - G(R-n) = V_n - V_{n-1}. Under (D)
and (OD-tail), xr_k <= xr_n and Q_k <= 1 for k < n, so V_{n-1} = sum_{k<n} beta^{n-1-k} xr_k Q_k <= xr_n (1-beta^n)/(1-beta).
Hence (1-beta) V_{n-1} <= xr_n (1 - beta^n) < xr_n Q_n when Q_n > 1 - beta^n. Finally 1 - Q_n = sum_{k<n} V_k
and V_k <= xr_k (1 - beta^{k+1})/(1-beta) by the same bound, so 1 - Q_n <= M_n. ∎

### C5
**Lemma C5.1 (entry).** On the tail (n < n1) C1 holds with X <= x_-, and (D) makes xr non-decreasing, so
C3(c) gives r_k >= r^low_k and Q_{k+1}/Q_k = 1 - xr_k - beta r_k <= 1 - xr_k - beta r^low_k; multiply for
k <= n1-2. The ratio Q_{n1}/Q_{n1-1} = 1 - xr_{n1-1} - beta r_{n1-1} lies in [mu_1(x_-), 1] = [sqrt beta, 1] (C1(b)).
N^+ >= sum over the tail of G = 1 - Q_{n1} >= 1 - Q_{n1-1} >= 1 - Pi.

**Lemma C5.2 (ratio comparison).** Let R_n := Q_{n+1}/Q_n. Where Q_{n-1}, Q_n > 0, (C0.1) gives
R_n = T_n - beta/R_{n-1} with T_n = 1 + beta - xr_n, and f_T(R) := T - beta/R is increasing in R > 0 and in T.
*Lower.* For n in [n1, n1+K], T_n >= Tbar := 1 + beta - xbar_K. Write Tbar = 2 sqrt beta cos phibar. The sequence
varrho_{-1} := sqrt beta, varrho_k := Tbar - beta/varrho_{k-1} equals
sqrt beta sin(alpha + (k+2) phibar)/sin(alpha + (k+1) phibar) with alpha = (pi - phibar)/2 (check k = -1:
sin((pi + phibar)/2)/sin((pi - phibar)/2) = 1; the step is the identity 2 cos a sin b - sin(b - a) = sin(b + a)).
It is positive while alpha + (k+2) phibar < pi, i.e. k < pi/(2 phibar) - 3/2. By induction (R_{n1-1} >= sqrt beta,
monotonicity of f), R_{n1+k} >= varrho_k > 0 for 0 <= k <= K*, so Q_n > 0 for n <= n1 + K* + 1. (K* is defined
self-consistently because pi/(2 phi(xbar_K)) is non-increasing in K.)
*Upper.* Under (D), xr_n >= x_- on the head, so T_n <= 2 sqrt beta and R_n <= 2 sqrt beta - beta/R_{n-1}
while the ratios are positive. Let S_i := beta^{i/2}(1 + (1 - sqrt beta) i). S solves
S_{i+1} = 2 sqrt beta S_i - beta S_{i-1} with S_{-1} = S_0 = 1 (S_{-1} = beta^{-1/2}(1 - (1 - sqrt beta)) = 1),
so u_j := S_j/S_{j-1} satisfies u_0 = 1 and u_j = 2 sqrt beta - beta/u_{j-1}: the critical map started at 1.
Since R_{n1-1} <= 1 = u_0 (C5.1) and f is increasing, R_{n1-1+j} <= u_j for every j such that R_{n1-2+j} > 0,
i.e. for j <= K*+1 by (b). Multiplying, Q_{n1+i} = Q_{n1-1} prod_{j=0}^{i} R_{n1-1+j} <= Q_{n1-1} S_i for
i <= K*+1. This is C5(c).

**Lemma C5.3 (frozen invariant form).** For x in (x_-, x_+) and C_x := [[T, -beta], [1, 0]] (the map
w_n = (Q_n, Q_{n-1}) -> w_{n+1}), the symmetric matrix F_x := [[2, -T], [-T, 2 beta]] satisfies
C_x^T F_x C_x = beta F_x. (For any 2x2 B with det B = 1, Q := J B + (J B)^T, J = [[0,1],[-1,0]], satisfies
B^T Q B = Q because B^T J B = J; apply to B = C_x/sqrt beta and rescale: J C_x + (J C_x)^T = [[2, -T], [-T, 2 beta]].)
F_x > 0 iff det = 4 beta - T^2 = D(x) > 0. Three consequences, each a 2x2 eigenvalue computation:
(i) min of N_x(Q, Q') := w^T F_x w over Q = 1 is D/(2 beta) (at Q' = T/(2 beta)), so Q^2 <= 2 beta N_x(w)/D(x);
(ii) the generalized eigenvalues of S = [[0,1],[1,0]] against F_x are 1/(2 sqrt beta - T) and -1/(2 sqrt beta + T),
so |2 Q Q'| <= N_x(w)/d(x), and hence N_{x'}(w) = N_x(w) + 2(x' - x) Q Q' <= (1 + |x' - x|/d(x)) N_x(w);
(iii) for any x', C_{x'} = C_xi + (xi - x') E_11, so ||C_{x'} w||_xi <= sqrt beta ||w||_xi + |xi - x'| sqrt 2 |Q|
<= sqrt beta (1 + 2|x' - xi|/sqrt D(xi)) ||w||_xi using (i).
C5(d) is (iii) at reference xi_n followed by the change of reference (ii); entry: N(w_{n0}) = Q_{n0-1}^2 f(R_{n0-1})
with f convex, so its maximum over [l, u] is at an endpoint; l, u and the bound on Q_{n0-1} come from C5.2.

**C5(e).** By C0(c), max(-G(s), 0) <= h sum_{t>=s} beta^{t-s} eta_t max(-P_t, 0); summing over s,
N^- <= (1/(1-beta)) sum_t x_t max(-P_t, 0), and P_t can be negative only for n = R-1-t >= n1 + K* + 2 (C5(b)).
Head mass: |V_n| <= beta |V_{n-1}| + xr_n |Q_n| gives sum_{n>=n1} |V_n| <= [beta V_{n1-1} + sum_{n>=n1} xr_n |Q_n|]/(1-beta),
and V_{n1-1} = rho_{n1-1} Q_{n1-1} <= (1 - sqrt beta) Pi (C1(d)). |P_{-1}| = |Q_R|. ∎

### C6
(A) is C2(A)'s proof restricted to T(h') (it only uses C1 on [s, R-1]). (B_delta) Under (D), a direction has
an empty head iff h eta_0 <= x_-, so every head direction has larger h than every overdamped direction.
Overdamped directions have y_R = lam0 + (1-lam0) P_{-1}(h), strictly decreasing in h (C2(B)); head directions
have |y_R - lam0| <= (1 - lam0) eps_P. If w > lam0 + (1-lam0) eps_P, every head direction has a_i < 0, so the
a_i change sign at most once along increasing h, from >= 0 to < 0. If w < lam0 - (1-lam0) eps_P, all a_i > 0
(overdamped ones have y_R > lam0 since P_{-1} > 0) and D > 0 on T*. On T* all G_i > 0 and are TP2 (A), so
C2(B)'s argument applies for s < s' in T*. The head bound is the triangle inequality. (B'_delta):
dD(s)/dlam0 = sum_i c_i (1 - P_{-1,i}) G_i(s) (linearity, as in C2(B')), and 1 - P_{-1,i} > 0 for all i
(|P_{-1,i}| <= eps_P < 1 for heads by the added assumption; P_{-1,i} in (0,1) otherwise) and G_i > 0 on T*.
(B_delta) does not need eps_P < 1: on the side w < lam0 - (1 - lam0) eps_P all a_i > 0 directly.
(C_delta) By T1 Thm 1(b), the left side equals sum_i c_i <G_i, u><G_i, delta> (the y-dependent parts cancel
and the quadratic terms are lam-free). For v >= 0, -||v||_inf N^- <= <G, v> <= ||v||_inf M^+. If A, B are two
such numbers then AB >= -||u|| ||delta|| N^- M^+ (only the mixed-sign cases are negative). ∎

### C7
(a) T2.4's recursion U_{k+2} = T U_{k+1} - beta U_k, U_{-1} = 0, U_0 = 1. Complex case (x_- < x < x_+):
roots sqrt beta e^{±i phi}, U_k = beta^{k/2} sin((k+1)phi)/sin phi. For phi in (0, pi), some j in {1..R} has
sin(j phi) < 0 iff j0 := floor(pi/phi) + 1 <= R (j0 phi in (pi, pi + phi] ⊂ (pi, 2pi), and for j < j0, j phi <= pi),
and floor(pi/phi) < R iff pi/phi < R. x = x_+: double root -sqrt beta, U_k = (k+1)(-sqrt beta)^k.
x > x_+: T < -2 sqrt beta, real roots mu_2 < mu_1 < 0 with |mu_2| > |mu_1|; U_k = (mu_1^{k+1} - mu_2^{k+1})/(mu_1 - mu_2)
has the sign of -mu_2^{k+1}, i.e. (-1)^k. Stability: |mu| = sqrt beta in the complex case; for x >= x_+,
|mu_2| < 1 iff p(-1) = 1 + T + beta > 0 iff x < 2(1 + beta).
(b) With one direction and r* > 0, T2.0(a) gives lam*_s = 1 where G(s) > nu', 0 where G(s) < nu'. With no
ties at most one s has G(s) = nu', so lam* = 1 on the top k := floor(B) entries S_k, B - k on the (k+1)-th, 0
elsewhere (unique). Superlevel sets of a strictly unimodal sequence are intervals and S_{k+1} extends S_k by
one adjacent index e. R-1 has rank N+1, so R-1 in S_k iff N < k. If k >= 1 and N < k, S_k ends at R-1 and e is
on its left: (0, ..., 0, B-k, 1, ..., 1) is non-decreasing. If k >= 1 and N >= k, then lam*_{R-1} in {0, B-k} < 1
= lam* on S_k (nonempty, left of R-1): not non-decreasing. If k = 0, lam* is B on one index e, non-decreasing iff
e = R-1 iff N = 0. ∎

### C8
Reversed index, z_n := (1-beta) r_n/xr_n = r_n/a_n, so V_n >= V_{n-1} iff xr_n Q_n >= (1-beta) r_n Q_n iff z_n <= 1,
i.e. G(s) >= G(s+1) at s = R-1-n (n >= 1). r_{n+1} = psi_{xr_n}(a_n z_n), so z_{n+1} = (xr_n/xr_{n+1}) Psi_n(z_n) with
Psi_n(z) := (1-beta) psi_{xr_n}(a_n z)/xr_n increasing in z where defined, and Psi_n(1) = 1/(1 - a_n) (because
xr_n + beta a_n = a_n). Step n is *holding* iff xr_{n+1}(1 - a_n) <= xr_n iff (dividing by h^2 eta_s eta_{s-1}, s = R-1-n)
1/eta_s - 1/eta_{s-1} <= h/(1-beta).
Lemma U. (i) Holding and z_n > 1: z_{n+1} > (xr_n/xr_{n+1})/(1 - a_n) >= 1 (Psi_n increasing on [a_n, r_n] since
1 - xr_n - beta r > 0 there by positivity of Q_{n+1}). (ii) Failing and z_n <= 1: z_{n+1} <= (xr_n/xr_{n+1})/(1 - a_n) < 1
(Psi_n defined on [0, a_n] since 1 - xr_n - beta a_n = 1 - a_n > 0).
Theorem. z_0 = 0. If F_h is empty, by (i) once z exceeds 1 it stays above 1, so the sign pattern of V_n - V_{n-1}
along n is (>= 0)...(>= 0)(< 0)...(< 0): G is non-increasing near the end and strictly increasing before.
If F_h = [s_a, R-1-n_b]: in reversed index the failing steps are n_b..n_a. We need z_{n_b} <= 1: for n_b = 0 it
is z_0 = 0; for n_b >= 1, C4(d)'s computation gives z_{n_b} <= (1 - beta^{n_b})/Q_{n_b} <= (1 - beta^{n_b})/(1 - M_{n_b}) <= 1.
Then (ii) keeps z_n < 1 through the failing block, and after it (i) allows at most one upward crossing of 1.
So the pattern is again falls (in n) then rises, i.e. G unimodal in s. ∎

---

## 4. Numerical check

    cd theory && python3 pillars/C/checks/c_check.py      # ~30 s, ends with ALL PASS
    cd theory && python3 pillars/C/checks/c_repair.py     # repairs of section 8, a few s, ALL PASS

What it simulates: kernels three independent ways (costate `model.G`, literal forward impulse simulation of
the PyTorch heavy ball, and the reversed recursion of C0), plus a `model2` costate cross-check; budgeted
optima by FISTA on the model loss; random schedules (non-increasing, arbitrary positive, smooth random,
cosine, constant, step, warmup-cosine, reversed cosine; floors 1e-3, 1e-2) and beta in {0, .1, .3, .5, .9, .95, .99}
(and -0.3 for C0). Key output:

| check | result |
|---|---|
| C0 identities (60 random cases incl. unstable eta h, beta < 0) | rel err <= 4e-13; stable cases 1.3e-14; model2 1-d costate 6e-16 |
| C1 positivity / monotone P / cone, 400 random schedules with max x = x_- (equality included) | 0 violations; sharpness: constant x = x_-(1 + eps), eps in {1e-4..0.1}: negative entry exactly when R > pi/phi |
| C2 TP2 (400), Prop B (300 spectra, 30% with w within 1e-3 of lam0), B', C | 0 violations each; boundary attempt x' = 1.05 x_-: negative kernel (min -1.6e-8) and TP2 broken |
| C3 frozen algebra (beta = .5, .9, .99) | v_- = 1 - mu_1 to 5e-14, e^+ closed form and bounds hold, e^+(x_-) = sqrt beta |
| C3 envelope, 165 cases (harness + random non-increasing) | 0 violations. At the kernel peak: MNIST kappa = 10: true log(G/G_eff) = +0.019, envelope [-0.116, +0.129]; kappa = 100: +0.043 in [-0.241, +0.270]; kappa = 1000: +0.075 in [-0.334, +0.290]. CIFAR kappa = 10: +0.046 in [-0.242, +0.270]; kappa = 100: +0.118 in [-0.594, +0.748]; kappa >= 300: peak in the head, not covered |
| C3(e) last step | G/G_eff = 0.100000000000000 |
| C3(e) G_eff sign changes (recounted in sign space after review) | equal to #{t >= 1 : a_t > 1} in all cases: MNIST kappa = 600, 1188, 1200.001, 1440, 2400: 0, 0, 0, 322, 603 (the first version printed 1 and 179 for 1440 and 2400: the naive product underflowed to 0 and np.sign hid the changes); CIFAR 250, 495, 500.001, 600, 1000: 0, 0, 0, 133, 249; 300 random schedules: 0 mismatches. Switched heavy ball x = (0.010, 3.790) alternating: 2-step spectral radius 5.22, \|P_-1\| = 6.5e71 at R = 200 |
| C4 sandwich (400), delivered fraction, decreasing layer | 0 violations. G/G_eff at the last 1, 5, 10, 22, 50 steps (MNIST kappa = 10): 0.100, 0.409, 0.647, 0.874, 0.912 (1 - beta^{n+1} = 0.100, 0.410, 0.651, 0.910, 0.995); certified decreasing layer >= 51 steps (MNIST kappa = 10), 46 (CIFAR kappa = 10) |
| C5 envelope \|Q_n\| <= B_n, sign persistence, masses, \|P_-1\| (150 random + harness) | 0 violations |
| C6 Prop B_delta (300 spectra, kappa up to 1000 MNIST / 300 CIFAR), C_delta (300) | 0 violations; 11 of 300 spectra have more than one sign change over the whole task, all in the head, carrying up to 67% of sum\|D\| |
| C7(a) 3 values of beta x 29 values of x x 5 values of R | criterion exact; alternating signs for x >= x_+ |
| C7(b) review counterexample (beta = .9, const lr, kappa = 10, y_0 = -3, w = .99, N = 272) | B = 272.5: not non-decreasing (floor(B) = N), B = 273, 273.5: non-decreasing; FISTA = knapsack to 4e-14; 200 random unimodal kernels: 0 mismatches |
| C8 (SC) => unimodal, 314 random schedules (others fail (SC); 69 of 286 unimodal anyway) | 0 violations; Lemma U on 300 cases: 0 |
| C8 harness | (SC) and unimodality hold at 401/401 overdamped kappa for MNIST and CIFAR cosine, warmup-cosine, reversed cosine; peak at s = 0 for 111 (MNIST cosine) and 165 (CIFAR cosine) of the 401 values |

C5 table (cosine, beta = 0.9; "first neg" = first reversed index with P < 0; certified: >= n1 + K* + 2):

| sched | kappa | tail steps n1 | K* | first neg | N^-/N^+ true | bound | \|P_-1\| | bound |
|---|---|---|---|---|---|---|---|---|
| MNIST | 40 | 834 | 88 | 990 | 9.4e-10 | 2.2e-6 | 6.7e-14 | 1.8e-12 |
| MNIST | 50 | 699 | 76 | 833 | 3.9e-8 | 3.4e-5 | 4.1e-16 | 1.2e-14 |
| MNIST | 100 | 450 | 60 | 556 | 7.5e-6 | 1.75e-3 | 1.1e-20 | 4.6e-19 |
| MNIST | 146 | 362 | 54 | 459 | 3.7e-5 | 6.0e-3 | 2.1e-22 | 1.0e-20 |
| MNIST | 300 | 241 | 47 | 325 | 3.0e-4 | 2.7e-2 | 3.7e-24 | 4.5e-23 |
| MNIST | 1000 | 114 | 38 | 182 | 2.3e-3 | 0.13 | 8.0e-27 | 1.1e-25 |
| CIFAR | 40 | 194 | 44 | 273 | 9.7e-4 | 8.0e-2 | 1.1e-8 | 7.9e-8 |
| CIFAR | 100 | 118 | 35 | 181 | 6.5e-3 | 0.42 | 2.8e-10 | 2.4e-9 |
| CIFAR | 300 | 67 | 28 | 118 | 2.6e-2 | 2.0 (vacuous) | 1.6e-11 | 2.0e-10 |

---

## 5. Comparison with data

No row of `records/results.tsv` was opened by this pillar, and no constant was fitted. The only contact with
data is through T1's calibrated band kappa in [50, 146] (one constant, fitted in T1 on 12 points, argmax only).
Model consequences for that band, all from C1, C5 and C6 at the MNIST schedule: every direction in the band is
overdamped on the last 699 (kappa = 50) to 362 (kappa = 146) of the 1200 steps, i.e. from u = 0.42 to
u = 0.70 onward (tail start s = 501 at kappa = 50, 813 at 130, 838 at 146). [Corrected after review.]
Windows 10 to 12 of 12 (steps 900 onward) lie in the common tail for the whole band; window 9 (steps
800 to 899) does only for kappa <= 122.9 (check R7). For those windows T1's statements (Prop A ordering,
Prop B single crossing, C; B' when eps_P < 1, which holds in the band) rest on proofs for heavy ball (C6),
not on the beta = 0 effective-lr approximation, provided the T1 assumptions (B-start) hold. The
early windows are in the underdamped head. There each direction's own negative mass is at most 3.4e-5
(kappa = 50) to 6.0e-3 (kappa = 146) of its positive mass (certified; true 4e-8 to 4e-5). This bounds each
kernel separately; it does not control the sign pattern of D in the head, which mixes directions with
weights of both signs (in 11 of 300 random spectra D changed sign more than once there, carrying up to
67% of sum |D|). So no claim about sign structure of D in the early windows is made. The data gaps listed
in T1 (finite +0.3 windows, accuracy vs loss, u_0 != 0 across tasks) are unchanged.

## 6. Literature delta

- **Bergsma, Dey, Hestness, arXiv:2509.25380.** Has the beta = 0 kernel (App. J.3, curvature form) and the
  empirical observation that a very large beta1 moves the best placement slightly earlier (App. E.3, Fig. 18;
  per `lit/data-placement.md`). Not there: any heavy-ball kernel theory. C4 at most suggests a mechanism
  for that shift in model M (delivered fraction 1 - beta^{R-s}; strictly decreasing terminal layer of at
  least L steps). [Corrected after review: no result here relates beta to the optimal placement or gives
  the size of the shift.] The terminal-layer description itself is new relative to them.
- **Hara, Nitanda, Maehara 2019 (SGD-influence).** The unrolled influence through prod(1 - eta_t h) for plain SGD.
  C0 is the heavy-ball adjoint of the same object; that an adjoint can be computed backwards is standard. The
  observation that the persistence sequence is itself a Polyak heavy ball run on the reversed schedule from rest
  was not found there or in the other four papers.
- **Wen et al., arXiv:2610.29348.** Plain SGD / SDE theory; momentum only in experiments and in the FISTA solver
  (`lit/wen-2610.29348.md`, Q3(e)). Nothing of C0 to C8 is there.
- **Zhu et al., arXiv:2605.25698.** Constant lr, one-pass SGD, no momentum; bang-bang threshold under a budget.
  C7(b) is a corrected statement of that structure for momentum kernels; the threshold form itself is theirs
  (and generic fractional knapsack).
- **Mori, Sarao Mannelli, Mignacco, arXiv:2409.18061.** Online SGD without momentum, ODE limit, PMP. No overlap
  with the momentum results.
- **Classical ingredients, to be cited, not claimed:** positivity of overdamped heavy-ball impulse responses at
  constant lr; the critical-damping boundary (1 - sqrt beta)^2 and the
  2x2 per-mode heavy-ball matrix (Polyak; Goh 2017, Distill, as noted in `lit/lr-kernel.md`); invariant quadratic
  forms of 2x2 elliptic maps; discrete Sturm/Riccati comparison for second-order recursions (used in C5.2).
- **New relative to these five papers** (as far as `LITERATURE.md` and `lit/*.md` record): positivity and strict
  TP2 of heavy-ball kernels for any lr schedule in the overdamped regime (C1, C2), hence Props B, B', C for
  momentum; the exact effective-lr factorization with explicit two-sided bounds and the exact last-step factor
  1 - beta (C3); the schedule-only terminal-layer certificate (C4(d)); the schedule-only unimodality criterion
  with h/(1 - beta) (C8); the corrected T2.4 statements (C7). C5 is an explicit but loose bound; its ingredients
  are classical.

## 7. Limitations

- Everything is per eigendirection of a shared Hessian (model M). For non-commuting H_o, H_n (model M2) lam_t
  enters the transition matrix, and none of C1 to C8 is claimed there.
- C5's bound is rigorous but loose: 30x to 300x on the negative mass for MNIST kappa 40 to 1000, and vacuous for
  CIFAR at kappa >= 300. The loss comes mostly from summing |Q| over both signs after K*, and from the
  frozen-form norm near critical damping.
- C3's envelope is 5x to 10x wider than the true log-ratio at the peak (e.g. MNIST kappa = 100: true +0.043,
  envelope [-0.24, +0.27]), because it multiplies worst-case per-step errors over the whole tail. It is a bound,
  not an improved approximation. On the underdamped head no comparison is made.
- C3, C4(c,d), C5, C6 assume a non-increasing lr on the range used (true for cosine; not for warmup). C1, C2,
  C4(a,b), C7(a) and C8 do not.
- C8's application to the harness schedules is a check on a 401-point kappa grid per schedule, not a proof for
  every kappa (although (SC) changes only at the finitely many thresholds h = (1-beta)(1/eta_s - 1/eta_{s-1})).
- Props B and B' with momentum keep T1's (B-start): constant base, start at the old optimum, zero velocity.
  The MNIST harness carries velocity across tasks (u_0 != 0), which is outside them. The CIFAR runner resets
  the optimizer (u_0 = 0).
- Prop B with heads (C6) needs the margin |w - lam0| > (1 - lam0) eps_P (and B' needs eps_P < 1). eps_P is
  tiny in the T1 band: max |P_-1| <= 4.8e-16 for MNIST kappa in [50, 1000], 1.1e-8 for CIFAR kappa in [40, 300]
  (computed on a 300-point grid, check R7). [Corrected after review: the first version said "<= 1e-12 MNIST,
  <= 1e-7 CIFAR" without a kappa range; just above the overdamped threshold it is larger, 2.7e-10 for MNIST
  kappa in [31.7, 50] and 1.7e-4 for CIFAR kappa in [13.3, 40].] The statement says nothing about the head
  windows, and in 11 of 300 random spectra D changed sign there.
- C5's bound is sensitive to gamma: with gamma = 0.01 (x_+ - x_-) the MNIST kappa = 100 bound is 1e31; the
  table uses the best gamma on a grid (each choice is valid).
- Minibatch noise, finite buffers and multi-task streams (MODEL2 (N2), (B2), (S2)) are not treated.

## 8. Adversarial review and repairs

Review: `pillars/C/REVIEW.md` (independent code `pillars/C/attack.py`, not edited here). Every finding, and
what was done. New checks are in `checks/c_repair.py` (R-numbers) and in the C3(e) block of `checks/c_check.py`;
both print ALL PASS after the repairs.

| # | finding (verdict) | action | re-verification |
|---|---|---|---|
| — | C0 (holds) | none | — |
| R1 | C1, C2, C3(a)-(d), C8: (OD-tail) allowed beta = 0 with X = x_- = 1, where G can vanish (beta = 0, x = (0.5, 1, 0.3): G = (0, 0.7, 0.3)) (gap) | Assumption repaired: beta in (0,1) with X <= x_-, or beta = 0 with X < 1. C1's frozen facts now treat beta = 0 separately (mu_1 = 1 - X > 0, mu_2 = 0); C3's bound a_k(1+e_k) <= v_-(X) < 1 restated. All proofs go through unchanged otherwise | counterexample reproduced; beta = 0, X < 1: positivity, monotone P, TP2 on 400 random each; beta in (0,1) with x_- attained: 400 random; 0 violations |
| R2 | C3(e)(ii) "G_eff changes sign iff some a_t > 1" (false: needs t >= 1; MNIST kappa = 1200.001) | Restated exactly: number of sign changes = #{t in [1, R-1] : a_t > 1}, with proof; harness threshold kappa > R eta_0/eta_1 | 10 harness values incl. kappa = R + 0.001, 300 random schedules: 0 mismatches |
| R2' | C3(e)(ii) "heavy ball stays bounded for every x_t < 2(1+beta)" (false for varying lr) | Withdrawn; kept only for constant lr (C7(a)). Labelled FAILED for varying lr in the status table | review's switched example reproduced: spectral radius 5.22, \|P_-1\| = 6.5e71 |
| R3 | Sec. 4 MNIST G_eff sign counts 1, 179 (underflow artefacts) | Recounted in sign space: 322, 603. Check rewritten | as R2 |
| R4 | C4(d) "L >= 1 for every beta > 0" (false for beta < 1/4) | Replaced by "L >= 1 iff h eta_{R-1} < beta; in particular for beta > 1/4 under (OD)"; review counterexample and the exact last-step criterion added. Main implication unchanged; C8 unaffected (it assumes M_{n_b} <= beta^{n_b}) | counterexample reproduced (ratio 0.700); 600 random (beta in (0,1)): xr_0 < beta => last step decreasing, 0 violations; exact criterion 0 mismatches |
| — | C4(a)-(c), C5, C6(A), (B_delta), (C_delta), C7(a) (hold) | C5: xi_R := xi_{R-1} defined; gamma sensitivity noted in section 7 | c_check.py unchanged checks pass |
| R5 | C6(B'_delta) uses eps_P < 1 without assuming it (false) | eps_P < 1 added to the statement; proof now states the identity it uses; counterexample recorded | review counterexample reproduced (dD(2)/dlam0 = -0.0042, eps_P = 3.10); 300 random cosine spectra with heads and eps_P < 1: 0 violations |
| R6 | C7(b) budget convention (gap) | Stated: T2's equality budget (B) sum lam = B, which is T2's convention (T2.md section 1). Inequality budgets are excluded, with an explicit counterexample | G = (-0.5, 0.2, 1, 0.4, -0.3), B = 4.5: criterion says non-decreasing (true under "="), LP optimum under "<=" is (0,1,1,1,0) |
| R7 | Sec. 5: "windows 9 to 12 in the common tail for the whole band" (overclaim); "cannot produce visible sign structure" (not implied); eps_P figures without kappa range (false near threshold) | Windows 10-12 for the whole band, window 9 only for kappa <= 122.9; sign-structure sentence replaced by what C5 actually bounds; eps_P figures given per kappa range | tail starts 501..838 recomputed; max \|P_-1\| per range: MNIST [31.7, 50] 2.7e-10, [50, 1000] 4.8e-16; CIFAR [13.3, 40] 1.7e-4, [40, 300] 1.1e-8 |
| R8 | Sec. 6: "C4 gives the mechanism and size of that shift" (overclaim) | Now "at most suggests a mechanism"; no beta-to-placement result is claimed. Classical constant-lr positivity added to the cite-not-claim list | — |

### Final labels and Lean candidates

Lean candidate = a finite statement (finite sums, products, recursions, inequalities, algebra over a fixed
finite horizon R) that survived review, with no limits, special functions beyond sqrt, or numerics.

| id | final label | Lean candidate |
|---|---|---|
| C0 | PROVED | yes: (C0.1) recursion, G = P_s - P_{s-1}, telescoping mass 1 - P_{-1}, Volterra form; pure finite linear algebra over R steps |
| C1 | PROVED under repaired (OD-tail) | yes: induction on n with the cone invariant 0 <= r_n <= r_-(X); needs sqrt and the quadratic-root facts, all algebraic |
| C2 (A) | PROVED under (OD) | yes: induction on c_n(h) and the ratio identity; finite |
| C2 (B), (B'), (C) | PROVED under (OD), (B-start) | (B) yes (finite sign-change argument, after (A)); (B'), (C) yes, short |
| C3 (a)-(c) | PROVED under (OD-tail), (D) | (a) yes (exact factorization); (b) yes (closed form and bounds of e^+, algebraic with sqrt); (c) partly (convexity/tangent iteration is finite but needs a convexity lemma) |
| C3 (d) | PROVED | no (log-envelope; real logs, numerics-driven use) |
| C3 (e)(i), (ii) | PROVED | yes: last step ratio 1 - beta; sign-change count = #{t >= 1 : a_t > 1} (finite sign products) |
| C3 (e) boundedness for varying lr | FAILED (withdrawn) | no |
| C4 (a), (b) | PROVED | yes: finite sums and the sandwich |
| C4 (c) | PROVED under (D) | yes: geometric-sum inequalities |
| C4 (d) | PROVED (corrected L >= 1 criterion) | yes: M_n < beta^n => strict decrease; L >= 1 iff xr_0 < beta; x_- < beta iff beta > 1/4 |
| C5 | PROVED UNDER ASSUMPTION (D), head in (x_-, x_+ - gamma); rigorous but loose | no (trigonometric comparison sequence, arccos, quadratic-form norms; heavy) |
| C6 (A), (B_delta), (C_delta) | PROVED UNDER ASSUMPTION (D) | (C_delta) yes (product-of-bounds inequality); (A), (B_delta) yes given C2 |
| C6 (B'_delta) | PROVED UNDER ASSUMPTION (D) and eps_P < 1 (false without it) | yes, short, given C1 |
| C7 (a) | PROVED | partial: the real-root cases and the stability threshold are algebraic; the complex case uses sin/arccos (no) |
| C7 (b) | PROVED for the equality budget sum lam = B | yes: combinatorial (top-k of a strictly unimodal tie-free sequence) |
| C8 | PROVED UNDER ASSUMPTION (SC), 0 < beta < 1, P > 0, a < 1 (beta = 0: strict increase FALSE, R = 4 counterexample) | yes: Lemma U and the sign-pattern argument are finite inequalities; the harness application is numerics (no) |
| Sec. 5 data statements | computations on a kappa grid | no |

