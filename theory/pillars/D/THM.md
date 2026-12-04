# Pillar D: the peak law (floor, momentum, curvature spectrum, other lr schedules)

This pillar extends T1 Cor 1. That corollary covers beta = 0 and cosine with no floor, and finds the hump
peak at t(1 + t^2) = kappa/pi. The pillar does four things:
- characterizes the kernel's critical points exactly when the cosine has a floor;
- relates the heavy-ball kernel to the effective-lr kernel through an exact identity and a measured lag law;
- gives the peak and the width for a spectrum of curvatures in closed form, and fits it to existing data;
- states the general peak condition for any lr schedule.

Unequal Hessians (the peak shift) are pillar B's subject and are not treated here.

Checks (run from `theory/`; each prints PASS/FAIL per item and exits nonzero on any failure):

```
python3 pillars/D/checks/d1_floor.py      # D0, D1     21/21 pass, ~2 s
python3 pillars/D/checks/d2_momentum.py   # D2         13/13 pass, ~2 s
python3 pillars/D/checks/d3_spectrum.py   # D3          9/9 pass, ~5 s
python3 pillars/D/checks/d4_schedules.py  # D4          7/7 pass, ~4 s
python3 pillars/D/checks/d5_data.py       # data        2/2 pass, ~4 s (reads records/results.tsv)
```

`pillars/D/checks/dlib.py` holds the shared closed forms. Discrete kernels always come from `model.py`
(`model.G`, the costate of model M). `d2_momentum.py` also recomputes them independently with `model2.grad_lam`.

---

## 1. Model and assumptions

**Model.** Model M (MODEL.md), which is the H_o = H_n special case of model M2 (MODEL2.md; `model2.py` reduces
to it exactly, check (1) of `checks/model2_check.py`). Per eigendirection with curvature h, normalized position
y (y = 0 new optimum, y = 1 old optimum) and normalized velocity u:

    u_{t+1} = beta u_t + h (y_t - lam_t),   y_{t+1} = y_t - eta_t u_{t+1},   t = 0..R-1.

The **kernel** is `G(s) = d y_R / d lam_s` (T1 Thm 1; it does not depend on y_0, u_0). Then
`dF/dlam_s = sum_i c_i (y_{R,i} - w) G_i(s)`, which matches model2's costate
`dF/dlam_t = q_t . (g_old - g_new)`.

Assumptions, each used only where cited:

- **(M)** Model M: quadratic tasks, shared Hessian, expected gradients, heavy ball in the PyTorch
  convention, any lr schedule eta_t > 0, weighted final loss. These are (Q), (S), (E), (HB), (W) of
  MODEL.md.
- **(B0)** beta = 0.
- **(Stab)** `0 < h eta_t < 1` for t >= 1 under (B0). Under momentum, D2(c) uses
  `0 <= h eta_t / (1 - beta) <= 2` instead.
- **(Cont)** Continuum kernel. Write `eta_s = eta_0 e(s/(R-1))` with a normalized schedule
  `e: [0,1] -> (0, 1]`, e(0) = 1 or max e = 1, and `E(u) = int_u^1 e`. Fix the effective curvature
  `kappa = h eta_0 R / (1 - beta)`. The continuum kernel is

      K_kappa(u) = kappa e(u) exp(-kappa E(u)).

  Under (B0), `R G(s) -> K(u_s)` with relative error at most `exp((kappa^2 + 3 kappa)/R) - 1`. This is
  T1 Cor 1(a). Its proof uses only that e is nonincreasing with values in [0, 1], so it covers the
  floored cosine verbatim. **The bound is useful only for kappa^2 << R.** At R = 1200 it is 1.28 at
  kappa = 30, 5.3e3 at kappa = 100 and 7.9e32 at kappa = 300, so it is vacuous across the harness range.
  At the harness kappa the continuum-discrete link is numerical (D1(h): the discrete beta = 0 hump matches
  u1 to 3.5e-4 at R = 1200 and 9.5e-4 at R = 500). For beta > 0, K is the effective-lr kernel (beta = 0 at lr eta/(1 - beta)), and
  D2 quantifies how far the heavy-ball kernel is from it.
- **(Cos_eps)** Cosine with floor: `e(u) = eps + (1 - eps)(1 + cos pi u)/2` with `eps = eta_min/eta_0` in
  [0, 1). This is `model.cosine` divided by eta_0. MNIST has eps = 0.01 and R = 1200; the CIFAR runner has
  eps = 0.001 and R = 500. Here `E(u) = eps (1-u) + (1-eps)(theta - sin theta)/(2 pi)` with
  `theta = pi (1-u)`.
- **(Spec)** Curvature spectrum: a finite nonnegative measure mu on [kappa_1, kappa_2], with
  0 < kappa_1 <= kappa_2 < infinity. The response kernel is `Kbar = int K_kappa dmu(kappa)`.
  - In model M the first-order window response is `sum_i c_i (y_{R,i} - w) G_i`, so mu is
    "c(kappa) times residual". (Spec) needs it to be nonnegative.
  - In the data model of section 5 the residual is almost constant for kappa >= 12. Using the beta = 0,
    no-floor form `y_R = 0.3 + 0.7 e^{-kappa/2} + O(1/R)` as a rough guide, the relative perturbation of the
    residual w - y_R at kappa = 12 is `0.7 e^{-6}/(w - 0.3)`: 0.87% at w = 1/2 and 0.35% to 0.47% at
    w = 2/3 to 4/5. So mu ∝ c(kappa) up to about 1%. (The data model itself has beta = 0.9 and a floor, where
    E(0) = 0.505 instead of 1/2; this is a heuristic, not a bound.)
  - A **power-law spectrum** has `dmu ∝ kappa^{-alpha} dkappa` on [kappa_1, kappa_2] with alpha < 2.
    alpha = 1 is log-uniform.

Notation:
- `t0(k)` is the real root of `t(1 + t^2) = k/pi`, by Cardano.
- `u*(k) = (2/pi) arctan t0(k)` is T1's peak.
- E1 is the exponential integral, and `P(a, x)` is the regularized lower incomplete gamma function.

---

## 2. Statements with labels

| id | statement (short) | label |
|---|---|---|
| D0 | (B0)+(Stab), discrete: G(s+1) >= G(s) iff d_s := 1/eta_{s+1} - 1/eta_s <= h (T2.1). G is unimodal for **every** h in (0, 1/max_{t>=1} eta_t) **iff** the clipped increments clip(d_s, 0, 1/max eta) are nondecreasing in s. Sufficient: 1/eta convex | PROVED |
| D1(a) | For **kappa > 0** (Consistency fix (integration, 2026-11-18): hypothesis was implicit; at kappa = 0 the kernel is identically 0, lean/README-pillarD.md): (Cos_eps): critical points of K are the roots of `(1-eps) t (1+t^2)/(1 + eps t^2)^2 = kappa/pi`, t = tan(pi u/2) | PROVED |
| D1(b) | p := (1/e)' is unimodal on (0,1), max at u_c = arccos(c*)/pi with c* = (b - sqrt(b^2+8a^2))/(2a), a = (1-eps)/2, b = (1+eps)/2; max value P(eps) = a pi sqrt(1-c*^2)/(b + a c*)^2 = (9 pi/(16 sqrt 3)) eps^{-3/2} (1 + O(eps)) | PROVED |
| D1(c) | kappa < P(eps): K rises on [0,u1], falls on [u1,u2], rises on [u2,1] (u1 < u_c < u2). kappa >= P(eps): K strictly increasing, max at u = 1 | PROVED |
| D1(d) | for kappa < P(eps), main peak t1 = tan(pi u1/2): t0(kappa) <= t1 <= t0(kappa (1+eps t_c^2)^2/(1-eps)); fixed-point iteration from t0(kappa) increases to t1. P(eps) is strictly decreasing, and for fixed kappa, u1 is strictly increasing in eps on [0, eps_max(kappa)), where P(eps_max) = kappa (the floor delays the peak while the hump exists; for eps >= eps_max there is no hump) | PROVED (range added after review) |
| D1(e) | du1/deps at eps = 0 equals (2/pi) t(1+2t^2)/(1+3t^2), t = t0(kappa). Remainder: relative error of the first-order shift <= eps (1 + 1.5 t^2) when eps <= 0.4, eps t^2 <= 1/2 and kappa < P(eps); sharp as kappa -> 0, where the relative error -> eps | coefficient PROVED; the original bound 1.5 eps t^2 is FALSE (review); repaired bound CONJECTURE WITH NUMERICAL SUPPORT (3785 cases, max ratio 1.000000; fails at eps = 0.5) |
| D1(f) | endpoint vs hump: r(kappa) = log K(1)/K(u1) = log eps - log e(u1) + kappa E(u1) has dr/dkappa = E(u1) > 0 on (0, P(eps)), and r increases from log eps to r(P-) = log eps - log e(u_c) + P E(u_c) > 0 (0.1285 at eps = 0.01, 0.1289 at 0.001). For each rho in (eps, e^{r(P-)}) there is a unique kappa_rho(eps) in (0, P) with K(1) = rho K(u1); for other rho there is none. The endpoint overtakes the hump at kappa_x(0.01) = 812.0 and kappa_x(0.001) = 25836 | PROVED (range added after review; thresholds computed numerically from the exact formula) |
| D1(g) | window masses (continuum, beta = 0) M_k = exp(-kappa E(b_k)) - exp(-kappa E(a_k)) exactly. For any nonincreasing e and equal-width windows, M_last / max_{k<last} M_k is strictly increasing in kappa | PROVED |
| D1(h) | discrete beta = 0 kernel at the harness settings: hump peak = u1(kappa, eps) to 3.5e-4 (R = 1200, eps = 0.01) and 9.5e-4 (R = 500, eps = 0.001) for kappa in [30, 300] | NUMERICAL (the T1 Cor 1(a) bound is vacuous here) |
| D2(a) | any real beta, any schedule: G(s) = h eta_s A(s) + beta G(s+1), A(s) = 1 - sum_{j>s} G(j) | PROVED |
| D2(b) | sum_s G(s) = 1 - dy_R/dy_0 (u_0 fixed) | PROVED |
| D2(c) | -1 < beta < 1. Lag decomposition: G = L_beta Gt + rho, where Gt is the effective-lr beta = 0 kernel and L_beta Gt(t) = (1-beta) sum_k beta^k Gt(t+k) (for beta >= 0 a forward geometric average with mean lag beta/(1-beta) steps). If 0 <= h eta_t/(1-beta) <= 2: \|E(t)\| <= \|beta\|/(1-beta) TV_t(G) and \|rho(t)\| <= (1-\|beta\|)^{-1} max_{j>=t} h eta_j max_{j>t} \|E(j)\|. For 0 <= beta < 1 these are the original bounds | PROVED (restated with \|beta\| after review: the signed form fails for beta < 0. The TV form is loose by 8x at kappa = 10 to 67x at kappa = 300 on the harness schedules) |
| D2(d) | 0 <= beta < 1: if g := G - beta G(.+1) is >= 0 and nonincreasing on [s0, R-1], then G is nonincreasing there: momentum never puts the peak later than the peak of g | PROVED (for 0 <= beta < 1; FALSE for beta < 0, counterexample in the proof, section 3) |
| D2(e) | lag law: s_peak(beta) = s_peak(effective-lr beta = 0) - beta/(1-beta) + O(1/R) at fixed (kappa, eps, beta), for the main hump with kappa <= P(eps)/3. Formal first-order expansion (corrected after review): G(s) = Gt(s + c) - (c/R^2) K(u) Qt(u) + O(R^{-3}) away from a c-step end layer, c = beta/(1-beta), Qt(u) = kappa^2 int_u^1 e^2 - kappa e(u); Qt' = -kappa (e' + kappa e^2) vanishes at the peak, so the shape term does not move the argmax at first order | CONJECTURE WITH NUMERICAL SUPPORT (formal derivation; peak deviation <= 0.10 step at R = 19200 for beta = 0.9; expansion residual falls ~1/R in 6 cases) |
| D2(f) | harness settings: heavy-ball peak = u1(kappa, eps) - 9/R to within 0.65 steps (MNIST) and 1.2 steps (CIFAR) for kappa in [30, 300] | CONJECTURE WITH NUMERICAL SUPPORT (exact at the 10 computed kappa values) |
| D3(a) | (Spec): Kbar(u) = e(u) phi(E(u)), phi(z) = int kappa e^{-kappa z} dmu. Power law: phi ∝ Gamma(2-alpha) z^{alpha-2} [P(2-alpha, kappa_2 z) - P(2-alpha, kappa_1 z)]. Log-uniform: phi = (e^{-kappa_1 z} - e^{-kappa_2 z})/(z L), L = log(kappa_2/kappa_1). Mass on [u,1]: T(E(u)), T(z) = int (1 - e^{-kappa z}) dmu = 1 - [E1(kappa_1 z) - E1(kappa_2 z)]/L (log-uniform) | PROVED |
| D3(b) | general spectral peak law: (log Kbar)'(u) = e(u) [psi(E(u)) - (1/e)'(u)], with psi(z) the mean of kappa under kappa e^{-kappa z} dmu. Critical points solve **e'(u) + kappa_eff(u) e(u)^2 = 0, kappa_eff(u) = psi(E(u)) in [kappa_1, kappa_2]** | PROVED |
| D3(c) | cosine without floor, any mu on [kappa_1, kappa_2]: global peak in [u*(kappa_1), u*(kappa_2)] | PROVED |
| D3(d) | cosine without floor, power-law mu: Kbar unimodal; peak = unique root of Lambda(u) = chi(E(u)), where Lambda = sin th (th - sin th)/(1 - cos th)^2 (th = pi(1-u)) rises from 0 to 2/3, and chi(z) = z psi(z), the mean of s^{1-alpha} e^{-s} truncated to [z kappa_1, z kappa_2], is strictly increasing | PROVED |
| D3(e) | scale-free limit (mu = kappa^{-alpha} dkappa on (0, inf), alpha < 2): chi = 2 - alpha. alpha <= 4/3: no interior peak, Kbar increasing (the peak is set by the upper cutoff). 4/3 < alpha < 2: peak at Lambda(u) = 2 - alpha | PROVED |
| D3(f) | width law: under the mass-normalized Kbar, Z = E(U) has the law of X/kappa conditioned on X/kappa <= E(0), with X ~ Exp(1) independent of kappa ~ mu. Without truncation Var log Z = pi^2/6 + Var_mu(log kappa) (log-uniform: + L^2/12) and E log Z = -gamma - E log kappa. For the cosine **without floor**, quantiles in u are explicit via Kepler's equation th - sin th = 2 pi z (with a floor, invert E numerically) | PROVED (law and untruncated moments). Truncation effect 1.7e-3 on Var at the fitted spectrum (numerical) |
| D3(g) | polynomial tails e = (1-u)^p: Lambda = p/(p+1) is constant. Mixture peak at chi(E(u)) = p/(p+1). Log-uniform with kappa_1 E -> 0: kappa_2 E(u) = a_p, where a_p/(e^{a_p} - 1) = 1/(p+1) | PROVED |
| D4(a) | continuum, any continuous piecewise-C^1 e > 0: (log K)' = e (kappa - (1/e)'); the peak condition is **e' + kappa e^2 = 0**; K is unimodal for every kappa > 0 iff ((1/e)')^+ is nondecreasing | PROVED |
| D4(b) | closed forms for the global peak: constant and reversed cosine (u = 1); linear decay to eps (u = 0 if kappa <= 1 - eps); WSD-linear; step 1 / 0.1 / 0.01 (switches at kappa = ln10/0.025 = 92.1 and ln10/0.0025 = 921); floored cosine (u1(kappa, eps) if kappa < kappa_x(eps), else u = 1, by D1(f)); warmup-cosine (u = w + (1-w) u1((1-w) kappa, eps) if (1-w) kappa < kappa_x(eps), else u = 1); polynomial tail (u = 0 if kappa <= p, else 1 - u* = (p/kappa)^{1/(p+1)}) | PROVED (small-kappa cases and endpoint comparison added after review; agrees with discrete beta = 0 at R = 20000 to 2e-3 in u, 49 + 19 + 6 cases) |
| D4(c) | heavy ball on linear, WSD, cosine and warmup-cosine: same lag beta/(1-beta) (within 2.1 steps at R = 1200, 1.1 at R = 4800) | CONJECTURE WITH NUMERICAL SUPPORT |
| Data | a log-uniform spectrum (3 constants, fitted on the 12-point 2% curve) has lower RMSE than one kappa (2 constants) in sample (0.067 -> 0.051 pp) and out of sample, nothing refitted (10%: 0.063 -> 0.043; base 0.1: 0.351 -> 0.276; base 0.5: 0.105 -> 0.103). Every one of these differences is below the curve's mean half-CI (0.09 to 0.18 pp), so the data do not distinguish the spectrum from a single kappa. The point-estimate peak window is matched on all 4 curves (single kappa also matches), but no measured peak window is CI-resolved from its neighbours. The base-0.1 curve misses windows 2 and 3, which are CI-resolved above 0 while every nonnegative spectrum predicts about 0 | CONSISTENT, NOT DISCRIMINATING (peak window as point estimate; RMSE gains unresolved); FAILS on base-0.1 windows 2-3 |

---

## 3. Proofs

### D0 (discrete, beta = 0)

By T2.1 (equivalently, the ratio `G(s+1)/G(s) = eta_{s+1}/(eta_s (1 - eta_{s+1} h))` with both G values positive
under (Stab)), `G(s+1) >= G(s)` iff `eta_{s+1} >= eta_s - eta_s eta_{s+1} h` iff `d_s <= h`, and the same holds
with strict inequalities. Let hbar = 1/max_{t>=1} eta_t, and let `dhat_s = clip(d_s, 0, hbar)`.

*Sufficiency.* Suppose dhat is nondecreasing and h is in (0, hbar). Then `d_s <= h` iff `dhat_s <= h`, because
h > 0 and h < hbar. The set {s : dhat_s <= h} is therefore an initial segment of {0..R-2}. So G is
nondecreasing up to some s* and decreasing after it.

*Necessity.* Suppose dhat_s > dhat_{s'} for some s < s'. Then dhat_{s'} < hbar, so `dhat_{s'} = max(d_{s'}, 0)`.
Also `min(d_s, hbar) >= dhat_s > dhat_{s'}`. Pick h in `(dhat_{s'}, min(d_s, hbar))`, which is nonempty and lies
in (0, hbar). Then d_s > h (G falls at s) and d_{s'} < h (G rises at s'). So G has an interior local minimum
between s and s' and is not unimodal.

If 1/eta is convex, d is nondecreasing, and so is any clip of it. ∎

Two remarks. A rising lr (warmup, reversed schedules) has d <= 0, so it never breaks unimodality. A downward
step breaks it, because d jumps up and then falls back to 0.

### D1 (cosine with floor, continuum)

**(a)** (Needs kappa > 0; Consistency fix (integration, 2026-11-18).) On (0,1), K > 0 and `(log K)' = e'/e + kappa e`. Since `e'/e = -e (1/e)'`, this is
`(log K)' = e (kappa - p)` with `p = (1/e)' = -e'/e^2 = (1-eps)(pi/2) sin(pi u)/e^2`.

Put x = pi u/2 and t = tan x, so cos^2 x = 1/(1+t^2). Then:
- `e = eps + (1-eps) cos^2 x = (1 + eps t^2)/(1+t^2)`;
- `sin(pi u) = 2 sin x cos x = 2t/(1+t^2)`.

Hence `p = (1-eps) pi t/(1+t^2) * (1+t^2)^2/(1+eps t^2)^2 = pi (1-eps) t (1+t^2)/(1+eps t^2)^2`. Critical
points are p = kappa. At eps = 0 this is T1's `t(1+t^2) = kappa/pi`.

**(b)** (Needs eps > 0; Lean fix, 2026-11-19: at eps = 0, P(eps) is 0/0 and u_c = 1, and the eps = 0 case is T1 Cor 1(b). (b)-(c) are formalized for eps in (0,1), `lean/GapPeak.lean`.) Write c = cos(pi u), a = (1-eps)/2, b = (1+eps)/2 (so a + b = 1 and b - a = eps). Then:
- `e = b + a c >= b - a = eps > 0`;
- `sin(pi u) = sqrt(1-c^2)` on (0,1);
- `p = a pi f(c)` with `f(c) = sqrt(1-c^2)/(b + a c)^2`.

Differentiate:

    d log f/dc = -c/(1-c^2) - 2a/(b+ac) = (a c^2 - b c - 2a) / ((1-c^2)(b+ac)).

The denominator is positive on (-1,1). The numerator `q(c) = a c^2 - b c - 2a` is a convex quadratic with
`q(-1) = b - a = eps > 0` and `q(1) = -(a+b) = -1 < 0`. So its two real roots satisfy r1 in (-1,1) and r2 > 1,
and q > 0 on (-1, r1) and q < 0 on (r1, 1). The root is `r1 = c* = (b - sqrt(b^2 + 8a^2))/(2a)`.

So f increases in c on (-1, c*) and decreases on (c*, 1). Since c = cos(pi u) is strictly decreasing in u, p
is strictly increasing on (0, u_c) and strictly decreasing on (u_c, 1), where `u_c = arccos(c*)/pi`. Also
p(0) = p(1) = 0, using e(1) = eps > 0. The maximum is `P = a pi f(c*)`.

Asymptotics as eps -> 0: put c* = -1 + delta. From q(c*) = 0 we get `eps = delta (2a + b) - a delta^2`, so
`delta = (2/3) eps (1 + O(eps))`. Then:
- `1 - c*^2 = delta (2 - delta) = (4/3) eps (1 + O(eps))`;
- `b + a c* = eps + a delta = (4/3) eps (1 + O(eps))`.

Hence `P = (pi/2) sqrt(4 eps/3) / (16 eps^2/9) (1 + O(eps)) = (9 pi/(16 sqrt 3)) eps^{-3/2} (1 + O(eps))`.

**(c)** The sign of (log K)' is the sign of kappa - p, because e > 0.
- If 0 < kappa < P: by (b) and continuity, p = kappa has exactly one root u1 in (0, u_c) and exactly one root
  u2 in (u_c, 1). Also p < kappa on [0, u1) ∪ (u2, 1] and p > kappa on (u1, u2).
- If kappa = P: p <= kappa with equality only at u_c, so K is strictly increasing.
- If kappa > P: p < kappa everywhere.

In every case (log K)'(1) = eps kappa > 0. This is the uptick found by the T1 review.

**(d)** Assume kappa < P(eps), so that u1 and t1 exist by (c). Let `g_eps(t) = (1-eps) t (1+t^2)/(1+eps t^2)^2`. Then:

    d log g_eps/d eps = -1/(1-eps) - 2t^2/(1+eps t^2) < 0  for t > 0,

so g_eps(t) < g_0(t) = t(1+t^2). The roots of `g_eps = kappa/pi` are the fixed points of
`Phi(t) = t0(kappa (1+eps t^2)^2/(1-eps))`, because `g_eps(t) = kappa/pi` iff
`t(1+t^2) = (kappa/pi)(1+eps t^2)^2/(1-eps)` and `t(1+t^2)` is a bijection of [0, inf). Phi is strictly
increasing.

- *Lower bound:* `t0(kappa) <= Phi(t0(kappa))`, since (1+eps t^2)^2/(1-eps) >= 1.
- *The iteration increases to t1:* t1 is the smallest positive fixed point. On (0, t1),
  `g_eps < kappa/pi`, which is equivalent to Phi(t) > t. So the iterates t_{n+1} = Phi(t_n), started at
  t0(kappa) <= t1, are increasing and bounded by t1 (Phi is monotone and Phi(t1) = t1). They converge to a
  fixed point in (0, t1], which must be t1.
- *Upper bound:* `t1 < t_c` gives `t1 = Phi(t1) <= Phi(t_c)`.
- *P is strictly decreasing in eps.* P(eps) = pi max_t g_eps(t). For eps < eps', g_eps' < g_eps pointwise on
  t > 0, so P(eps') = pi g_eps'(t') < pi g_eps(t') <= P(eps), where t' is the maximizer for eps'. P is continuous
  (closed form in (b)), P(0+) = infinity by the asymptotics in (b), and P(eps) -> 0 as eps -> 1 (the factor
  1 - eps multiplies a bounded function). So for each kappa > 0 there is a unique eps_max(kappa) in (0, 1)
  with P(eps_max) = kappa, and kappa < P(eps) iff eps < eps_max(kappa).
- *Monotone in eps on [0, eps_max(kappa)).* Take 0 <= eps < eps' < eps_max(kappa), so both t1(eps) and t1(eps')
  exist. On (0, t1(eps)] we have g_eps <= kappa/pi (t1(eps) is the first crossing), hence
  g_eps' < g_eps <= kappa/pi there. So the first crossing for eps' lies strictly to the right: t1(eps') > t1(eps),
  and u1 = (2/pi) arctan t1 is strictly increasing. (At eps = 0, t1 = t0(kappa) and u1 = u*(kappa).) For
  eps >= eps_max(kappa) there is no hump and K is increasing (c), so "u1" is undefined there; the review
  pointed out that the original statement omitted this range.

**(e)** Apply the implicit function theorem to `H(t, eps) = g_eps(t) - kappa/pi` at (t0, 0):
- `dH/dt = 1 + 3 t^2 > 0`;
- `dH/deps = -t(1+t^2)(1 + 2t^2)`.

So `dt1/deps = t(1+t^2)(1+2t^2)/(1+3t^2)`, and with `du/dt = (2/pi)/(1+t^2)` this gives the stated
coefficient.

*Remainder (conjecture).* The original bound "relative error <= 1.5 eps t^2" is false (review): because
g_eps carries the factor (1 - eps), t1 = t0/(1 - eps) (1 + O(t0^2)) for small t0, so the relative error of
the first-order shift tends to eps as kappa -> 0, not to 0. (This limit is elementary: the exact shift is
(2/pi) t0 eps/(1-eps) (1 + O(t0^2)) and the first-order shift is (2/pi) eps t0 (1 + O(t0^2)), so
1 - first/exact -> eps.) The repaired bound eps (1 + 1.5 t^2) is checked by `d1_floor.py` with the exact
shift computed without cancellation (solving for d = t1 - t0 directly): over 12 eps in [1e-6, 0.4] and 400
kappa in [1e-4, 1e5] (3785 cases with eps t^2 <= 1/2 and kappa < P), max (relative error)/(eps (1 + 1.5 t^2))
= 1.000000, attained in the kappa -> 0 limit. It fails at eps = 0.5 (kappa = 1.74: 0.676 against 0.657), so
the range eps <= 0.4 is needed. No proof is offered.

**(f)** We have K(1) = kappa e(1) e^0 = kappa eps and `K(u1) = kappa e(u1) exp(-kappa E(u1))`, which gives the
formula for r. For kappa < P, u1(kappa) is C^1 by the implicit function theorem, because
p'(u1) > 0 strictly on (0, u_c). By the envelope argument,

    dr/dkappa = d/dkappa [log eps + log kappa] - d/dkappa [log K(u1(kappa); kappa)]
              = 1/kappa - (1/kappa - E(u1)) - (d log K/du)(u1) u1'(kappa)
              = E(u1) > 0.

The last term vanishes because (log K)'(u1) = 0. Limits:
- as kappa -> 0, u1 -> 0 (u1 is the root of p = kappa on (0, u_c) and p(0) = 0), so r -> log eps < 0;
- as kappa -> P-, u1 -> u_c and r -> r(P-) = log eps - log e(u_c) + P E(u_c). At kappa = P, K is strictly
  increasing (c), so K(1) > K(u_c) and r(P-) > 0. Numerically r(P-) = 0.1290, 0.1289, 0.1285, 0.1242 at
  eps = 1e-4, 1e-3, 1e-2, 0.1.

r is continuous and strictly increasing on (0, P), so it crosses the level log rho exactly once there iff
log eps < log rho < r(P-), that is rho in (eps, e^{r(P-)}) (about (eps, 1.137) for eps <= 0.01). This range
contains rho = 1, so kappa_x is well defined. (The original text said "for each rho"; the review supplied
the range.) For kappa >= P there is no hump and the global maximum is at u = 1.

**(g)** `d/du exp(-kappa E(u)) = kappa e(u) exp(-kappa E(u)) = K(u)`, which gives the window masses. For the
monotone ratio, write c = E(1 - 1/W) for the last window's integrated lr. For window k < W, write
a = E(right edge) and b = E(left edge). Since e is nonincreasing:
- a >= c > 0;
- `b - a = int_window e >= int_last e = c`.

Then `log(M_W/M_k) = log(1 - e^{-kappa c}) + kappa a - log(1 - e^{-kappa (b-a)})`, and

    d/dkappa log(M_W/M_k) = [zeta(kappa c) - zeta(kappa (b-a))]/kappa + a,   zeta(x) = x/(e^x - 1).

zeta is strictly decreasing and kappa c <= kappa (b-a), so the bracket is >= 0, and the derivative is
>= a > 0. The minimum over k of strictly increasing functions is strictly increasing. ∎

### D2 (heavy ball; (a), (b) for any real beta, (c) for -1 < beta < 1, (d) for 0 <= beta < 1; any schedule)

**(a)** Let `(px_t, pu_t) = e_1^T A_{R-1} ... A_t`, with (px_R, pu_R) = (1, 0). By T1 Thm 1,
`G(t) = h (eta_t px_{t+1} - pu_{t+1})`. From `e_1^T Phi(R, t) = (px_{t+1}, pu_{t+1}) A_t` and
`A_t = [[1 - eta_t h, -eta_t beta], [h, beta]]`:

    px_t = px_{t+1}(1 - eta_t h) + pu_{t+1} h = px_{t+1} - G(t),
    pu_t = -beta eta_t px_{t+1} + beta pu_{t+1} = -beta G(t)/h.

So `px_t = 1 - sum_{j>=t} G(j)`. Then `G(s) = h eta_s px_{s+1} - h pu_{s+1} = h eta_s A(s) + beta G(s+1)`, where
`A(s) := px_{s+1} = 1 - sum_{j>s} G(j)` and G(R) := 0 (at s = R-1 this reads G(R-1) = h eta_{R-1}).

**(b)** px_0 = e_1^T Phi(R,0) e_1 = dy_R/dy_0 with u_0 held fixed, and px_0 = 1 - sum_j G(j).

**(c)** Let `x_t = h eta_t` and `xt_t = x_t/(1-beta)`. Define:
- `T(t) = 1 - sum_{s>=t} G(s)` for t = 0..R, with T(R) = 1;
- Gt, the beta = 0 kernel with lr eta/(1-beta), and `Tt(t) = 1 - sum_{s>=t} Gt(s) = prod_{s>=t}(1 - xt_s)`
  (the telescoping identity of T1 Thm 1(d)).

By (a), `G(s) - beta G(s+1) = x_s T(s+1)`. Summing over s = t..R-1 gives

    (1-beta)(1 - T(t)) + beta G(t) = sum_{s>=t} x_s T(s+1).

The same identity for Gt at beta = 0, multiplied by (1-beta), reads
`(1-beta)(1 - Tt(t)) = sum_{s>=t} x_s Tt(s+1)`. Subtract, and put E = T - Tt and f(t) = (beta/(1-beta)) G(t)
with f(R) = 0:

    E(t) = f(t) - sum_{s>=t} xt_s E(s+1).

Differencing in t gives `E(t) = (1 - xt_t) E(t+1) + f(t) - f(t+1)` with E(R) = 0. Unrolling:

    E(t) = sum_{j>=t} [f(j) - f(j+1)] prod_{t<=i<j} (1 - xt_i).

If 0 <= xt_i <= 2, every factor has absolute value at most 1, so
`|E(t)| <= sum_{j>=t} |f(j) - f(j+1)| = (|beta|/(1-beta)) TV_t(G)`. For beta >= 0 this is the original
`(beta/(1-beta)) TV_t(G)`; for beta < 0 the signed form is negative and false (review counterexample:
beta = -0.3, h = 2, cosine eta_0 = 0.05, floor 0.01, R = 30, where |E| exceeds it by 0.0156).

Finally, from (a) and `(1-beta) Gt(s) = x_s Tt(s+1)`:

    G(s) - beta G(s+1) = (1-beta) Gt(s) + x_s E(s+1),

and unrolling forward gives `G = L_beta Gt + rho` with `rho(t) = sum_k beta^k x_{t+k} E(t+k+1)`. Hence, for
|beta| < 1, `|rho(t)| <= sum_k |beta|^k max_{j>=t} x_j max_{j>t} |E(j)| <= (1-|beta|)^{-1} max_{j>=t} x_j max_{j>t} |E(j)|`.
(The sums are finite, k <= R-1-t, so no convergence is needed; |beta| < 1 only makes the geometric bound finite.)

**(d)** Assume 0 <= beta < 1. For s >= s0, `G(s+1) = sum_{k>=0} beta^k g(s+1+k) <= g(s)(1 - beta^{R-1-s})/(1-beta)`
because g is nonincreasing and nonnegative there and every weight beta^k is nonnegative. So
`G(s) - G(s+1) = g(s) - (1-beta) G(s+1) >= beta^{R-1-s} g(s) >= 0`. The step "beta^k >= 0" fails for beta < 0,
and so does the statement: at beta = -0.3, R = 3, eta = (1, 1, 0.35), h = 1.6, G = (-0.314, 0.536, 0.560) and
g = (-0.154, 0.704, 0.560), so g >= 0 and is nonincreasing on [1, 2] while G rises. ∎

**(e)** Formal derivation only, not a proof (corrected after review). Put G(s) = Gamma(s/R)/R with Gamma
smooth away from u = 1, delta = 1/R, c = beta/(1-beta). Then (a) reads
`Gamma(u) - beta Gamma(u + delta) = kappa (1-beta) e(u) A(u)`, and to first order in delta

    Gamma(u) - c delta Gamma'(u) = kappa e(u) A(u),   A' = Gamma.

The effective-lr kernel solves the delta = 0 problem: `At' = kappa e At`, At(1) = 1, so `At = exp(-kappa E)` and
`Gammat = At' = K`. The earlier text claimed that `Gammat(u + c delta)` solves the O(delta) equation. It does
not, because A shifts too (review). Write `A = At + delta B`. Then `B' = kappa e B + c At''`, and
`(B/At)' = c At''/At = c (kappa e' + kappa^2 e^2)`. Integrating from u to 1:

    B(u) = At(u) [B(1) - c (kappa (e(1) - e(u)) + kappa^2 int_u^1 e^2)].

*End layer.* The outer expansion does not hold in the last ~c steps: there G(R-1-k) = x (1 - beta^{k+1})/(1-beta)
rises to the effective level x/(1-beta) = Gt(R-1) over a geometric layer, and the layer is short of the outer
solution by `sum_k x beta^{k+1}/(1-beta) = c Gt(R-1)` in mass. Hence A just before the layer is
`1 - (outer mass) + c delta Gammat(1)`, that is `B(1) = c kappa e(1)`. (The review's expansion took B(1) = 0;
with a floor, e(1) = eps > 0, that leaves an O(1) residual in R (G - Gt(.+c))/max G, which `d2_momentum.py`
shows.) Therefore `B = -c At Qt` with

    Qt(u) = kappa^2 int_u^1 e^2 - kappa e(u),

and `Gamma = A' = Gammat + c delta Gammat' - c delta Gammat Qt + O(delta^2)`, i.e.

    Gamma(u) = Gammat(u + c delta) - c delta Gammat(u) Qt(u) + O(delta^2)   (away from the end layer).

*Why the peak law survives.* At the effective-lr peak u*, Gammat'(u*) = 0 and `Qt'(u*) = -kappa (e' + kappa e^2)(u*) = 0`
by the peak condition D4(a). So `(Gammat Qt)'(u*) = 0`, the shape term is stationary at the peak, and
Gamma' = 0 at `u* - c delta + O(delta^2)`. In steps: the peak moves earlier by c = beta/(1-beta) + O(1/R). The
shape term itself is O(c kappa^2/R) relative to max G and does not vanish: `R sup_{u<=0.9}|G - Gt(.+9)|/max G`
converges to `9 sup|K Qt|/max K` (33.2, 49.2, 72.4 at kappa = 30, 100, 300 with eps = 0.01; 34.1, 52.5, 76.7
without floor), and the residual after subtracting the predicted term falls by 16x from R = 1200 to 19200 in all
six cases. A rigorous version needs uniform bounds on G's second differences, which are not available because G
is not known to be positive outside the overdamped regime (T1 Prop A).

### D3 (spectrum)

**(a)** By Fubini, `Kbar(u) = int kappa e(u) e^{-kappa E(u)} dmu = e(u) phi(E(u))`. For the power law, substitute
s = kappa z: `int_{k1}^{k2} kappa^{1-alpha} e^{-kappa z} dkappa = z^{alpha-2} Gamma(2-alpha) [P(2-alpha, k2 z) - P(2-alpha, k1 z)]`.
For alpha = 1 the integral is elementary. Masses come from D1(g) applied to each kappa and integrated:
`int_u^1 Kbar = int (1 - e^{-kappa E(u)}) dmu = T(E(u))`. For log-uniform,
`int_{k1}^{k2} e^{-kappa z} dkappa/kappa = E1(k1 z) - E1(k2 z)`.

**(b)** `(log Kbar)' = e'/e + (phi'/phi)(E) E'`, with E' = -e and e'/e = -e (1/e)'. So
`(log Kbar)' = e [psi(E) - (1/e)']` with `psi = -phi'/phi = int kappa^2 e^{-kappa z} dmu / int kappa e^{-kappa z} dmu`.
That is the mean of kappa under `nu_z(dkappa) ∝ kappa e^{-kappa z} mu(dkappa)`, so it lies in [kappa_1, kappa_2].
Multiplying by e/e^2 turns `(1/e)' = psi(E)` into `e' + psi(E) e^2 = 0`.

**(c)** For the cosine without floor, `(1/e)' = pi t(1+t^2)` is a strictly increasing bijection of (0,1) onto
(0, inf). (log Kbar)' at u = 0 equals psi(1/2) > 0. As u -> 1, (1/e)' -> infinity while psi(E) stays at most
kappa_2, so Kbar is decreasing near 1. Hence the global maximum is an interior critical point, where
`(1/e)'(u) = psi(E(u))`, which lies in [kappa_1, kappa_2]. So `u in [u*(kappa_1), u*(kappa_2)]`.

**(d)** Under the power law, the law of s = kappa z under nu_z has density proportional to `s^{1-alpha} e^{-s}`
truncated to `[z kappa_1, z kappa_2]` (substitution as in (a)). So `chi(z) = z psi(z)` is the mean m(a, b) of a
fixed positive density f truncated to [a, b] = [z k1, z k2]. With F = int_a^b f and N = int_a^b s f:

    dm/db = f(b)(b - m)/F > 0,   dm/da = f(a)(m - a)/F > 0,

because a < m < b. So `dchi/dz = k1 dm/da + k2 dm/db > 0`, with chi(0+) = 0 since chi <= z k2.

For the cosine without floor, put th = pi(1-u). Then e = (1 - cos th)/2 and 1/e = 2/(1-cos th), and since
d/du = -pi d/dth, `(1/e)' = 2 pi sin th/(1 - cos th)^2`. Also `E = (th - sin th)/(2 pi)`, so
`Lambda := (1/e)' E = sin th (th - sin th)/(1 - cos th)^2`.

Differentiate log Lambda in th, using half-angles (`cot th - 2 sin th/(1-cos th) = -(2 + cos th)/sin th`):

    d log Lambda/d th = (1-cos th)/(th - sin th) - (2 + cos th)/sin th = -M(th) / ((th - sin th) sin th),
    M(th) = th (2 + cos th) - 3 sin th.

M(0) = M'(0) = M''(0) = 0 and `M'''(th) = th sin th > 0` on (0, pi), so M > 0 on (0, pi]. This is the
Cusa-Huygens inequality, extended to (0, pi]. Hence Lambda strictly decreases in th, that is, strictly
increases in u, from Lambda(0) = 0 to Lambda(1-) = lim (th * th^3/6)/(th^4/4) = 2/3.

Since `(log Kbar)' = (e/E)[chi(E(u)) - Lambda(u)]`, the bracket is strictly decreasing in u: chi∘E decreases
because E decreases and chi increases, and Lambda increases. It runs from chi(1/2) > 0 to -2/3. So there is
exactly one root, Kbar increases before it and decreases after. For a single kappa, chi = kappa z and the root
is (1/e)' = kappa, T1's equation.

**(e)** `phi(z) = int_0^inf kappa^{1-alpha} e^{-kappa z} dkappa = Gamma(2-alpha) z^{alpha-2}`. So psi = (2-alpha)/z,
chi = 2 - alpha, and `(log Kbar)' = (e/E)(2 - alpha - Lambda)`. Since Lambda in (0, 2/3), the derivative is
positive everywhere when 2 - alpha >= 2/3; otherwise it changes sign once, at Lambda = 2 - alpha.

**(f)** For z <= E(0), `P(Z <= z) = P(U >= E^{-1}(z)) = T(z)/T(E(0))` by (a). Also
`P(X/kappa <= z) = E_mu[1 - e^{-kappa z}] = T(z)` (normalizing mu to a probability). So Z has the law of X/kappa
conditioned on X/kappa <= E(0). Without the conditioning, `log Z = log X - log kappa` is a sum of independent
terms. For X ~ Exp(1), the standard values are E log X = psi_digamma(1) = -gamma and
Var log X = psi_trigamma(1) = pi^2/6. For log-uniform kappa, Var log kappa = L^2/12. Quantiles: solve T(z_q) = q T(E0) in
closed form via E1, then for the cosine without floor `th - sin th = 2 pi z_q` (Kepler's equation with
eccentricity 1, a monotone bijection of [0, pi]), and u_q = 1 - th_q/pi. Near the end
th ≈ (12 pi z)^{1/3}, so `sd(log(1-u)) ≈ sd(log Z)/3`. Both the Kepler form and the sd/3 rule are for the
cosine **without floor**; with a floor, E near u = 1 is dominated by eps (1-u), so E must be inverted
numerically and the cube-root rule does not apply.

**(g)** For e = (1-u)^p: `(1/e)' = p (1-u)^{-p-1}` and `E = (1-u)^{p+1}/(p+1)`, so Lambda = p/(p+1). Then
(log Kbar)' = (e/E)(chi(E) - p/(p+1)), which has at most one sign change (chi∘E is strictly decreasing).
With kappa_1 -> 0 the log-uniform phi is proportional to (1 - e^{-k2 z})/z, which gives
`chi = 1 - a/(e^a - 1)` with a = k2 z. ∎

### D4 (general schedules)

**(a)** The identity is the one from D1(a) and holds wherever e is differentiable. Write `phi = ((1/e)')^+`
(right derivatives at the finitely many kinks).
- *Sufficiency.* For kappa > 0 we have (1/e)' < kappa iff phi < kappa, and {phi < kappa} is an initial
  interval when phi is nondecreasing. So K strictly increases there and is nonincreasing afterwards (K is
  continuous because e and E are).
- *Necessity.* If phi(u) > phi(v) for continuity points u < v, take kappa in (phi(v), phi(u)), which is
  positive. Then K strictly decreases near u and strictly increases near v, so it has an interior local
  minimum.

The peak condition `(1/e)' = kappa` multiplied by e^2 is e' + kappa e^2 = 0.

**(b)** Direct computation of (1/e)'.
- *Linear to floor:* `e = eps + (1-eps)(1-u)` gives `(1/e)' = (1-eps)/e^2`, increasing, with range
  [1-eps, (1-eps)/eps^2]. If kappa <= 1 - eps, then (1/e)' >= kappa everywhere and K is nonincreasing: the peak
  is at u = 0 (added after review; the unclipped formula gives u* < 0 there). If kappa >= (1-eps)/eps^2, the peak
  is at u = 1. Otherwise the root is `e = sqrt((1-eps)/kappa)` in (eps, 1), so
  `1 - u* = (sqrt((1-eps)/kappa) - eps)/(1-eps)`.
- *WSD-linear* (e = 1 until u_d, then linear to eps): (1/e)' = 0 on the plateau, then
  `(1-eps)/((1-u_d) e^2)`. The peak is at the kink u_d when kappa <= (1-eps)/(1-u_d). Otherwise it is at
  `u = u_d + (1-u_d)(1-e)/(1-eps)` with `e = sqrt((1-eps)/((1-u_d) kappa))`, or at u = 1 if that e <= eps.
- *Step:* on each piece e is constant, so (log K)' = kappa e > 0. At a jump, E is continuous and
  K(u_j+)/K(u_j-) = e(u_j+)/e(u_j-) = 1/10. The local maxima are at 1/2-, 3/4- and 1, with values
  `kappa e^{-0.0275 kappa}`, `0.1 kappa e^{-0.0025 kappa}` and `0.01 kappa`. The first exceeds the second iff
  kappa < ln10/0.025, and the second exceeds the third iff kappa < ln10/0.0025.
- *Floored cosine:* by D1(c) and D1(f), the global peak is u1(kappa, eps) when kappa < kappa_x(eps) and u = 1
  when kappa >= kappa_x(eps) (for kappa_x <= kappa < P the hump is a local maximum only).
- *Warmup-cosine* (model.py: linear lo -> hi over the first w = 10%, then floored cosine on [w, 1]): the warmup
  has (1/e)' < 0, so K rises there. On the cosine part, with v = (u-w)/(1-w), `(1/e)'_u = p_cos(v)/(1-w)` and
  `E_u(u) = (1-w) E_cos(v)`, so `K_u(u) = K_cos(v; (1-w) kappa)/(1-w)`. Hence D1, including the D1(f) endpoint
  comparison, applies with kappa replaced by (1-w) kappa: the global peak is `w + (1-w) u1((1-w) kappa, eps)` when
  (1-w) kappa < kappa_x(eps), else u = 1.
- *Constant and reversed cosine:* (1/e)' <= 0, so K is increasing.
- *Polynomial tail* e = (1-u)^p: `(1/e)' = p (1-u)^{-p-1}` is increasing from p. If kappa <= p, K is
  nonincreasing and the peak is at u = 0 (added after review). Otherwise `p (1-u)^{-p-1} = kappa`, i.e.
  `1 - u* = (p/kappa)^{1/(p+1)}`. ∎

---

## 4. Numerical check (commands as in the header; key output)

**D0/D1** (`d1_floor.py`, 21/21):
- The D0 step criterion holds with 0 mismatches over 200 random (schedule, R, floor, h).
- p = (1/e)' and the (log K)' identity: 6.3e-9 (finite differences); the t-form of p: 1.2e-13.
- P(eps) against a grid max: 2.8e-10. Some values:

| eps | P(eps) | u_c |
|---|---|---|
| 1e-4 | 1.0202e6 | |
| 1e-3 | 32242 | 0.98837 |
| 1e-2 | 1013.4 | 0.96312 |
| 0.1 | 30.05 | |

- Asymptotic ratio P eps^{3/2}/(9 pi/(16 sqrt 3)): 0.9999 (1e-4), 0.9933 (1e-2), 0.507 (0.6).
- Sign pattern of (log K)' at kappa/P in {0.001, 0.3, 0.9, 0.999, 1.001, 1.5} on 8 floors: 0 failures.
  This includes the boundary values 0.999 and 1.001 P.
- The t1 bracket and the monotone iteration: 0 failures in 54 cases. The envelope derivative: 0 failures.
- D1(d) range: P(eps) strictly decreasing on a 400-point eps grid; u1 strictly increasing in eps on
  [0, eps_max(kappa)) for kappa = 1, 10, 50, 100, 300, 1000 (eps_max = 0.0722 at kappa = 50, 0.0461 at 100,
  0.0224 at 300, 0.0101 at 1000).
- First-order floor shift at kappa = 100 (exact / first order / relative error):
  - eps = 0.01: 0.01407 / 0.01323 / 6%;
  - eps = 0.03 at kappa = 50: 0.0357 / 0.0312 / 13%.
- D1(e) remainder: the 4 review cases violate the withdrawn bound 1.5 eps t^2 (e.g. eps = 0.01, kappa = 1:
  0.0102 against 0.0013). The repaired bound eps (1 + 1.5 t^2) holds in 3785 cases (eps <= 0.4), max ratio
  1.000000, reached as kappa -> 0 where the relative error -> eps (|rel/eps - 1| < 5e-7 at t0 < 1e-3).
- Endpoint at eps = 0.01: K(1) >= 0.1, 0.25, 0.5 K(u1) from kappa = 32.0, 120.6, 311.3; the endpoint
  overtakes at 812.0. At eps = 0.001: from 1071, 3899, 9957; overtakes at 25836. r(P-) = 0.1285 (eps = 0.01)
  and 0.1289 (eps = 0.001), so kappa_rho exists for rho in (eps, 1.137). MNIST examples:
  - kappa = 50: u1 = 0.758, K(1)/K(u1) = 0.135;
  - kappa = 86: u1 = 0.802, ratio 0.197;
  - kappa = 146: u1 = 0.839, ratio 0.287.
- Window masses: closed form equals quadrature (rtol 1e-6), and the last/peak ratio is monotone on a
  400-point kappa grid. The ratio reaches 0.25 / 0.5 / 1 (root-found; the earlier grid values 65/175/484 and
  142/412/751 were up to 2% off):
  - MNIST (eps 0.01, 12 windows): at kappa = 64.5 / 173.7 / 474.6;
  - CIFAR (eps 0.001, 10 windows): at 141.9 / 405.7 / 747.8.
- Discrete against continuum (D1(h)): the beta = 0 peak matches u1 to 3.5e-4 at R = 1200 and 9.5e-4 at R = 500.
  This is numerical; the T1 Cor 1(a) bound is vacuous at these kappa. The beta = 0.9 peak sits 0.0075 (MNIST)
  and 0.020 (CIFAR) earlier, which is D2.

**D2** (`d2_momentum.py`, 13/13):
- The recursion equals model.G to 3.8e-10 relative (60 random cases, beta in {0, .5, .9, .99, -.3},
  including unstable ones, where roundoff is amplified).
- The model2 costate kernel equals model.G to 5.0e-12. The mass identity holds to 3.8e-13.
- The E recursion is exact to 4.8e-13. Bound ratios inside 0 <= xt <= 2 (64 cases): |E|/bound <= 1.000
  (the bound is attained) and |rho|/bound <= 0.997.
- Outside the hypothesis (max xt in (2.05, 3)), the E bound fails in 8 of 16 cases, so the hypothesis is
  used.
- Negative beta: the signed bound fails at the review case (excess 0.0156). The |beta| form holds in 300 random
  cases with beta in (-0.95, 0.99) and 0 <= xt <= 2 (max excess 0 for E, 2e-16 x max G for rho).
- D2(d) holds in 253 random cases with beta in [0, 0.99). The review counterexample at beta = -0.3 is
  reproduced (G = (-0.3144, 0.536, 0.560)).
- Harness remainder:

| setting | kappa | sup\|G - L_beta Gt\|/max G | sup\|G - Gt\|/max G (T1's 1(e) gap) |
|---|---|---|---|
| MNIST | 10 | 0.019 | 0.042 |
| MNIST | 100 | 0.044 | 0.189 |
| MNIST | 300 | 0.067 | 0.415 |
| CIFAR | 100 | 0.120 | 0.169 |
| CIFAR | 300 | 0.188 | 0.243 |

  The lagged average removes most of T1's 1(e) discrepancy on MNIST (0.415 -> 0.067 at kappa = 300). On CIFAR
  it removes only part of it (0.169 -> 0.120 at kappa = 100, 0.243 -> 0.188 at 300).
- Lag law, max |shift + beta/(1-beta)| in steps (kappa 3..1000, kappa <= P(eps)/3):

| beta | R = 1200 | R = 4800 | R = 19200 |
|---|---|---|---|
| 0.5 | 0.03 | 0.01 | 0.00 |
| 0.9 | 1.03 | 0.37 | 0.10 |
| 0.95 | 2.30 | 1.42 | 0.41 |

  Excluded case: beta = 0.95 with kappa = 1000 > P(0.01)/3, where the main hump nearly merges with the
  trough. The shift there is erratic (-26.8, +45.9, -17.3).
- Corrected D2(e) expansion (beta = 0.9, u <= 0.9). R sup|G - Gt(.+9)|/max G at R = 1200 / 4800 / 19200 against
  the predicted limit 9 sup|K Qt|/max K, and the residual after subtracting the predicted shape term:

| eps | kappa | R sup\|G - Gt(.+9)\|/max G | predicted limit | residual |
|---|---|---|---|---|
| 0 | 30 | 32.5 / 33.7 / 34.0 | 34.1 | 4.54 / 1.11 / 0.28 |
| 0 | 100 | 51.9 / 51.6 / 52.3 | 52.5 | 11.08 / 2.68 / 0.66 |
| 0 | 300 | 79.2 / 75.5 / 76.2 | 76.7 | 23.98 / 5.79 / 1.43 |
| 0.01 | 30 | 31.6 / 32.8 / 33.1 | 33.2 | 4.39 / 1.07 / 0.27 |
| 0.01 | 100 | 51.1 / 49.6 / 49.3 | 49.2 | 10.22 / 2.48 / 0.61 |
| 0.01 | 300 | 76.5 / 73.3 / 72.6 | 72.4 | 19.83 / 4.83 / 1.19 |

  The residual falls by about 4x per 4x in R, so the expansion is correct to first order. With the review's Q
  (no end-layer constant) the residual stalls at eps = 0.01 (2.7, 8.9, 26.8 at R = 19200).
- Near kappa ~ R: the beta = 0.9 peak still lags the effective-lr peak by 9.8 to 10.1 steps up to
  kappa/R = 2.5. The effective-lr kernel has 65 to 676 sign changes there (the T1 review's instability),
  but at negligible magnitude; the local effective step at the peak is only 0.03 to 0.07.
- Harness peaks: MNIST HB peak - (u1 - 9/R) = -0.55 to -0.65 steps for kappa = 30..300; CIFAR -1.03 to
  -1.18 steps.

**D3** (`d3_spectrum.py`, 9/9):
- The closed-form mixture equals quadrature over kappa to 2.4e-15 (6 spectra, alpha in {-1, 0, 1, 1.5},
  with and without floor). The log-derivative identity holds to 8.9e-10; the Lambda closed form to 2.0e-9.
- M > 0 on [0.01, pi] (min 1.7e-12; the proof covers (0, 0.01)). Lambda is increasing with
  Lambda(1 - 1e-4) = 0.66666666.
- The root of Lambda = chi∘E equals the 2e6-point grid argmax to 2e-6 in all 6 spectra. For example,
  log-uniform [12, 257] peaks at 0.80199, between u*(12) = 0.594 and u*(257) = 0.853. The single-kappa
  limit recovers u*.
- Scale-free limit:
  - alpha = 1.5: the peak converges to the root of Lambda = 1/2, 0.37142;
  - alpha = 1.8: it converges toward 0.09737 (0.1046, then 0.0985, then 0.0975 as the cutoffs widen);
  - alpha = 1 and 1.2: it goes to u -> 1.
- Width law: the closed-form quartiles (Kepler inversion) match the kernel's u-CDF to 2e-4.

| log-uniform spectrum | Var log Z | pi^2/6 + L^2/12 | truncated mass | IQR in u |
|---|---|---|---|---|
| [12, 257] | 2.4257 | 2.4274 | 1.2e-4 | 0.169 |
| [50, 146] | 1.7406 | 1.7406 | | 0.117 |
| single kappa = 86 | 1.6449 | pi^2/6 | | 0.113 |
| [1, 1000] | 4.578 | 5.621 | 8% | |

  For [1, 1000] the truncation matters, as expected.
- The continuum closed-form window masses agree with the discrete beta = 0 mixture at R = 1200 to
  <= 0.002 (normalized) in every window.

**D4** (`d4_schedules.py`, 7/7):
- The iff holds on 15 named and 200 random schedules. Examples:
  - reversed step: 1/eta is not convex, the criterion holds, and no h breaks unimodality;
  - floored cosine and floored warmup-cosine: the criterion fails, and h witnesses exist.
- Formula against discrete argmax at R = 20000: 49 cases within 2e-3. The step thresholds were tested at
  kappa = 90/94 and 900/940.
- Small kappa (repair): the clipped linear formula (kappa = 0.3, 0.9, 0.98, 1, 1.2, 2, 5) and the clipped
  polynomial-tail formula (p = 1, 2, 3, kappa/p = 0.5, 0.9, 1.5, 5) match the discrete argmax in all 19 cases,
  including the u = 0 peaks (for example linear eps = 0.01, kappa = 0.3: unclipped -0.825, discrete 0).
- Endpoint comparison (repair): floored cosine and warmup-cosine at kappa = 300, 700, 1000 (eps = 0.01). The
  predicted global peak (u1 if r < 0, else 1) matches the discrete global argmax in all 6 cases, including the
  switch to u = 1 at kappa = 1000.
- Momentum lag: linear -9.50 to -10.67 steps at R = 1200 and -9.13 to -9.48 at R = 4800; WSD -10.06 to
  -11.00 and -9.28 to -10.03; cosine and warmup-cosine -9.39 to -9.59.
- Polynomial tails (p = 1, 2, 3) match the law to 2e-6. Example: p = 2 with log-uniform [1e-3, 200] peaks
  at u = 0.694, against 0.785 for a single kappa = 200.

---

## 5. Comparison with data (existing rows only)

Source: `records/results.tsv`, the same rows as T1, re-read by `d5_data.py`:

| curve | role | rows |
|---|---|---|
| base 0.3, 2%, 12 windows | calibration | r_a4c361551fe8986d, r_baa2bb3d14f1646d, r_19924d1ac92bce33, r_eac87db8cb1cea3b, r_34e860914d92d0d0, r_306907293245ce60, r_fb837fa7d412410f, r_0e513335573478c8, r_dadb5955bb185543, r_76b1880a398c280d, r_22c4c0f5ea5b8748, r_7a01e868abbb081d |
| base 0.3, 10%, 12 windows | out of sample | r_01f276f52ea57824 ... r_1f8bfa24971917e9 |
| base 0.1, 2%, 6 windows | out of sample | r_0f7751c016df0159 ... r_65b5ec10d382a891 |
| base 0.5, 2%, 6 windows | out of sample | r_71e9b10f77eb91bd ... r_c6bdc56db098a068 |

The script prints the full row lists.

**Model used for data.** The same as `checks/spread_check.py`:
- model M, beta = 0.9, MNIST cosine 0.01 -> 1e-4, R = 1200;
- y_0 = 1 in every direction, loss summed over w = 1/2, 2/3, 3/4, 4/5;
- exact finite +0.3 windows (the quadratic term included);
- accuracy change = -scale x loss change.

**Constants fitted, all on the 12 calibration points only:**

*Consistency fix (integration, 2026-11-18): alpha convention. In this file alpha is the exponent of the density in kappa (dmu ~ kappa^-alpha dkappa; alpha = 1 is log-uniform). `checks/spread_check.py` puts kappa^-alpha on each log-grid point, so its printed alpha = 0.00 is the same log-uniform fit (alpha_here = alpha_there + 1). Its single-kappa row (kappa~100, nearest point of a 61-point grid, not fitted, RMSE 0.074) differs from the kappa = 69.8, RMSE 0.067 below because of grid and fit differences; the 4-constant spread RMSE is 0.051 in both.*

| model | constants | fitted values | in-sample RMSE |
|---|---|---|---|
| single kappa | 2 | kappa = 69.8, scale | 0.067 pp |
| log-uniform | 3 | kappa in [11.9, 300.0], scale | 0.051 pp |
| power law | 4 | alpha = 1.00 (log-uniform), [11.9, 257.3], scale | 0.051 pp |

The power-law fit returns alpha = 1, so the extra constant buys nothing. All three put the peak in window 10.

**Out of sample, nothing refitted** (RMSE in pp; in brackets, RMSE after refitting only the scale, which costs
1 more constant per curve):

| curve (measured peak) | single kappa | log-uniform | mean half-CI |
|---|---|---|---|
| 10%, 12 windows (10) | 0.063 [0.057], peak 10 | 0.043 [0.035], peak 10 | 0.091 |
| base 0.1, 6 windows (5) | 0.351 [0.345], peak 5 | 0.276 [0.263], peak 5 | 0.175 |
| base 0.5, 6 windows (5) | 0.105 [0.097], peak 5 | 0.103 [0.098], peak 5 | 0.161 |

**Closed form against the full model.** For the fitted log-uniform spectrum, the D3(a) closed-form window masses
(continuum, linear response, shifted by the D2 lag 9/R) are:
- 12 windows: `[.001 .003 .009 .024 .059 .129 .254 .449 .727 1 .842 .352]`;
- the exact discrete model gives `[.001 .003 .009 .025 .061 .134 .260 .453 .721 1 .852 .382]`.

So the closed form reproduces the full model at the fitted constants. This is a consistency check of the
closed form, not a prediction: the constants were fitted on the same 12 points. The pure 9/R shift ignores the
D2(e) shape term, which is up to about 72/1200 = 6% of max G per direction at kappa = 300 and R = 1200; the
last-window gap (.352 against .382) is of that size. The width law gives Var log Z = 2.51 against 1.645 for one
kappa: the fitted spread widens the hump by a factor of 1.24 in log of the remaining integrated lr.

**Reading** (revised after review; `d5_data.py` prints the CIs used here).
- (i) The point-estimate peak window is matched on all four curves, but a single kappa also matches it
  (T1 item 4), and on every curve the measured peak window's CI overlaps a neighbour's (calibration: w10
  [0.315, 0.497] against w11 [0.230, 0.378]; base 0.5: w5 [0.077, 0.451] against w4 and w6). So this is
  agreement of point estimates, not a resolved agreement.
- (ii) The spread lowers the RMSE (in sample 0.067 -> 0.051, 10% curve 0.063 -> 0.043), but every such
  difference is smaller than the curve's mean half-CI (0.100 in sample, 0.091 on the 10% curve). The data
  therefore do not distinguish a log-uniform spectrum from a single kappa. The 10% curve also comes from the same
  experiment and base as the calibration curve, with a different buffer, so it is not an independent test.
- (iii) The base-0.1 curve **fails** for every spectrum. Its measured early windows are +0.19, +0.34, +0.45 pp.
  Window 1 (r_0f7751c016df0159, CI [-0.119, +0.507]) is *not* resolved from 0; windows 2 and 3 (CIs
  [+0.146, +0.542] and [+0.308, +0.596]) are. Every nonnegative spectrum predicts about 0 there (log-uniform:
  0.002, 0.019, 0.111). Slow directions (y_0 = 1 is old-biased) would predict negative values. The width miss
  there is not a curvature-spread effect inside model M.
- (iv) None of the models reproduces the negative early windows of the base-0.3 curves, because the fits put no
  weight on kappa < 11.9.

A consistency observation, not a test: by D1(g) the ratio of the last window to the peak window is a monotone
function of kappa. For the single-kappa beta = 0.9 kernel it is 0.283 at kappa = 100 and 0.412 at 146
(D1(h)). The calibration curve's ratio, 0.136/0.406 = 0.335, falls inside T1's argmax-calibrated band
[50, 146]. It is the same curve, so this is not out of sample.

---

## 6. Literature delta

- **Bergsma et al. arXiv:2509.25380.** Already present:
  - the beta = 0 kernel eta_i h prod(1 - eta_j h) (App. J.3, Eqs. 14-16; Consistency fix (integration, 2026-11-18): section pointer made specific);
  - the qualitative fact that under decay the most valuable placement sits before the end;
  - an empirical observation (App. E.3, Fig. 18, per `lit/data-placement.md`) that a very large beta_1 moves
    the TREC minimum slightly earlier. That is the qualitative sign of D2's lag.

  Not present: any peak equation, the floor analysis (D1), the momentum identity and lag size (D2), or the
  spectral peak and width laws (D3).
- **Hara et al. 2019.** The unrolled kernel eta_s prod(1 - eta_t H). No analysis of schedule shape, no
  momentum theory.
- **Wen et al. arXiv:2610.29348.** Spectrum averaging of a data-placement marginal value with power-law
  spectra (Gamma-integral averages, App. L.1); linear decay and WSD; no momentum, no cosine. Their channel is
  curvature scaling, not target shift, and their noise-free marginal value is eta(t) times a constant, so it
  has no hump. The Laplace/Gamma-integral tool in D3(a) is the same. Not in their paper: the tilted-mean peak
  law (D3(b)), unimodality (D3(d)), the width decomposition (D3(f)), and the scale-free threshold alpha = 4/3
  (D3(e)).
- **Zhu et al. arXiv:2605.25698.** A bang-bang placement rule on a kernel score at constant lr. Nothing on
  kernel peaks, floors, or momentum.
- **Mori et al. arXiv:2409.18061.** Focus-then-revision found numerically. No kernel peak law.
- **Others** (`LITERATURE.md`, `lit/lr-kernel.md`). Spectral averaging of the *squared* (noise) kernel is
  standard (Li et al. 2025 FSL; Bordelon and Mori 2026; Luo et al. 2025). Wang et al. 2025 report an empirical
  late ascent of influence. The ingredients of D0 (the ratio criterion) are elementary and appear as T2.1 in
  this track. The Cusa-Huygens inequality (D3(d)), Kepler's equation and the digamma moments of log Exp(1)
  (D3(f)) are classical.

**New here, as far as the literature files show:**
- the exact critical-point equation under a floor, P(eps), the trichotomy and the endpoint threshold;
- the clipped-increment iff for unimodality;
- the heavy-ball recursion G = h eta A + beta G(.+1) and the lag decomposition, with the beta/(1-beta) lag
  law (conjectural);
- the tilted-mean spectral peak law e' + kappa_eff e^2 = 0, its uniqueness for power-law spectra under cosine,
  and the width law Var log Z = pi^2/6 + Var log kappa;
- the general peak condition and the closed forms for linear, WSD, step and warmup schedules.

---

## 7. Limitations

- **Continuum, effective learning rate.** Most closed forms are for the continuum beta = 0 kernel at the
  effective lr.
  - At beta = 0 their link to the discrete kernel is proved (T1 Cor 1(a)) only for kappa^2 << R. At the
    harness kappa (30 to 300 with R = 1200 or 500) that bound is vacuous (1.28 to 7.9e32), and the link is
    numerical (D1(h)).
  - At beta = 0.9 only the identities D2(a) to D2(d) are proved (D2(c) for |beta| < 1, D2(d) for
    0 <= beta < 1). The lag law D2(e), D2(f) and D4(c) are numerical, and D2(e)'s expansion is formal. The
    D2(c) bound is valid but loose: its TV form overstates sup|rho| by 8x (kappa = 10) to 67x (kappa = 300) at
    the harness settings.
  - The D1(e) remainder bound is a conjecture (the first version was false).
  - No momentum result here gives an a priori peak bracket that shrinks with R.
- **Range of D3(d) and D3(e).** Unimodality is proved only for the cosine without floor and power-law spectra.
  - With a floor, Lambda is not monotone (Lambda(1) = 0), and the mixture has the same up/down/up shape as
    D1(c). That is shown numerically for the fitted spectra in D3(f), not proved for general mu.
  - For a general mu, chi need not be monotone. Only the bracket D3(c) is proved.
- **Sign of mu.** (Spec) needs mu >= 0. In model M the effective weight is c(kappa) times the residual, which
  is negative for slow directions. The early negative windows lie outside the closed forms.
- **The data model is model M.** It assumes y_0 = 1 and four w values standing in for the stream, and it maps
  loss to accuracy linearly (assumption (L) of T1). The spectrum constants are grid-searched (121
  log-spaced kappa), so the fitted ends are only grid-accurate.
  - The 10% curve shares the experiment with the calibration curve.
  - The base-0.1 curve is badly missed by every spectrum.
  - None of the spectrum-vs-single-kappa differences and none of the peak-window agreements is resolved by the
    CIs.
  - Only MNIST rows are used. No CIFAR result was opened. The CIFAR numbers above (P(0.001), window ratios at
    eps = 0.001, W = 10) are model statements only.
- **Not modelled.** Minibatch noise, buffers, non-shared Hessians (pillar B), and anything beyond quadratic
  losses.

---

## 8. Adversarial review and repairs

Source: `REVIEW.md` (independent referee, own kernel code `attack.py`). Each finding and what was done. All
checks were re-run after the repairs: d1 21/21, d2 13/13, d3 9/9, d4 7/7, d5 2/2.

| finding | verdict | action | final label |
|---|---|---|---|
| D0 | holds | none | PROVED |
| D1(a), D1(b), D1(c) | hold | none | PROVED |
| D1(d): "u1 increasing in eps" needs kappa < P(eps) | gap | Proved that P is strictly decreasing, defined eps_max(kappa) by P(eps_max) = kappa, and restated monotonicity on [0, eps_max). Proof rewritten (first-crossing argument), new check (6 kappa x 200 eps) | PROVED |
| D1(e): remainder bound 1.5 eps t^2 false for t0 below about 1 | false | Withdrew the bound. Explained the failure: the relative error tends to eps as kappa -> 0. Replaced it by eps (1 + 1.5 t^2) with eps <= 0.4, checked with a cancellation-free exact shift on 3785 cases (tight in the kappa -> 0 limit). Found and recorded that it fails at eps = 0.5 | coefficient PROVED; remainder CONJECTURE WITH NUMERICAL SUPPORT |
| D1(f): "for each rho" | gap | Added the range rho in (eps, e^{r(P-)}), proved r(P-) > 0, and computed r(P-) = 0.1285 to 0.1290 for eps <= 0.01. Corrected kappa_x(0.001) to 25836 | PROVED |
| D1(g): thresholds 484 and 412 about 2% off | holds (numbers) | Replaced grid values with root-found ones: 64.5/173.7/474.6 and 141.9/405.7/747.8. Stated the equal-width hypothesis | PROVED |
| D1(h) cited but not in the table | minor | Added it as a NUMERICAL row | NUMERICAL |
| D2(a), D2(b) | hold | none | PROVED |
| D2(c): false for beta < 0 | gap | Restated with \|beta\|/(1-beta) for E and 1/(1-\|beta\|) for rho, valid for -1 < beta < 1. Reduces to the original for beta >= 0. Signed form shown to fail at the review case; \|beta\| form checked on 300 cases with beta in (-0.95, 0.99). Corrected "removes most of the discrepancy" (true on MNIST, partial on CIFAR) | PROVED |
| D2(d): needs beta >= 0 | gap | Restricted to 0 <= beta < 1, showed where the proof uses it, and recorded the counterexample (reproduced in the check) | PROVED (0 <= beta < 1) |
| D2(e): formal derivation wrong (A shifts too) | gap | Rederived: G = Gt(. + c) - (c/R^2) K Qt + O(R^-3). The derivation found one more correction to the review's expansion. The end layer of ~c steps loses mass c Gt(R-1), so B(1) = c kappa e(1) and Qt = kappa^2 int e^2 - kappa e (the review's Q plus a constant -kappa e(1)). With this Qt the residual falls ~1/R in all 6 cases. With the review's Q it stalls when eps > 0. Stationarity Qt'(u*) = 0 keeps the peak law | CONJECTURE WITH NUMERICAL SUPPORT (unchanged) |
| D2(f), D4(c) | hold numerically | none | CONJECTURE WITH NUMERICAL SUPPORT |
| D3(a)-(g) | hold | Scoped the Kepler quantiles and the sd/3 rule to the cosine without floor | PROVED |
| D4(a) | holds | none | PROVED |
| D4(b): linear and polynomial formulas give u* < 0 for small kappa; global peak of floored and warmup cosine needs the endpoint comparison | gap | Added u = 0 when kappa <= 1 - eps (linear) or kappa <= p (polynomial), and the u = 1 case for linear. Stated the global peak for the floored and warmup cosine via D1(f), with the scaling K_u = K_cos(.; (1-w) kappa)/(1-w). New checks: 19 small-kappa cases and 6 endpoint cases | PROVED |
| (Cont)/Limitations: "link proved (T1 Cor 1(a))" | overclaim | Stated that the bound is vacuous at the harness kappa and that the link there is numerical | (assumption text) |
| (Spec): "e^{-6} below 0.3%" | minor | Replaced with the relative residual perturbation 0.7 e^{-6}/(w - 0.3) = 0.35% to 0.87%, labelled heuristic | (assumption text) |
| Data: "CI-resolved" early windows | false claim | Window 1 of base 0.1 spans 0; only windows 2 and 3 are resolved. Corrected, and checked in d5 | FAILS on base-0.1 windows 2-3 |
| Data: improvement and peak-window agreement unresolved | overclaim | Relabelled CONSISTENT, NOT DISCRIMINATING. RMSE differences are below the mean half-CI on every curve, and peak windows overlap neighbours. The closed-form-vs-model match is called a consistency check, and the D2(e) shape-term caveat was added | CONSISTENT, NOT DISCRIMINATING |

**Lean candidates** (finite sums, products, inequalities and algebra that survived review; no limits or numerics):
- D0: the discrete ratio criterion and the clipped-increment iff for unimodality. Finite sequences; G is a
  finite product.
- D2(a): the costate recursion G(s) = h eta_s A(s) + beta G(s+1) from 2x2 matrix products.
- D2(b): the mass identity sum G = 1 - dy_R/dy_0.
- D2(c) (\|beta\| form): the E recursion, its unrolling, and both bounds. Finite sums and the triangle inequality.
- D2(d) (0 <= beta < 1): a finite geometric-sum inequality.
- D1(a): the t-substitution identity for p = (1/e)'. This is trigonometric algebra and only a weaker candidate.

Not candidates: D1(b)-(g) and D3, D4 (real analysis: derivatives, IVT, integrals, asymptotics), the conjectures
D1(e) remainder, D2(e), D2(f) and D4(c), and D1(h) and the data comparison (numerical).
