# THEOREMS: the theorem list of the ramp theory program

Every row is copied from its source file (T1.md ... T6.md, pillars/{C,D,E,F,H}/THM.md) after its
adversarial review and repairs. Labels are the **final** labels of the source; none is upgraded here.
Where two files disagree, the row keeps its own file's label and the disagreement is listed in
section 13.

Columns:
- **label**: final label (PROVED; PROVED UNDER ASSUMPTION; CONJECTURE = conjecture with numerical support;
  FAILED = false as stated, with a counterexample; NUMERICAL; COMPUTER-ASSISTED; other source labels verbatim).
- **review**: outcome of the independent adversarial review. holds / repaired (a gap or overclaim was
  fixed; pointer) / failed (counterexample; pointer).
- **Lean**: theorem names (module in brackets) or "not formalized" with the reason. Every module compiles
  with `lake env lean <file>`; every `#print axioms` shows only `propext, Classical.choice, Quot.sound`
  (re-run for this file: Ramp 7, PillarC 50, PillarD 13, PillarE 56, PillarF 41, PillarG_T5 18, PillarH 37,
  PillarAB_T6 26 prints).
- **check**: script, run from `theory/` with `.venv/bin/python`.
- **lit**: KNOWN (cite) / PARTLY (what is new) / NEW, relative to `LITERATURE.md` and `lit/*.md`.

Module abbreviations: [R] Ramp.lean, [C] PillarC.lean, [D] PillarD.lean, [E] PillarE.lean,
[F] PillarF.lean, [G] PillarG_T5.lean, [H] PillarH.lean, [AB] PillarAB_T6.lean.

---

## 1. Setting and models

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| M | Two tasks, one boundary, R updates, replay ratio lam_t per step; under (S) each eigendirection is an independent heavy ball chasing target lam_t; F = 1/2 sum_i c_i [(y_{R,i} - w)^2 + w(1-w)], c_i = h_i Delta_i^2 | (Q) quadratic, (S) shared Hessian, (E) exact gradients, (HB) heavy ball any lr, (W) F = w L_old + (1-w) L_new (`MODEL.md`) | DEFINITION (reduction derived in MODEL.md) | — | affine response is the definition `Ramp.yResp`; derived from the recursion in [G] `lemma0`, [D] `forward_response` | `model.py`; `checks/model2_check.py` (1): 4.8e-14 | routine (LITERATURE C1) |
| M2 | General model: different, non-commuting Hessians (Q2), replacement mixture (Mix), any beta and lr, optional finite buffer (B2), multi-task streams with velocity reset (S2), optional iid-mixture minibatch noise (N2) with exact covariance incl. mixture term lam(1-lam)(g_o - g_n)(g_o - g_n)^T/b; exact costate and exact moment recursion | `MODEL2.md` | DEFINITION + 40 checks pass | — | not formalized (code model) | `checks/model2_check.py`: costate vs complex step 4.3e-15; moments vs enumeration 9.1e-15 | — |
| M6 | M2 without (S), one boundary, no noise; state-space form bilinear in (theta, lam) | (Q6), optional (C) commuting (`T6.md`) | DEFINITION | — | `Model E` structure [AB] | `checks/t6_lib.py` | — |

## 2. Response kernel and its known parts

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T1 Thm 1(a) | y_{R,i}(lam) = y^free_{R,i} + sum_s G_i(s) lam_s, G_i = h_i e_1^T A_{R-1}...A_{s+1}(eta_s, -1)^T, independent of (y_0, u_0) | M, any beta, any lr | PROVED | holds (review/T1-REVIEW.md) | [G] `lemma0`, `lemma0_G_indep`; [D] `forward_response` | `checks/t1_check.py` (1.0e-15) | KNOWN: Hara et al. 2019 Eq. 2/Thm 5; Bergsma et al. 2509.25380 App. J.3 Eqs. 14-16 (beta = 0); Franceschi et al. 2017 (product of Jacobians) |
| T1 Thm 1(b) | Exact expansion F(lam + d) - F(lam) = sum_s D(s) d_s + 1/2 sum_i c_i <G_i, d>^2, D(s) = sum_i c_i (y_{R,i} - w) G_i(s) | M, any beta, any lr | PROVED | holds | [R] `expansion_exact`; [G] `identity2`, `identity2_lemma0`; [E] `E1a` | `t1_check.py` (3.0e-16) | KNOWN in substance (convex quadratic in an affine image; Franceschi 2017 hypergradient); new only as packaging for replay ratio (LITERATURE C1) |
| T1 Thm 1(c) | dF/dlam_s = D(s): residual x kernel | M, any beta, any lr | PROVED | holds | special case dH = 0 of [AB] `hasDerivAt_Fl`, `Dker_of_dH_zero` | `t1_check.py` | KNOWN: Franceschi et al. 2017 Sec. 3.1 (lit/lr-kernel.md) |
| T1 Thm 1(d) | beta = 0: G_h(s) = h eta_s prod_{t>s}(1 - eta_t h) (lr x persistence) | M, beta = 0 | PROVED | holds | [R] `yrec_closed` | `t1_check.py` (2.2e-15) | KNOWN: Bergsma 2509.25380 App. J.3 Eqs. 14-16; Hara 2019 Eq. 2, Thm 5 |
| T1 Thm 1(e) | beta = 0.9 kernel close to beta = 0 kernel at lr eta/(1-beta) for kappa < R | M, beta = 0.9 | CONJECTURE WITH NUMERICAL SUPPORT, weak (sup error 1.4% at kappa = 1 to 90% at 1000; factor 10 at last step; breaks for kappa >= R) | repaired: scope kappa < R (review/T1-REVIEW.md); superseded by C3 on the overdamped tail and FALSE for kappa > R (pillars/C/THM.md C3(e)) | not formalized (conjecture) | `t1_check.py` | NOT FOUND as a stated kernel (lit/lr-kernel.md) |
| D2(a) | Any real beta: G(s) = h eta_s A(s) + beta G(s+1), A(s) = 1 - sum_{j>s} G(j) | M, any real beta, any lr | PROVED | holds (pillars/D/REVIEW.md) | [D] `D2a`, `D2a_px`, `D2a_pu` | `pillars/D/checks/d2_momentum.py` | NEW (D lit delta) |
| D2(b) | sum_s G(s) = 1 - dy_R/dy_0 (u_0 fixed) | M, any real beta | PROVED | holds | [D] `D2b` | `d2_momentum.py` | NEW (D lit delta) |
| C0 | Persistence P_t is a Polyak heavy ball run backwards in time from rest at 1; G(s) = P_s - P_{s-1}; Volterra form G(s) = h sum_{t>=s} beta^{t-s} eta_t P_t; mass 1 - P_{-1} | M, any real beta, any lr | PROVED | holds (pillars/C/REVIEW.md) | [C] `C0_a`, `C0_rec`, `C0_one`, `C0_mass`, `C0_volterra` | `pillars/C/checks/c_check.py` | PARTLY: adjoint standard (Hara 2019); the reversed-Polyak reading not found (C lit delta) |

## 3. Peak law

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T1 Cor 1(a) | \|R G(s) - K(u_s)\| <= K(u_s)(exp(eps_R) - 1), eps_R = (kappa^2 + 3 kappa)/R | beta = 0, cosine no floor, kappa/R <= 1/2, R >= 3 | PROVED | holds; bound vacuous at harness kappa (pillars/D/THM.md sec. 7) | not formalized (real analysis) | `t1_check.py` (R x error 1.9, 3.6, 7.1) | NEW |
| T1 Cor 1(b) | Continuum kernel is a hump with unique peak t(1 + t^2) = kappa/pi, t = tan(pi u*/2); 1 - u* ~ (2/pi)(pi/kappa)^{1/3}; mass 1 - e^{-kappa/2} | beta = 0, cosine no floor | PROVED | holds | not formalized (real analysis) | `t1_check.py` | PARTLY: late hump known qualitatively (Bergsma 2509.25380 Secs. 3-4); peak equation and cube-root law NOT FOUND |
| T1 Cor 1(c) | Same peak with floor and momentum, to one window | harness floors, beta = 0.9 | CONJECTURE WITH NUMERICAL SUPPORT | holds as conjecture | not formalized | `t1_check.py` | — |
| D0 | G(s+1) >= G(s) iff d_s := 1/eta_{s+1} - 1/eta_s <= h; unimodal for every h in (0, 1/max eta) iff clipped increments nondecreasing; sufficient: 1/eta convex | beta = 0, (Stab) | PROVED | holds | [D] `D0_rise_iff`, `D0_fall_iff`, `D0_rise_strict_iff`, `D0_fall_strict_iff`, `D0_unimodal_iff`, `D0_convex_suff` | `pillars/D/checks/d1_floor.py` | step criterion elementary (= T2.1); clipped-increment iff NEW |
| D1(a) | Floored cosine: critical points are roots of (1-eps) t(1+t^2)/(1 + eps t^2)^2 = kappa/pi | beta = 0, continuum, (Cos_eps), kappa > 0 | PROVED | holds | [D] `D1a`, `hasDerivAt_Kker`, `Ecos_eq_integral` | `d1_floor.py` | NEW |
| D1(b) | p = (1/e)' unimodal; max P(eps) = (9 pi/(16 sqrt 3)) eps^{-3/2}(1 + O(eps)) | same | PROVED | holds | not formalized (real analysis) | `d1_floor.py` | NEW |
| D1(c) | kappa < P(eps): rise, fall, rise; kappa >= P(eps): increasing, max at u = 1 | same | PROVED | holds | not formalized | `d1_floor.py` | NEW |
| D1(d) | Main-peak bracket; u1 strictly increasing in eps on [0, eps_max(kappa)) | same | PROVED (range added after review) | repaired (pillars/D/THM.md sec. 8) | not formalized | `d1_floor.py` | NEW |
| D1(e) coefficient | du1/deps at eps = 0 = (2/pi) t(1+2t^2)/(1+3t^2) | same | PROVED | holds | not formalized | `d1_floor.py` | NEW |
| D1(e) remainder | relative error <= eps(1 + 1.5 t^2) for eps <= 0.4 | same | CONJECTURE WITH NUMERICAL SUPPORT (3785 cases; fails at eps = 0.5) | failed: original 1.5 eps t^2 FALSE (pillars/D/REVIEW.md) | not formalized | `d1_floor.py` | — |
| D1(f) | Endpoint vs hump: unique kappa_rho for rho in (eps, e^{r(P-)}); endpoint overtakes at kappa_x(0.01) = 812.0, kappa_x(0.001) = 25836 | same | PROVED (range added; thresholds computed numerically) | repaired | not formalized | `d1_floor.py` | NEW |
| D1(g) | Window masses exact; M_last/max M_k strictly increasing in kappa | beta = 0, continuum, equal windows | PROVED | holds | not formalized | `d1_floor.py` | NEW |
| D1(h) | Discrete hump peak = u1 to 3.5e-4 (R = 1200) and 9.5e-4 (R = 500), kappa in [30, 300] | beta = 0, harness | NUMERICAL | added after review | not formalized (numerical) | `d1_floor.py` | — |
| D2(c) | Lag decomposition G = L_beta Gt + rho with \|beta\| bounds | -1 < beta < 1 | PROVED (restated with \|beta\|) | repaired: signed form false for beta < 0 | [D] `D2c_decomp`, `D2c_E_bound`, `D2c_rho_bound` | `d2_momentum.py` | NEW |
| D2(d) | g = G - beta G(.+1) >= 0 nonincreasing on a tail => G nonincreasing there (momentum never puts the peak after g's) | 0 <= beta < 1 | PROVED (0 <= beta < 1) | repaired; FALSE for beta < 0 (beta = -0.3 counterexample) | [D] `D2d`, `D2d_fails_neg` | `d2_momentum.py` | NEW |
| D2(e) | Lag law s_peak(beta) = s_peak(eff. lr) - beta/(1-beta) + O(1/R) | M, kappa <= P(eps)/3 | CONJECTURE WITH NUMERICAL SUPPORT | repaired derivation (formal) | not formalized | `d2_momentum.py` | PARTLY: sign of shift observed empirically by Bergsma App. E.3 |
| D2(f) | Harness: HB peak = u1 - 9/R within 0.65 (MNIST) / 1.2 (CIFAR) steps | harness | CONJECTURE WITH NUMERICAL SUPPORT | holds numerically | not formalized | `d2_momentum.py` | — |
| D3(a) | Spectral kernel Kbar = e(u) phi(E(u)), closed forms (power law, log-uniform) | beta = 0, continuum, (Spec) mu >= 0 | PROVED | holds | not formalized (integrals) | `pillars/D/checks/d3_spectrum.py` | PARTLY: Gamma-integral averaging as in Wen App. L.1 |
| D3(b) | Spectral peak law e'(u) + kappa_eff(u) e(u)^2 = 0, kappa_eff = tilted mean of kappa | same | PROVED | holds | not formalized | `d3_spectrum.py` | NEW |
| D3(c) | Cosine no floor, any mu: peak in [u*(kappa_1), u*(kappa_2)] | same | PROVED | holds | not formalized | `d3_spectrum.py` | NEW |
| D3(d) | Cosine no floor, power-law mu: unimodal; peak at Lambda(u) = chi(E(u)) | same | PROVED | holds | not formalized | `d3_spectrum.py` | NEW |
| D3(e) | Scale-free limit: alpha <= 4/3 no interior peak; 4/3 < alpha < 2 peak at Lambda = 2 - alpha | same | PROVED | holds | not formalized | `d3_spectrum.py` | NEW |
| D3(f) | Width law: Var log Z = pi^2/6 + Var_mu(log kappa) (untruncated) | same | PROVED | holds | not formalized | `d3_spectrum.py` | NEW |
| D3(g) | Polynomial tails e = (1-u)^p: mixture peak at chi(E(u)) = p/(p+1) | same | PROVED | holds | not formalized | `d3_spectrum.py` | NEW |
| D4(a) | Any piecewise-C^1 e > 0: peak condition e' + kappa e^2 = 0; unimodal for all kappa iff ((1/e)')^+ nondecreasing | beta = 0, continuum | PROVED | holds | not formalized | `pillars/D/checks/d4_schedules.py` | NEW |
| D4(b) | Closed-form global peaks for constant, reversed cosine, linear, WSD, step, floored and warmup cosine, polynomial tail | same | PROVED (small-kappa and endpoint cases added) | repaired | not formalized | `d4_schedules.py` | NEW |
| D4(c) | Same lag beta/(1-beta) on linear, WSD, cosine, warmup-cosine | heavy ball | CONJECTURE WITH NUMERICAL SUPPORT | holds numerically | not formalized | `d4_schedules.py` | — |
| D-data | Log-uniform spectrum (3 constants) beats single kappa in RMSE in and out of sample, but every difference < mean half-CI; peak window matched as point estimate on all 4 curves | MNIST curves, model M, (L) | CONSISTENT, NOT DISCRIMINATING; FAILS on base-0.1 windows 2-3 | repaired (pillars/D/REVIEW.md: CI claims) | not formalized (data) | `pillars/D/checks/d5_data.py` | — |

## 4. Sign crossing

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T1 Prop A | G_h > 0 and G_{h'}/G_h nondecreasing in s (TP2) for h < h' | beta = 0, eta_t h' < 1 (larger curvature) | PROVED for beta = 0; numerical for beta = 0.9 in the overdamped regime; FAILS (negative lobes) outside it | repaired: condition on larger h (counterexample eta = 1, R = 20, h = 0.5, h' = 1.5; review/T1-REVIEW.md) | [R] `Gk_pos`, `propA_step`, `propA` | `t1_check.py` | NEW (lit/lr-kernel.md: not found) |
| T1 Prop B | D has at most one sign change, hurts -> helps | beta = 0, eta_t h_i < 1, constant base, y_0 = 1 | PROVED UNDER ASSUMPTION | holds; equal start load-bearing (review counterexample) | [R] `propB_abstract`; concrete case (distinct curvatures) via [E] `E2`, `E2_yR_antitone` | `t1_check.py` | NEW (application of Karlin variation diminishing) |
| T1 Prop B' | Crossing moves later as base rises: dD(s)/dlam0 = sum c_i (1 - P_i) G_i(s) > 0 | same | PROVED UNDER ASSUMPTION (same) | holds | [C] `C2_B'_pos`, `C2_B'_deriv` (beta = 0 with X < 1 included) | `t1_check.py` | NEW |
| T1 Prop C | Replay at different times are substitutes | M, all G_i >= 0 | PROVED (whenever all G_i >= 0) | holds | [R] `propC`; [C] `C2_C` | `t1_check.py` | NOT FOUND as stated; mathematically routine (LITERATURE C4) |
| E0(a) | Positive TP2 kernels + sign-ordered residuals give single crossing (any index set) | abstract | PROVED | holds; novelty reframed | [E] `E0a`, `E0a_SC`, `E0a_key` | `pillars/E/checks/e_check.py` | KNOWN: Karlin 1968 variation diminishing |
| E0(b) | Threshold form; final positions nonincreasing in h => omega nonincreasing | abstract | PROVED | holds | [E] `E0b`, `E0b_mono`, `E0b_threshold`, `E0b_SC`, `E0b_SCrev` | `e_check.py` | KNOWN: MLR implies FOSD |
| E0(c) | Exact failure set W_bad; measure <= sum of up-steps | abstract | PROVED | holds | [E] `E0c_iff`, `E0c_all`, `Wbad_step`, `E0c_measure` | `e_check.py` | KNOWN (sequence fact) |
| E1-L | Window masses positive and TP2 in (h, k) | beta = 0, eta h < 1 | PROVED | holds | [E] `E1L`, `E1L_conc`, `E1L_gen` | `e_check.py` | application |
| E1(a) | Exact window response dF_k = delta B_k (omega0_k + tau_k - w), tau_k = (delta/2) sum c g^2 / sum c g | M, any beta, base, start | PROVED | holds | [E] `E1a`, `E1a_omega`, `E1a_LQ` | `e_check.py` | elementary (quadratic expansion) |
| E1(b) | Windows single-cross at (w, delta) iff w not in W_bad(delta); for every w iff omega_k nonincreasing | beta = 0, (GD0), (Step) | PROVED | holds | [E] `E1b_B_pos`, `E1b`, `E1b_all`, `E1b_om0_antitone`, `E2_windows` | `e_check.py` | application |
| E1(c) | Margin condition: first-order helps-set terminal and no marginal window => windows single-cross; Model M form needs B_k > 0 | any F convex quadratic in lam | PROVED (repaired) | repaired: B_k > 0 and terminal hypothesis added (counterexample B_11 = -0.00914; pillars/E/REVIEW.md) | [E] `E1c_general`, `E1c_marginal_iff`, `E1c_model` | `e_check.py` (R1, R1b) | elementary |
| E1(d) | \|W_bad(delta)\| <= TV+(tau); <= (delta/2) max g only if gbar unimodal; wedge for one direction | E2 hypotheses | PROVED (summary chain repaired) | repaired: max-g bound false without unimodality (0.0359 > 0.0307) | [E] `E1d_size`, `E1d_size_unimodal`, `E1d_location`, `E1d_one_direction`, `E2_E1d_size` | `e_check.py` (R2, R3) | NEW (harness flip-set computations) |
| E2-L | Abel formula y_R = lam_{R-1} + (y_0 - lam_0) P(h) - sum_s (lam_{s+1} - lam_s) Pi_s(h) | beta = 0 | PROVED | holds; (Step) not needed | [E] `E2L` | `e_check.py` | NEW |
| E2 | Base nonincreasing in time and y_0 - lam_0 >= 0 nonincreasing in h => single crossing for every w | beta = 0, eta h < 1, (S) | PROVED | holds (0/12000) | [E] `E2_yR_antitone`, `E2`, `E2_windows`, `E2_E1d_size` | `e_check.py` | NEW |
| E2-R | Equal starts below a constant base give help -> hurt only | same | PROVED | holds | [E] `E2R` | `e_check.py` | NEW |
| E2-S | Drifting collinear stream starts satisfy E2's hypothesis | collinear optima, beta = 0 | PROVED (Example repaired: equal pi, or sbar_k nondecreasing) | repaired (R4) | [E] `E2S`, `E2S_stream`, `stream_objective`, `DS_example_targets`, `running_mean_mono` | `e_check.py` | NEW |
| E4(a) | Exact multi-task stream: phase-summed response single-crosses for every objective weighting | collinear drifting optima, beta = 0, same lr per phase | PROVED UNDER ASSUMPTION | holds | [E] `E4a`, `E4a_M_pos` (sign-ordering step; chain-rule formula taken as given) | `e_check.py` | NEW |
| E4(b) | Boundary-sum approximation single-crosses under (i) proportional gaps or (ii) shared y_i nonincreasing in h and wbar_i nondecreasing | each boundary its own M | PROVED (repaired) | repaired: (ii) hypothesis added (R7) | [E] `E4b_i`, `E4b_ii` | `e_check.py` | NEW |
| E5 | Momentum: single crossing for any beta whenever (K+) holds | constant base, y_0 = 1, u_0 = 0, (K+) | PROVED UNDER ASSUMPTION (K+) | holds (needs B > 0) | [E] `E5`, `E5_windows`, `hb_const_shift`, `hb_const_final`, `hbRun_beta0` | `e_check.py` | application |
| E5-K | (K+) at beta = 0.9 in the overdamped regime (kappa <= 31.6 MNIST, <= 13.2 CIFAR) | beta in (0,1), every curvature overdamped at every step (OD), constant base, y_0 = 1, u_0 = 0 | PROVED UNDER ASSUMPTION (OD), via pillar C C1-C2 (was CONJECTURE WITH NUMERICAL SUPPORT, written before pillar C; relabeled after checking C1(c), C2(A), C2(B) give exactly (K+)) | holds; relabeled in pillars/E/THM.md (Consistency fix (integration, 2026-11-18)) | [C] `C2_A`, `C2_B` (not re-stated in [E]); u_0 != 0 variant numerical only | `e_check.py` | — |
| E6 | Non-shared Hessians probe: 0 to 4 of 150 violations at beta = 0 | M2 | NUMERICAL (observation only) | holds | not formalized | `e_check.py` | — |
| C2 | Props A (strict TP2), B, B', C of T1 for heavy ball when every direction is overdamped at every step | M, (OD) repaired: beta in (0,1) with X <= (1 - sqrt beta)^2, or beta = 0 with X < 1; (B-start) for B, B' | PROVED UNDER ASSUMPTION (OD) | repaired: beta = 0, X = 1 boundary (pillars/C/REVIEW.md, R1) | [C] `C2_A_step`, `C2_A`, `propB_tail`, `yResp_bstart`, `C2_B`, `C2_B'_pos`, `C2_B'_deriv`, `C2_C` | `c_check.py`, `c_repair.py` | NEW |
| T6 6.5(b) | Single crossing under an ordering condition (O) | M6, (C) | PROVED UNDER ASSUMPTION (O) | repaired: Gt_i > 0 explicit | [AB] `propB_O` (abstract; link to T6 kernels not formalized) | `checks/t6_check.py` | NEW |
| T6 6.5(c) | H_o = rho H_n: residual signs ordered by curvature | beta = 0, y_0 = 1 | PROVED | holds | [AB] `prop65c` | `t6_check.py` | NEW |
| T6 6.5(d) | H_o = rho H_n, rho >= 0.1: kernels TP2, so Prop B holds | same | CONJECTURE WITH NUMERICAL SUPPORT (0/1359; TP2 fails for rho < 0.1, 132/1316) | supported | not formalized | `t6_check.py` | — |
| T1 data | Sign pattern (B), base ordering (C), crossing order (B') on four MNIST curves | (L) for C, B' | CONSISTENT (not a sharp test) | repaired: finite windows can flip signs (w = 0.31001 example) | — | `checks/t1_data.py` | — |
| E data | Observed pattern consistent with E2 + E1; violation needs w in W_bad(0.3), width <= 0.085 (beta = 0), 0.055 at beta = 0.9, kappa = 86 | M | CONSISTENT (not a sharp test) | holds with notes | — | `e_check.py` | — |

## 5. Momentum

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| C1 | Overdamped tail: G > 0, 0 < P increasing, ratio in [mu_1(X), 1 - eta_t h], mu_1 > 0; sharp in R | (OD-tail) repaired, any lr | PROVED under repaired (OD-tail) | repaired (R1: beta = 0, eta = (0.5, 1, 0.3) gives G = (0, 0.7, 0.3)) | [C] `C1_a`, `C1_b`, `C1_mu1`, `C1_c`, `C1_d` | `c_check.py`, `c_repair.py` | NEW (constant-lr positivity classical) |
| C3(a)-(c) | Exact factorization G/G_eff = (1 + e_n) prod (1 - a_k(1+e_k))/(1 - a_k); e^+ closed form, e^+(x_-) = sqrt beta; e_0 = -beta, lower bounds | (OD-tail), (D) nonincreasing lr | PROVED | holds | [C] `C3_a`, `C3_a_bounds`, `C3_b`, `eplus_closed`, `eplus_bounds`, `eplus_xminus`, `C3_c_e0`, `C3_c_ge`, `C3_c_lower`, `C3_c_lower2` | `c_check.py` | NEW |
| C3(d) | Two-sided log envelope L^- <= log(G/G_eff) <= L^+ | same | PROVED | holds | not formalized (real logs; not a candidate) | `c_check.py` | NEW |
| C3(e)(i),(ii) | Last-step factor exactly 1 - beta; G_eff has exactly #{t >= 1 : a_t > 1} sign changes | M | PROVED | repaired: t >= 1 (R2; kappa = 1200.001) | [C] `C3_e_i`, `C3_e_ii`, `GeffF_sign` | `c_check.py` | NEW |
| C4(a)-(c) | Terminal layer: exact last-steps formula; sandwich h eta~ P <= G <= h eta~; delivered fraction 1 - beta^{R-s} up to lr-variation terms | (a) any lr; (b) (OD-tail); (c) + (D) | PROVED | holds | [C] `C4_a`, `C4_a_last`, `C4_a_second`, `C4_b`, `C4_c` | `c_check.py` | NEW |
| C4(d) | Kernel strictly decreasing on last n steps if M_n < beta^n; L >= 1 iff h eta_{R-1} < beta (so for beta > 1/4 under (OD)) | (OD-tail), (D) | PROVED (corrected L >= 1 criterion) | failed then repaired: "L >= 1 for every beta > 0" FALSE (beta = 0.1, x = 0.4; R4) | [C] `C4_d`, `C4_d_M`, `C4_d_exact`, `C4_d_quarter`, `C4_d_counterexample`, `Mn_one`, `one_sub_Pk_le_Mn` | `c_check.py`, `c_repair.py` | NEW |
| C5 | Underdamped head: schedule-only bounds on \|P\|, negative mass, head mass, \|P_{-1}\| | (D), head in (x_-, x_+ - gamma), beta in (0,1) | PROVED UNDER ASSUMPTION; rigorous but loose (MNIST kappa = 100: bound 1.75e-3, truth 7.5e-6) | holds | not formalized (trigonometric comparison) | `c_check.py` | ingredients classical (Sturm/Riccati comparison) |
| C6 | With underdamped heads: Prop A on each tail; Prop B on common tail T* under margin \|w - lam0\| > (1 - lam0) eps_P; B' needs eps_P < 1; Prop C up to an additive defect | (D) | PROVED UNDER ASSUMPTION (D) ((B'_delta) also eps_P < 1) | repaired: B'_delta FALSE without eps_P < 1 (R5, dD(2)/dlam0 = -0.0042) | [C] `C6_A`, `C6_B`, `C6_B_head`, `C6_head_mass_ov`, `C6_B'_pos`, `C6_C` | `c_check.py`, `c_repair.py` | NEW |
| C7(a) | Constant lr: complex-root sign criterion R phi > pi; real negative roots alternate; stable iff x < 2(1 + beta) | constant lr, beta in (0,1) | PROVED | holds | not formalized (sin/arccos) | `c_check.py` | PARTLY: classical constant-lr heavy-ball analysis (Polyak; Goh 2017) |
| C8 | Under schedule-only (SC) the momentum kernel is unimodal (peak possibly at s = 0); (SC) verified on 401 kappa per harness schedule | 0 < beta < 1 (THM restricted to this range, Consistency fix (integration, 2026-11-18)), P > 0, a < 1 | PROVED UNDER ASSUMPTION (SC) | holds (pillars/C/REVIEW.md); Lean found strict form false at beta = 0 (R = 4 counterexample, section 11); THM.md now restricted | [C] `C8` (for 0 < beta < 1 only) | `c_check.py` | NEW |
| C-data | MNIST band kappa in [50, 146]: windows 10-12 in common overdamped tail for whole band, window 9 only for kappa <= 122.9 | M | computation on a kappa grid | repaired (R7) | not formalized | `c_repair.py` | — |

## 6. Different Hessians and the retention objective (T6)

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T6 Lemma 0 | theta_R affine in each single lam_t; bilinear on coordinate planes | M6 | PROVED | holds (review/T6-REVIEW.md) | [AB] `lemma0_affine`, `lemma0_plane` | `checks/t6_check.py` | elementary |
| T6 6.1(a) | Exact costate kernel D(s) = -g_R^T P_lam(s) q(theta_s) | M6, any beta, any lr, non-commuting | PROVED | holds | [AB] `Dker`, `hasDerivAt_Fl`, `costate_formula` | `t6_check.py` | PARTLY: standard discrete adjoint; new as application (T6 lit) |
| T6 6.1(b) | Exact identity D = D_T0 + D_X + D_C for any reference ratio mu (bookkeeping, mu-dependent) | same | PROVED | repaired: "channels" reading overclaimed; terms 30-330 x max\|D\| and cancel | [AB] `qf_split`, `P_duhamel`, `Dker_split`, `Dker_of_dH_zero`, `Dker_of_Delta_zero`, `DX_const` | `t6_check.py`, `t6_repair.py` | NEW (cross term; Wen has common optimum) |
| T6 6.1(c) | Commuting: dy_R/dlam_s = m_s P_lam(s), m_s = h_o(1 - y_s) + h_n y_s | (C), any beta | PROVED | holds | [AB] `comm_hasDerivAt`, `Dker_comm` | `t6_check.py` | PARTLY: beta = 0 persistence factor is Bergsma 2509.25380 App. J.3 |
| T6 6.1(d) | Curvature-only channel: product formula; for one direction D(s)/eta_s varies only through prod_{t != s} | common optimum, (C), beta = 0 | PROVED ("no hump" for one direction only) | repaired: fails with several opposite-delta directions (sign change at R = 30) | [AB] `curvature_only_kernel`, `curvature_only_kernel_div`, `curvature_only_kernel_nonpos` | `t6_repair.py` | KNOWN: discrete analogue of Wen et al. Eq. 10 (bias part) |
| T6 6.2(a) | Exact second-order remainder | M6, any beta | PROVED | holds | [AB] `remainder_exact`, `theta_diff_exact`, `theta_diff_split` | `t6_check.py` | NEW |
| T6 6.2(b,c) | Explicit remainder bound; Gamma = Gamma' = 1 at beta = 0 | M6 | PROVED (Gammas numerical for beta > 0) | holds | [AB] `remainder_bound`, `remainder_bound_beta0` | `t6_check.py` | NEW |
| T6 6.3(a) | Continuum limit of the commuting kernel with error bound | beta = 0, cosine no floor, constant base, y_0 = 1 | PROVED | holds (loose) | not formalized (continuum) | `t6_check.py` | NEW |
| T6 6.3(b) | Peak equation pi t(1+t^2) = Q(u), 1/Q = E/kappa_o + (1-E)/kappa_lam; unique peak | same, psi >= -3/2 | PROVED | holds | not formalized | `t6_check.py` | NEW |
| T6 6.3(c) | Peak strictly between U(kappa_o) and U(kappa_lam); later than shared iff h_o > h_n | same, lam_0 in (0,1) | PROVED | repaired: endpoints lam_0 in {0,1} excluded | not formalized | `t6_repair.py` | NEW |
| T6 6.3(d) | Peak strictly monotone in base ratio, direction sign(h_o - h_n) | same | PROVED | holds | not formalized | `t6_check.py` | NEW |
| T6 6.3(e') reformulation | Critical points solve psi = Psi(u; kappa_lam) | same | PROVED | added after review | not formalized | `t6_repair.py` | NEW |
| T6 6.3(e') threshold | Unique peak whenever psi > psi_c ≈ -29.84 (cusp at kappa_lam ≈ 8.12) | same | CONJECTURE WITH NUMERICAL SUPPORT | added after review | not formalized | `t6_repair.py` | — |
| T6 6.3(f) | Same peak with beta = 0.9 at effective lr; monotone in base with harness floors | harness | CONJECTURE WITH NUMERICAL SUPPORT (0/516 wrong-direction curves) | strongly supported | not formalized | `t6_check.py` | — |
| T6 6.4(a) | Exact cross second derivative d^2F/dlam_r dlam_s | M6, any beta | PROVED | holds | [AB] `cross_exact`, `cross_stencil`, `Cdiag_nonneg` | `t6_check.py` | NEW |
| T6 6.4(c) | Closed form and complement criterion delta(y_R - y*) > m_s prod_{t>=s}(1 - eta_t h_t) | (C), beta = 0, eta_s > 0 | PROVED | repaired: eta_s > 0 added | [AB] `cross_comm_beta0`, `complement_criterion` | `t6_check.py` | NEW (complements impossible in Wen's model) |
| T6 6.4(e) | Curvature-only channel gives weak substitutes (d^2F/dlam_r dlam_s >= 0); strict > 0 needs some delta_i != 0, fails when every delta_i = 0 (restated in T6.md, Consistency fix (integration, 2026-11-18)) | common optimum, (C), beta = 0 | PROVED (beta = 0, weak form); FALSE at step level with momentum | repaired: restricted to beta = 0 (36/150 at beta = 0.5, 81/150 at 0.9) | [AB] `curvature_only_substitutes` (conclusion >= 0, not > 0) | `t6_repair.py` | PARTLY: implied by Wen Eq. 10, not stated there |
| T6 complements | Complements occur for new-curvature-dominant spectra, not for shared or the mixed spectrum tried (window level) | model, momentum, harness | EXAMPLES | holds | not formalized | `t6_check.py` | NEW |
| T6 P1 | CIFAR response peak moves later with the base ratio if old curvature dominates (direction only; shift 0 to 0.18 of the task) | M6 + class-IL assumption h_o >> h_n | QUALITATIVE MODEL PREDICTION (not registered) | repaired: magnitude was scenario-dependent | not formalized | `t6_repair.py` | NEW |

## 7. Budgeted optimum: late but not last

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T2.0 | KKT threshold (bang-bang) characterization, necessary and sufficient; unique optimal final state; lateness dominance lemma | M, budget sum lam = B, any beta | PROVED | holds (review/T2-REVIEW.md) | not formalized (threshold structure used as definition `Thresh` in [C] `C7_b`) | `checks/t2_check.py` | PARTLY: threshold rule Zhu et al. 2605.25698 Thm 4.1, fractional knapsack; global optimality immediate from convexity |
| T2.1 | beta = 0: G_h(s+1) >= G_h(s) iff 1/eta_{s+1} - 1/eta_s <= h; h_c = 84.5 (cosine), 93.9 (warmup), 9000 (step) | beta = 0, (A1) | PROVED | holds | [D] `D0_rise_iff`, `D0_rise_strict_iff` | `t2_check.py` | NEW (criterion not found; ingredients elementary) |
| T2.2 | Under certificate (C*), unique optimum is the end block; F monotone in lateness order | any beta | PROVED UNDER ASSUMPTION (C*) | holds; (C*) never held at beta = 0.9 in review tests | not formalized | `t2_check.py` | NEW |
| T2.2' | (C*) holds for beta = 0 with nondecreasing lr in the budget-limited regime | (BL), (A1) | PROVED UNDER ASSUMPTION (BL) | holds | not formalized | `t2_check.py` | NEW |
| T2.3 | If 0 < B <= N := #{s : m*(s) > m*(R-1)}, every optimum has lam*_{R-1} = 0 | any beta | PROVED | holds | not formalized | `t2_check.py` | PARTLY: late-but-not-last shown empirically by Bergsma 2509.25380; Wen Thm I.2 (decay breaks end block) |
| T2.3' | Cosine-with-floor, step (beta = 0) and every nonincreasing lr with beta > 0 give non-monotone optima for B <= N; G(R-2) > G(R-1) whenever eta_{R-1} h < beta | stated kernels | PROVED (N values computed) | holds | not formalized | `t2_check.py` | NEW |
| T2.4(a) | beta > 0 constant lr: G = h eta U_{R-1-s}; overdamped: G > 0, unimodal, terminal decreasing layer of k* steps | constant lr | PROVED | holds | not formalized | `t2_check.py` | PARTLY: classical constant-lr heavy ball |
| T2.4(b) | Underdamped sign changes | constant lr | gap for eta h >= (1 + sqrt beta)^2 | repaired by C7(a) | not formalized | `t2_check.py` | — |
| T2.4(c) | Non-decreasing optimum iff ceil(B) > N | one overdamped direction | FALSE as stated | failed (beta = 0.9, kappa = 10, y0 = -3, w = 0.99, N = 272, B = 272.5); replaced by C7(b) | — | review/t2_attack.py | — |
| C7(b) | Unique optimum is non-decreasing iff floor(B) > N or N = 0 | tie-free unimodal G, any lr, one direction r* > 0, equality budget | PROVED (equality budget only) | repaired: FALSE for sum lam <= B with negative entries (R6) | [C] `C7_b`, `C7_exists`, `C7_unique` | `c_repair.py` | PARTLY: threshold form Zhu et al.; corrected momentum statement new |
| T2.5 | beta = 0.9 cosine-type: overdamped kernels have one interior peak | beta = 0.9 | FALSE as stated (strictly decreasing for kappa <= 0.04); CONJECTURE WITH NUMERICAL SUPPORT above that | failed (review/T2-REVIEW.md); repaired by C8 | — | `t2_check.py` | — |
| T2 as asked | "An optimal schedule is non-decreasing" | M | FAILED (true only for beta = 0 with constant / reversed-cosine lr in (BL)) | holds as FAILED | — | `t2_check.py` | — |
| T2 data | Ramp beats constant at equal count: signs agree in 13/15 lr cells, every CI-resolved cell agrees | M | agreement of signs; size ordering across lr schedules wrong | repaired: 2 of 13 span zero | — | `t2_check.py` | — |

## 8. Moments and the limits of feedback

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T3-A | Exact gap identity E(p) - E(q) = sum c_i [e_i(q) d_i + d_i^2/2]; Frank-Wolfe certificate; lower bound | M | PROVED | holds (review/T3-REVIEW.md) | not formalized | `checks/t3_check.py` | elementary (not separately assessed in LITERATURE.md) |
| T3-B | Summation by parts: \|<G, p - q>\| <= TV(G) max_s \|cumulative-replay difference\|; class C_eps corollary | M, equal budgets | PROVED | holds | not formalized | `t3_check.py` | NEW (cumulative-replay bound not found; LITERATURE C6) |
| T3-C1 | Affine schedules: <G, lam> = (sum G)(alpha + beta ubar_G); sum G_i = 1 - phi_i | M | PROVED | holds | not formalized | `t3_check.py` | PARTLY: few-functionals idea in lr-scaling-law papers (Tissue 2024, Luo 2025) |
| T3-C2 | gap(ramp) <= 1/2 sum c_i (1 - phi_i)^2 (0.2 + 0.6 ubar_i - a*_i)^2; near-optimal "if" (not "exactly when") | M | formula PROVED; label narrowed | repaired: can be 10x loose (0.81 vs 0.071 E(0)); (Start) unnecessary | not formalized | `t3_check.py` | NEW |
| T3-D-lemma | Linear minimization over K by sorting | M | PROVED | holds | not formalized | `t3_check.py` | elementary |
| T3-D1 | Minimizers = feasible lam with <G_i, lam> = z*_i; threshold condition necessary only | M | PROVED (corrected) | failed as first written (two places; R = 200, kappa = 300, B = 10 single vertex) | not formalized | review/t3_attack.py | — |
| T3-D2 | k = 1: E* = 1/2 c dist(w - f, [m_-, m_+])^2 and gap(ramp) closed form | M | PROVED | holds | not formalized | `t3_check.py` | NEW |
| T3-E | Deterministic dynamics: feedback equals open loop; oracle controller gains exactly gap(ramp) | M, (E) | PROVED | holds | not formalized | `t3_check.py` | KNOWN: standard control (cite) |
| T3-F | "The ramp is near-optimal" | M | FAILED (kappa = 1000, w = 1/2, B = R/2: ramp loses 28% MNIST / 23% CIFAR of E(0)) | counterexample reproduced | — | `t3_check.py` | — |
| T3-F regime | Gap <= 3.5% (MNIST), 4.0% (CIFAR) of E(0) for ubar in [0.75, 0.94], w in [2/3, 4/5] | single fast direction | CONJECTURE WITH NUMERICAL SUPPORT | holds | not formalized | `t3_check.py` | — |
| T5 Lemma 0 | Noise is a per-direction replay perturbation: y_R = f + sum G (lam + xi) | M + (N1) | PROVED | holds (review/T5-REVIEW.md) | [G] `lemma0`, `lemma0_G_indep`, `zrun_step`, `identity2` | `checks/t5_check.py` | PARTLY: application new (T5 sec. 6) |
| T5 Lemma A | Deterministic Bellman inequality, attained | box + budget | PROVED | holds | [G] `lemmaA_ge`, `lemmaA_eq`, `Jbox_attained`, `Jbox_terminal`, `lemmaA_free_ge`, `lemmaA_free_eq` | `t5_check.py` | KNOWN: deterministic Bellman equation |
| T5 Lemma B | Jensen gap >= uncorrectable variance 1/2 E\|(I - Pi) eta\|^2 | box + budget | PROVED | holds; novelty withdrawn | [G] `Mmin_eq`, `phi_convex`, `lemmaB_jensen`, `lemmaB_box` | `t5_check.py` | KNOWN: Jensen/Madansky (Birge-Louveaux) |
| T5 Lemma B' | Equality without the box; closed form of J^free | no box | PROVED | holds | [G] `lemmaBprime`, `lemmaBprime_concrete` | `t5_check.py` | KNOWN (LQ projector form) |
| T5-1 | No box: gain of best causal policy = N exactly; CE optimal | (N1) lam-independent, (O), pathwise budget | PROVED | holds (exact to 1e-13) | not formalized (assembly; finite-support pieces only, [G] `openloop_bias_variance`) | `t5_check.py` | KNOWN: Bertsekas Vol. I Sec. 4.1 |
| T5-2 | Box + budget: gain <= N; lam-dependent and expected-budget variants | (N1), (O), (P) | PROVED | holds; (O) gap: controller seeing current-batch noise beats N by 19.5x (fixed in (O)) | not formalized | `t5_check.py` | PARTLY: application new |
| T5-3 | Clairvoyant bound gain <= N_clair | lam-independent noise | PROVED | holds | not formalized | `t5_check.py` | KNOWN: Brown, Smith, Sun 2010 |
| T5-4 | Unknown parameters: gain <= I + E N; exact if theta revealed at t = 0 | (N2), (O), (P) | PROVED | holds; near-definitional | not formalized | `t5_check.py` | KNOWN: EVPI (Raiffa-Schlaifer) |
| T5-5a | Tight (= N) when box-free CE policy stays in the box | lam-independent noise | PROVED | holds; hypothesis vacuous for unbounded noise | not formalized | `t5_check.py` | — |
| T5-5b | 0.92-1.07 of N reachable; -0.03 to 0.03 when box binds | harness noise | NUMERICAL | consistent | not formalized | `t5_check.py` | — |
| T5-5c | Small-noise gain ~ N_F | — | CONJECTURE WITH NUMERICAL SUPPORT (weak) | label OK | not formalized | `t5_check.py` | — |
| T5-5d | I attained by identify-then-commit | theta revealed at t = 0 | PROVED for theta revealed at t = 0; numerical otherwise | holds (trivial) | not formalized | `t5_check.py` | — |
| T5-6 | N = (rho/2b) sum_{t <= R-3} G(t)^2 (k = 1); spectrum-free bound | (N1b) | formula PROVED; magnitudes numerical | holds | not formalized | `t5_check.py` | PARTLY (kernel formula for N new) |
| T5 size | N small next to measured adaptive gaps | (Slope), (Cal), rho/c in [0.1, 3], few directions | PROVED UNDER ASSUMPTION; FAILS to be small under the spectrum-free bound | repaired: 60-400x needs few-directions; 2.7x against spectrum-free bound | — | `t5_check.py` | — |

## 9. Noise vs persistence (pillar H)

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| H0 | Exact conditional noise covariance; diagonal b N_ii = h_i^2[(x_i - lam Delta_i)^2 + 2 lam(1-lam) Delta_i^2] + h_i [2 L_mix + s_lam] | M + (N2) | PROVED | holds (pillars/H/REVIEW.md) | [H] `H0_diag`, `H0_diag_S`, `H0_diag_point`, `total_cov_two` (Gaussian covariance as definition) | `pillars/H/checks/h_check.py` | NEW (mixture term; Wen's noise is fixed) |
| H1 | (a) E theta_t = deterministic run; (b) E F = F_det + 1/2 sum tr(Pbar B N B^T); (c) E F = F_det + sum_k V_k b^{-k}, V_k >= 0, b-free | M2 (non-commuting, buffers, streams) | PROVED | holds | (b),(c) [H] `covx_eq_sum`, `H1b`, `H1c`, `Vk_nonneg`, `V1_transport`, `Cs_eq_zero_of_lt`, `Cs_psd` (abstract form); (a) not formalized (probability) | `h_check.py` | PARTLY: Lyapunov sum standard (Hara 2019 analogue); polynomial in 1/b with momentum, non-commuting, retention NEW |
| H2 | Kernel form of V_1 with raw residuals r_i = h_i(x_is - lam_s Delta_i)^2; mixture term 1/(2b) sum lam(1-lam) sum k_i c_i G_i^2 | M + (N2), (Gauss) | PROVED (repaired) | repaired: y-unit form dropped bulk terms (1.14e-2) | [H] `V1_decomp` (kernel form with given residuals) | `pillars/H/checks/h_repair.py` (R1) | PARTLY: beta = 0 weight is the discrete form of Wen App. J.1 Eq. 8 |
| H3 | Ramp minus constant: mix + cross parts favour ramp by 1/(2b) sum (2W + Gamma C)(lam_s - 1/2)^2, identical for ramp and reversed ramp; label part 1/(2b)(sigma_o^2 - sigma_n^2) sum Gamma (lam - lam') | M, leading order in 1/b | PROVED (identities); tracking part: no claim | repaired: constant and label part corrected | [H] `mix_half_sub`, `cross_half_sub`, `mixcross_half_sub`, `mix_reverse`, `cross_reverse`, `label_sub`, `label_ramp_reversed`, `label_ramp_reversed_eq_iff`, `mixcross_bound` | `h_repair.py` (R2) | NEW |
| H4 | N(1) - N(1/2) = [(Sigma_o - Sigma_n)/2 - delta delta^T/4]/b; one direction: lam = 1 noisier iff y < 3/8 + (sigma_o^2 - sigma_n^2)/(4c) | identity M2; threshold M | PROVED | repaired: "only when new-biased" false with label noise | [H] `H4_identity`, `H4_mixture_quieter`, `H4_diag`, `H4_one_diff`, `H4_threshold`, `H4_threshold_equal`, `H4_example` | `h_repair.py` (R3) | NEW |
| H5(a) | E F exactly quadratic in each lam_s, second derivative 2(1 - 1/b) Gamma_s >= 0; affine at b = 1 | M2 | PROVED | holds (sign slip fixed) | [H] `bin_moments`, `H5a_quadratic`, `H5a_second_diff`, `H5a_deriv2`, `H5a_convex`, `H5a_affine_b1`, `hessian_dominates`, `H5a_curvature_bound` | `h_check.py` | PARTLY vs Zhu et al. (concavity of mix parts new) |
| H5(b) | F_det + V_1/b jointly not convex | explicit example | PROVED BY EXPLICIT EXAMPLE (numerical) | holds | not formalized (numerical) | `h_check.py` | NEW |
| H6 | As b -> inf, limit points of constrained optima minimize V_1 over the deterministic optimal set | M2 | PROVED | holds | not formalized (limits) | `h_check.py` | NEW |
| H7 | Transport channel (H_o != H_n): noise part depends on when; sign not fixed (old-specific +0.428, new-specific -0.313) | M2 blocks | NUMERICAL ILLUSTRATION | repaired: "noise rewards late replay" false | not formalized | `h_repair.py` (R4) | KNOWN in one sign: Wen et al. mechanism |
| H answer (3) | Mix + cross parts of V_1 largest at lam = 1/2, fall toward lam = 1 | M, weights 2W + Gamma C >= 0 | PROVED (mix + cross parts only) | repaired: wrong proof cited earlier | [H] `mixcross_antitone`, `mixcross_le_half` | `h_check.py` | NEW |
| E2-1 | Pure (A): rho = 1 exactly | M | PROVED (by H1(a)) | holds | via H1 (not separately) | `pillars/H/checks/h_e2.py` | NEW |
| E2-2 | Pure (B): rho_B = 1/8 + O(1/b) | M, away from stability edge | PROVED as b -> inf (H1(c)) + numerical | holds | not formalized (limit) | `h_e2.py` | NEW |
| E2-3 | No bulk: noise share f(200) <= 1.7e-3, rho >= 0.9985, iid and stratified | six E1 spectra | NUMERICAL PREDICTION under stated assumptions | repaired: sampling scheme stated | not formalized | `h_e2.py`, `h_repair.py` (R6) | NEW |
| E2-4 | rho = 0.5 only with a large low-curvature bulk (5 of 18 cells, N_x = 4.4e4-5.6e4); rho > 1 possible | scanned bulk | NUMERICAL, CONDITIONAL on the bulk | failed then repaired: old tables copied and old crossings were poles (R7, R8) | not formalized | `h_repair.py` (R7, R8) | NEW |

## 10. Finite buffer and the newest-task cost

| id | statement | model / assumptions | label | review | Lean | check | lit |
|---|---|---|---|---|---|---|---|
| T4 L1 | Buffer gradient h0 Ghat(theta - ahat), ahat = a + X^+ eps_B | linear regression, isotropic Gaussian | PROVED | holds (review/T4-REVIEW.md) | not formalized (input to [F] F4) | `checks/t4_check.py` | PARTLY (LITERATURE C7) |
| T4 L2 | Exact per-direction solution e_k = q_k(lam mu_k n_k - (1 - lam) delta_k) | same, any lr, any beta | PROVED | holds | generalized per-coordinate identity [F] `F4_coordinate` (eigendecomposition taken as input) | `t4_check.py`, `model2_check.py` (4) | PARTLY |
| T4 Thm 1 | Exact amount curve E[F \| mu] for any lr and beta | same, constant lam | PROVED | holds | not formalized (used as definition `F5obj` in [F]) | `t4_check.py` | PARTLY |
| T4 T2(i) | Old error = complement + span parts | same | PROVED; "cannot reduce" PROVED UNDER ASSUMPTION EQ | holds; EQ can never hold exactly | not formalized | `t4_check.py` | NEW |
| T4 T2(ii) | Noise floors sigma^2 p/(2(m-p-1)), sigma^2 m/(2(p-m-1)) | EQ | PROVED UNDER ASSUMPTION EQ | holds | not formalized | `t4_check.py` | NEW |
| T4 T2(iii) | Lower bound on flat level, upper bound on replay gain | EQ | bounds PROVED UNDER ASSUMPTION EQ; "flat level falls with m" overclaimed | repaired | not formalized | `t4_check.py` | NEW |
| T4 T3 | Marginal value formula; threshold bracket [lam*(mu_max), lam*(mu_min+)] | EQ | formula and bracket PROVED UNDER ASSUMPTION EQ; decline holds only for lam <= about 0.9 | repaired: fails near lam = 1 for m < p (kappa0 = 120, m = 10, w = 0.8: optimum ~0.99) | not formalized | `t4_check.py` | NEW (bracket) |
| T4 T3 uniqueness | Minimizer is unique | EQ | FAILED (mu = (400, 1.019467e-4), w = 0.5: two minimizers) | counterexample (review/T4-REVIEW.md) | — | review/t4_attack.py | — |
| T4 T4(a) | m -> inf gives A* = w | EQ | PROVED UNDER ASSUMPTION EQ | holds | not formalized | `t4_check.py` | NEW |
| T4 T4(b) | m < p: A* <~ w m/((1-w) p) w.p. >= 1 - 2exp(-t^2/2) | EQ + cited Gaussian bound | bracket PROVED UNDER ASSUMPTION EQ; slope claim has a gap | repaired: slope drops 1/lam^2 (p = 400, m = 10: 5.75 h0 d, not 0.25) | not formalized | `t4_check.py` | NEW |
| T4 T4(c) rise | A*(m) rises with m for m < p | EQ | CONJECTURE WITH NUMERICAL SUPPORT | holds as conjecture | not formalized | `t4_check.py` | — |
| T4 T4(c) from above | A*(m) returns to w from above for m > p | EQ | FAILED (p = 100, w = 0.8, sigma^2/(h0 d) = 300: approaches from below) | counterexample | — | review/t4_attack.py | — |
| T4 P5 | Without EQ, kappa0 = 6: replacement replay freezes the new task, optimum near 1 | finite kappa | NUMERICAL | holds | not formalized | `t4_check.py` | — |
| F1 | Equilibrium level law, any Hessians: newest loss 1/2 sum xi_j^2 phi(L; r_j)^2, phi = L r/(1 - L + L r), r_j generalized eigenvalues | beta in [0,1) | PROVED | holds (pillars/F/REVIEW.md) | [F] `F1_fixed_point`, `F1_hb_fixed`, `F1_equilibrium`, `F1_deviation` (diagonal form only) | `pillars/F/checks/f_check.py` | PARTLY: classical Pareto solution; new as replay-level law with cliff r < 1 |
| F1(a)-(e) | r = 1 linear; convex iff r < 1 (cliff), concave iff r > 1; r = 0 starvation; non-commuting adds nothing at equilibrium | same | PROVED | holds | [F] `F1a_linear`, `F1b_convexOn`, `F1b_concaveOn`, `F1b_not_convexOn`, `F1b_not_concaveOn`, `F1c_phi_one`, `F1c_phi_le`, `F1c_ratio`, `F1d_phi_zero`, `F1d_not_driven`; (e) not formalized (generalized eigendecomposition) | `f_check.py` | PARTLY |
| F1(f) | dL_old/dL_new = -(1 - L)/L in every direction (r-free) | same | PROVED (relabelled; r-specific reading false) | repaired | [F] `F1f_tradeoff`, `F1f_rate_eq` | `pillars/F/checks/f_repair.py` (R1) | KNOWN (Pareto stationarity) |
| F2 | Newest loss exact in late block's level q and length; HB prefix enters only through the q-block propagator | GD commuting; (b) any beta | PROVED | holds | [F] `F2a_two_block`, `F2a_newest_loss`, `yGD_block`, `yGD_block_flat`, `F2b_propagator` | `f_check.py` | elementary |
| F3 | No S2b sign in commuting GD quadratics: y_R coordinatewise nondecreasing in the schedule | eta_t max(h_o, h_n) <= 1, y_0 in [0,1] | PROVED (each hypothesis needed) | holds | [F] `F3_monotone`, `F3_losses`, `F3_zero_prefix`, `F3_combination`, `F3_needs_y0`, `F3_needs_step` | `f_check.py` | NEW (not found) |
| F3-HB | Commuting heavy ball: largest wrong-sign effect 3.8e-6 for one tail/prefix pair; wider hunt +1.2e-2 | beta = 0.9 harness | NUMERICAL | repaired: scope narrowed | not formalized | `f_check.py`, `f_repair.py` (R4) | — |
| S2b-NC | Non-commuting fixed-Hessian quadratics can produce the S2b sign (0.1334 vs 0.0885) | 2D, harness | NUMERICAL (explicit counterexample) | added after review | not formalized | `f_repair.py` (R3) | no novelty claimed |
| F4 | Finite buffer, any time-varying schedule, no EQ: E[L_new \| mu], E[L_old \| mu] in commuting responses Y_k, Psi_k | T4 model | PROVED | holds | [F] `F4_coordinate`, `F4_old_coordinate`, `F4_psi_zero`, `F4_losses`, `F4_expectation` (moments as hypotheses), `F5_Y_const`, `F5_Psi_const` | `f_check.py` | PARTLY: routine extension of T4 Thm 1 |
| F4-num | Newest contrast buffer-independent only when m >> p | p = 100 | NUMERICAL | repaired: sigma^2/(h0 d) = 0 row stated | not formalized | `pillars/F/checks/f_buffer.py` | — |
| F5 | Non-EQ: complement summand (rho(h0(1 - lam)) - w)^2; sufficient condition for minimizers in (lam_1, 1]; newest price >= (h0 d/2)(p - r) w^2 | constant lam; w < 1 (Lean) | PROVED | holds | [F] `F5a_complement_old`, `F5b_term`, `F5b_bound`, `F5c_minimizer`, `F5c_simplified`, `F5c_exists_lamc`, `F5d_complement_new`, `F5d_newest_price` | `f_check.py` | PARTLY: new to the package, standard technique |
| F6 | No commuting quadratic with all r_j >= 1, start in [0,1], linear accuracy map fits the newest data: t* = 3.28 (2%), 3.21 (10%); without lam = 1 arm 1.82 / 2.03 per buffer (joint 2.33) | (C), (Lin), grid, borrowed tolerances | COMPUTER-ASSISTED, floating point; continuum CONJECTURE WITH NUMERICAL SUPPORT | repaired: per-buffer values (R5) | not formalized (floating-point LP) | `pillars/F/checks/f_lp.py` | PARTLY: method generic, application not found |
| F6' | r < 1 class fits: t* = 0.76 (2%), 0.91 (10%); needs r < 1 atoms at kappa_n >= 30 | up to 21 constants on 22 points | NUMERICAL (existence) | holds | not formalized | `f_lp.py` | — |
| F7 | Proposal-A predictions over the fitting class (e.g. T0Q80 - T2Q80 in [+0.09, +0.86]) | commuting class, transfer five-domain -> Rot-5 | NUMERICAL | holds | not formalized | `f_lp.py` | — |
| F(3) | Momentum transient contained in the linear response; size <= 0.26 pp | — | PROVED (containment) + NUMERICAL (size) | holds | not formalized | `f_lp.py` | — |
| Diagnosis | Miss (1) at 2% is old-side (S1); miss (2) at 10% is a buffer-independent newest-task loss (S2) about 4.5x M's (10x for lam = 1); S2 mechanism a hypothesis (S2a level vs S2b onset) | span rows, post hoc | measured / computed / HYPOTHESIS (DIAGNOSIS-span.md) | not reviewed separately; feeds pillar F and REGISTRATION-AUDIT item 7 | — | `checks/diag_data.py`, `checks/diag_model.py` | — |

## 11. FAILED and withdrawn results (all must be reported)

| result | what failed | counterexample / pointer |
|---|---|---|
| T1 Prop A as first worded | condition on the smaller curvature | eta = 1, R = 20, h = 0.5, h' = 1.5 (review/T1-REVIEW.md) |
| T1 Prop A, beta = 0.9 | positivity/TP2 outside the overdamped regime | negative lobes, e.g. CIFAR kappa = 1000: 6.9e-2 of positive mass (T1.md) |
| T1 Thm 1(e) | closeness for kappa >= R | CIFAR kappa = 600: 133 sign changes (review/T1-REVIEW.md); FALSE for kappa > R (C3(e)) |
| T2.4(c) | ceil(B) > N criterion | beta = 0.9, constant lr, kappa = 10, y0 = -3, w = 0.99, N = 272, B = 272.5 (review/T2-REVIEW.md) |
| T2.4(b) | formula for eta h >= (1 + sqrt beta)^2 | gap, repaired by C7(a) |
| T2.5 | one interior peak | cosine, beta = 0.9, kappa <= 0.04: strictly decreasing (review/T2-REVIEW.md) |
| T2 as asked | optimal schedule non-decreasing | T2.3/T2.3' counterexamples (T2.md sec. 5) |
| T3-D1 as first written | "iff" and codimension | vacuous when target reachable; R = 200, kappa = 300, B = 10 single vertex (review/t3_attack.py) |
| T3-C2 | "exactly when" | bound 10x loose: 0.81 vs 0.071 E(0) (T3.md) |
| T3-F | ramp near-optimal | kappa = 1000, w = 1/2, B = R/2: loses 28% (MNIST) / 23% (CIFAR) of E(0) (T3.md) |
| T4 EQ | EQ exact | rho is a polynomial with rho(0) = 1 (review/T4-REVIEW.md) |
| T4 T3 decline | curve declines past threshold | fails near lam = 1 for m < p: kappa0 = 120, m = 10, w = 0.8, optimum ~0.99 |
| T4 uniqueness | unique minimizer | mu = (400, 1.019467e-4), w = 0.5, sigma = 0 |
| T4 T4(c) | returns to w from above | p = 100, w = 0.8, sigma^2/(h0 d) = 300 |
| T4 T4(b) slope | O(m/p) slope | drops 1/lam^2: p = 400, m = 10 gives 5.75 h0 d, not 0.25 |
| T4 T2(iii) | flat level falls with m | only the lower bound falls |
| T5 (O) | noisy-loss controllers a subset | controller seeing current batch noise beats N by up to 19.5x (review/T5-REVIEW.md) |
| T5 Lemma B novelty | "probably new" | Jensen/Madansky bound (Birge-Louveaux) |
| T5 size | "N small" without few-directions | spectrum-free bound: largest gap only 2.7x |
| T6 6.3(e) | uniqueness for all psi | two local maxima at kappa_lam = 9.4, psi = -45 and kappa_lam = 8.25, psi = -31.2 |
| T6 6.3(e) conjecture | unique for psi > -34 | non-uniqueness up to psi ≈ -30.24 (review/T6-REVIEW.md) |
| T6 6.1(d) "no hump" | several directions | D changes sign at R = 30 (T6.md repair table) |
| T6 6.1(b) "channels" | separable effects | terms 30-330 x max\|D\|, cancel (review) |
| T6 6.3(c) at endpoints | strictly between | fails at lam_0 = 0, 1 |
| T6 6.4(e) with momentum | substitutes | step-level complements 36/150 (beta = 0.5), 81/150 (beta = 0.9) |
| T6 6.5(a) | single crossing with different Hessians | helps, then hurts, then helps (T6.md) |
| C1/C2 at beta = 0, X = 1 | positivity | beta = 0, h = 1, eta = (0.5, 1, 0.3): G = (0, 0.7, 0.3) (pillars/C/REVIEW.md) |
| C3(e)(ii) | "iff some a_t > 1" | MNIST kappa = 1200.001 |
| C3(e) boundedness | bounded for x_t < 2(1 + beta), varying lr | x alternating 0.010, 3.790: spectral radius 5.22, \|P_{-1}\| = 6.5e71 |
| C4(d) | L >= 1 for every beta > 0 | beta = 0.1, x = 0.4: G(R-2) = 0.70 G(R-1) |
| C6(B'_delta) | without eps_P < 1 | eta = (3.5, 3.5, 0.002), h = (1, 7e-4), lam0 = 0.95, w = 0.5: dD(2)/dlam0 = -0.0042 |
| C7(b) | inequality budget | G = (-0.5, 0.2, 1, 0.4, -0.3), B = 4.5 |
| C8 at beta = 0 | strict increase on [0, s_p] | R = 4, x = (1/5, 1/10, 1/9, 1/20): G = (4/125, 2/25, 2/25, 1/5) (lean/README-pillarC.md) |
| D1(e) remainder | 1.5 eps t^2 bound | fails for t0 below about 1 (pillars/D/REVIEW.md); repaired bound fails at eps = 0.5 |
| D2(c) signed form | beta < 0 | review case (pillars/D/THM.md sec. 8) |
| D2(d) | beta < 0 | beta = -0.3, R = 3, eta = (1, 1, 7/20), h = 8/5 ([D] `D2d_fails_neg`) |
| D4(b) first version | u* < 0 for small kappa | kappa <= 1 - eps (linear), kappa <= p (polynomial) |
| D-data | early windows of base-0.1 curve | windows 2, 3 CI-resolved above 0; every nonnegative spectrum predicts about 0 |
| E1(c) Model M form | B_k < 0 | B_11 = -0.00914, L_11 = -6.4e-6, dF_11 = +1.9e-6 |
| E1(d) chain | max-g bound without unimodality | \|W_bad\| = 0.0359 > 0.0307 |
| E2-X | equal or ordered starts dropped | y_0 increasing in h (c = (75.3, 61.6, 2.03)); returning stream s = 0, 2, 1.2 |
| E3 | single crossing with a ramp base | w = 2/3 (hurts, helps, hurts); band (0.591, 0.740] MNIST, (0.586, 0.697] CIFAR |
| E3 side claim | nonincreasing bases safe at beta = 0.9 | reversed ramp fails for w in about [0.2335, 0.2500] (MNIST, equal c) |
| E4(c) | summed response single-crosses | 6/200 returning-collinear, 19/200 random-optima streams |
| E5-F | single crossing at beta = 0.9 outside overdamped regime | MNIST 2/300 (kappa 1-146), 38/300 (1-1000); CIFAR 55/300, 126/300 |
| F1(f) reading | r < 1 trades worse | r(1 - phi)/phi = (1 - L)/L for every r (pillars/F/REVIEW.md) |
| F sec. 3 narrative | lr mass 0.50, exponents 4-15 | 0.188 at split 0.5; exponents 0.76-4.6 |
| "No quadratic produces S2b" | commuting-only | S2b-NC: newest loss 0.1334 vs 0.0885 |
| F6 summary | 2.33 beside per-buffer numbers | per buffer 1.82 / 2.03 |
| H2 y-unit form | bulk off optimum | error 1.14e-2 (pillars/H/REVIEW.md) |
| H3 "only tracking separates" | label noise | +3.02e-3 label part in the reviewer's instance |
| H4 "only when new-biased" | label noise | threshold shifts by (sigma_o^2 - sigma_n^2)/(4c) |
| H7 "noise rewards late replay" | sign | new-specific block -0.313 |
| H Reading 4 | rho > 1.1 contradicts M + noise | rho = 9.69, 1.46, 1.78 (h_repair.py R5) |
| H E2-4 old table | crossings | were poles of rho (R7); withdrawn |
| T1 data scope | window signs = derivative signs | w = 0.31001: `--------+++-` although D < 0 everywhere |
| Data disagreements | hump width (one kappa), T2 lr-schedule size ordering, span arms (4/8 at 2%, 2/8 at 10%), data-share ramp buffer dependence | REPORT.md sec. 6 |

## 12. Registered predictions and experiments

| item | where | content | status |
|---|---|---|---|
| CIFAR-100 response curve | `PREDICTION.md`, commit b9d3daf97958defbf7e467830488ab8f96219621 (2026-11-18 11:39:00 -0800) | peak window 9 (band 7-9); windows 1-5 near zero or negative; window 10 <= half the peak; failure criteria fixed; one constant kappa_M in [50, 146] (12 points, argmax only) | REGISTERED; outcome not seen by this track |
| Note 1 on it | `PREDICTION-NOTE-1.md` (commit fa4623f) | prediction unchanged; under-learned CIFAR directions would move the peak earlier (cube root): risk window 7-8; qualitative expectation that the ramp's newest-task accuracy is below Smart's | note, not a registration |
| E1 moment equivalence | `REGISTRATION-equivalence.md`, commit 60014db19dd53f12867c4ab122cb0ca532266755 (2026-11-18 14:13:34 -0800) | H-mom: accuracy depends on the schedule only through kernel moments on kappa in [12, 260]; rivals R0-R5; 9 arms x 2 cells x 20 seeds = 360 runs | REGISTERED; audited (review/REGISTRATION-AUDIT.md, REGISTRATION-AUDIT-2.md) |
| E2 large batch | same | rho = Delta_L/Delta_S; (A) persistence: rho in [0.89, 1.10] for curvature factor f in [1, 4]; (B) noise: rho = 1/8 (replay part <= 1/8); 80 runs | REGISTERED |
| Note on E2 | `REGISTRATION-NOTE-1.md` (commit 83cc764) | after pillar H: pure A gives rho = 1, pure B rho -> 1/8; no bulk gives rho >= 0.998; rho near 0.5 needs a large low-curvature bulk; ABOVE BAND does not refute M + noise | note, registration unchanged |
| T6 P1 | `T6.md` | directional: peak same or later at base 0.5 on CIFAR class-IL if h_o/h_n >= about 5 and kappa_lam 30-100 | model prediction, not registered |
| F7 | `pillars/F/THM.md` sec. 8 | ranges for proposal A arms (commuting class) | model prediction, not registered |
| Diagnosis recommendation | `DIAGNOSIS-span.md` sec. 4 | add newest/old/forgetting/peak to E1 contrasts; mm_up sits in the S2a regime | recommendation, not an amendment |

---

## Label counts

Rows of sections 1-10 (175), classified by the first label in the row:

| label | rows |
|---|---|
| PROVED | 112 |
| PROVED UNDER ASSUMPTION | 19 (incl. E5-K) |
| CONJECTURE WITH NUMERICAL SUPPORT | 12 (E5-K relabeled, Consistency fix (integration, 2026-11-18)) |
| FAILED / FALSE as stated | 6 (T2.4(c), T2.5, T2 as asked, T3-F, T4 uniqueness, T4(c) from above) |
| other (definitions, NUMERICAL, COMPUTER-ASSISTED F6, PROVED BY EXPLICIT EXAMPLE H5(b), CONSISTENT, EXAMPLES, predictions, gap T2.4(b), diagnosis) | 26 |

Mixed rows also carry a second label: FAILED or FALSE parts in T1 Prop A, D1(e) remainder, T6 6.4(e),
6.5(d), F1(f), T5 size, D-data; CONJECTURE parts in T2.5 and F6. Section 11 lists 57 failed, false or
withdrawn items, including statements repaired after review.

---

## Paper core

Chosen only among PROVED / PROVED UNDER ASSUMPTION rows whose literature delta is NEW or PARTLY.

| # | result | label | Lean |
|---|---|---|---|
| 1 | **Peak law under cosine** (T1 Cor 1(b); floor: D1(a)-(c)): t(1+t^2) = kappa/pi, cube-root lateness; with a floor the critical-point equation, the threshold P(eps) and the rise-fall-rise trichotomy | PROVED (beta = 0, continuum) | FULL on the continuum kernel: `Core1` ([D] `D1a`; [Peak] `T1_cor1b`, `T1_cor1b_crit`, `T1_peak_small`, `T1_peak_large`, `D1b`, `D1b_asymptotic_O`, `D1c_hump`, `D1c_mono`); D1(b)-(c) need eps > 0; Cor 1(a) limit not formalized |
| 2 | **Spectral peak and width laws** (D3(b), D3(d), D3(f), D4(a)): e' + kappa_eff e^2 = 0; unimodality for power-law spectra; Var log Z = pi^2/6 + Var log kappa; general schedule peak condition | PROVED (beta = 0, continuum, mu >= 0) | FULL: `Core2` ([SM] `D3b_measure` any finite measure, `D3d` power law in full; [SC] `logExp_moments` (−γ, π²/6), `D3f_untruncated`, `D3f_logUniform`, `D4a_unimodal_iff_pw` kinked schedules); D3(f) conditional law and Kepler quantiles not formalized (outside the core statement) |
| 3 | **Back-loading criterion and late-but-not-last** (T2.1/D0, T2.3, T2.3', C7(b)): kernel rises iff 1/eta_{s+1} - 1/eta_s <= h; small budgets put zero replay on the last step under decay or momentum; corrected non-decreasing criterion floor(B) > N or N = 0 | PROVED (C7(b): equality budget) | FULL: `Core3` ([D] `D0_rise_iff`, `D0_unimodal_iff`; [C] `C7_b`; [T23] `T23`, `T23_any_opt`) |
| 4 | **Single sign crossing** (T1 Props A, B, B'; E2-L, E2, E2-R; E1(d) for finite +delta windows): hurts then helps, never the reverse, under ordered starts and nonincreasing base; crossing moves later with base; size and location of the finite-window flip set | PROVED UNDER ASSUMPTION (T1 B, B': beta = 0, eta h < 1, constant base, y_0 = 1) / PROVED (E-rows, beta = 0) | [R] `propA`, `propB_abstract`; [E] `E2L`, `E2`, `E2R`, `E1d_size`, `E1d_location`; [C] `C2_B'_deriv` |
| 5 | **Momentum kernel: overdamped positivity and TP2 for any lr** (C0, C1, C2): persistence is a reversed Polyak heavy ball; Props A, B, B', C hold for heavy ball under (OD) | PROVED; PROVED UNDER ASSUMPTION (OD) | [C] `C0_a`, `C0_volterra`, `C1_a`-`C1_d`, `C2_A`, `C2_B`, `C2_B'_pos`, `C2_C` |
| 6 | **Effective-lr factorization and terminal layer** (C3(a)-(c), C3(e)(i), C4(a)-(d)): exact G/G_eff with two-sided bounds; last-step factor 1 - beta; delivered fraction 1 - beta^{R-s}; strict terminal decrease iff h eta_{R-1} < beta at the last step | PROVED (with (OD-tail), (D) where stated) | [C] `C3_a`, `C3_b`, `C3_c_lower`, `C3_e_i`, `C4_a`-`C4_d`, `C4_d_exact` |
| 7 | **Unimodality of the momentum kernel** (C8) under schedule-only (SC) | PROVED UNDER ASSUMPTION (SC) | [C] `C8` (0 < beta < 1 only) |
| 8 | **Cumulative-replay near-equivalence** (T3-B, with T3-C2): equal-budget schedules with close cumulative curves (relative to kernel width) have nearly equal F; ramp gap set by 0.2 + 0.6 ubar_i vs a*_i | PROVED (C2 as an "if" bound) | B FULL, C2 SPECIAL CASE (mass identity as hypothesis): `Core8` ([T3B] `B1_abel`, `B1_le_TV`, `B2`, `B3`, `corollary_ramp`, `corollary_gap_ramp`, `C2_if`) |
| 9 | **Limits of feedback under noise** (T5 Lemma 0, T5-2, T5-6): with box and budget, the gain of any causal replay controller over the best fixed schedule is <= N, an explicit kernel sum (unknown parameters add I, T5-4, whose ingredients are KNOWN) | PROVED (application of standard LQ/stochastic-programming tools: PARTLY) | SPECIAL CASE (finite probability tree): `Core9` ([G] lemmas; [T23] `T52_a`, `T52_b`, `T52_a_M`); T5-2(c) not formalized |
| 10 | **Different Hessians: exact kernel and peak shift** (T6 6.1(a)-(c), 6.2, 6.3(b)-(d)): target + cross + curvature identity with retention objective, non-commuting, momentum; remainder bound; harmonic peak law 1/Q, sandwich, monotone in base with sign(h_o - h_n) | PROVED (6.3 at beta = 0, no floor, constant base, y_0 = 1) | [AB] `Dker_split`, `Dker_comm`, `remainder_bound`, `remainder_bound_beta0`; [Peak] `T63b_harmonic`, `T63b_unique`, `T63c`, `T63d_base_first`, `T63d_base` (continuum kernel): `Core10`; 6.3(a) limit not formalized |
| 11 | **Complements and the failure of single crossing with different Hessians** (T6 6.4(a), 6.4(c), 6.5(b),(c); failure 6.5(a)) | PROVED / PROVED UNDER ASSUMPTION (O) | [AB] `cross_exact`, `complement_criterion`, `propB_O`, `prop65c` |
| 12 | **Noise as a polynomial in 1/b and its Jensen symmetry** (H1(c), H3, H4, H6): E F = F_det + sum_k V_k b^{-k}, V_k >= 0; under a shared Hessian the lam(1-lam) noise is reversal-symmetric (not a late-placement effect); noise selects among T3's equivalent optima | PROVED (H3 at leading order; tracking part no claim) | [H] `H1c`, `Vk_nonneg`, `mixcross_half_sub`, `mix_reverse`, `cross_reverse`, `H4_identity`, `H4_threshold`; [S] `H6` (abstract): `Core12` |

Lean index: `lean/Core.lean` aliases every theorem above under `Core1`...`Core12` (114 entries, one build, axiom report in
`lean/lean-output-Core.txt`); coverage labels per result in `lean/README-Core.md`. Module tags: [T3B] GapT3B, [T23] GapT23T5,
[Peak] GapPeak, [S] GapSpectralH6, [SM] GapSpectralMeasure, [SC] GapSpectralConst. Paper fixes found while formalizing: D1(b)-(c) need eps > 0; T2.3's last sentence needs c > 0.

**Novelty review (2026-11-19, `lit/novelty-core.md`).** A 25-agent per-sub-claim search with adversarial prior-art
hunters revised several literature deltas. Downgraded to KNOWN: D3(f) (frailty/AFT variance), H6 (selection by
vanishing perturbation, Gamma-development), T6 6.4(a) (trajectory Hessian, Roulet et al. Lemma 7), T5-6(a) in
substance (minimum-variance feedback invariance). Downgraded to PARTLY on the classical side: D3(d) monotonicity of
chi (Efron's theorem gives non-decreasing; strict increase on truncated support stays ours), C0-C2 (the reversed
momentum persistence recursion is a Favard three-term recurrence, so persistence factors are orthogonal polynomials
in h). Substantive NEW results: cube-root peak law and floor threshold P(eps) ~ eps^{-3/2} (#1); harmonic peak law
and sign(h_o - h_n) shift (#10); momentum last-two-steps exclusion, terminal certificate, C8 (#3, #6, #7);
complementarity criterion and the mechanism of failed crossing (#11); mixture-noise reversal symmetry H3 (#12);
ramp gap certificate (#8); spectrum-free feedback ceiling (#9). Rows 2, 9 and 12 should be presented as
applications of classical tools with the citations in lit/novelty-core.md Sec. 4.

Secondary candidates (PROVED, NEW, narrower): F3 (no S2b sign in commuting GD quadratics; [F] `F3_monotone`),
E4(a) (exact stream single crossing, PROVED UNDER ASSUMPTION; [E] `E4a`), T2.2 under (C*).

## Must cite

See also `lit/novelty-core.md` Sec. 4 (additions from the 2026-11-19 review, with verified locations).

- Bergsma, Dey, Hestness, arXiv:2509.25380 (ICLR 2026): App. J.3 Eqs. 14-16 for the beta = 0 kernel
  (curvature form, time-varying h_t); Sec. 4 / Eq. 3 for using it in data placement; App. E.3 for the
  beta_1 placement shift; late-but-not-last placement empirically.
- Bergsma et al., arXiv:2502.15938 (ICLR 2025): Sec. 3.1 Eq. 5, time-varying EMA weight.
- Hara, Nitanda, Maehara 2019: SGD-influence, Eq. 2 and Thm 5 (scalar kernel).
- Franceschi et al. 2017: residual x kernel hypergradient.
- Wen, Luo, Yan, Chen, Lyu, arXiv:2610.29348: curvature-changing marginal value (Eq. 10/20), KKT with
  interior arcs (Eqs. 11, 21-22), Thms I.1-I.3, 3.2/N.1, variance weight (App. J.1 Eq. 8), the noise
  mechanism of late placement (one sign of H7).
- Zhu et al., arXiv:2605.25698: bang-bang threshold under a data budget (Thm 4.1); degenerate optima.
- Mori, Sarao Mannelli, Mignacco, arXiv:2409.18061: focus-then-revision; PMP/costate for replay.
- Karlin, *Total Positivity* (1968): variation diminishing (E0(a)); MLR implies FOSD (E0(b)).
- Birge and Louveaux: stagewise Jensen/Madansky bound (T5 Lemma B); Bertsekas Vol. I Sec. 4.1 (T5-1);
  Brown, Smith, Sun 2010 (T5-3); Raiffa and Schlaifer 1961 (I as EVPI).
- Polyak; Goh 2017 (2x2 heavy-ball matrix, critical damping (1 - sqrt beta)^2, constant-lr positivity).
- Li et al. 2025 (FSL forgetting kernel), Wang and Aitchison 2025 (EMA view), Tissue et al. 2024 and
  Luo et al. 2025 (schedule enters through few functionals), Banayeeanzade et al. 2025 and Mahdaviyeh
  et al. 2025 (buffer size; non-monotone replay amount), Deng et al. 2025 (sequential rehearsal),
  Blakeney et al. 2024, Llama 3, MiniCPM (late upsampling), Kotha and Liang 2026, Luo et al. 2026
  (arXiv:2511.18903), Dai and Zheng 2026 (as cited by Wen).
- Standard control: feedback equals open loop for deterministic systems (T3-E).

## Must not claim

- The kernel identity (T1 Thm 1(a)-(d)) or "late but not last" as discoveries.
- That the ramp is optimal or near-optimal, in the model or for networks (T3-F FAILED).
- That an optimal budgeted schedule is non-decreasing (T2 FAILED).
- Single crossing in general: it fails with a ramp base (E3), with unordered starts (E2-X), in summed
  streams (E4(c)), with underdamped momentum (E5-F) and with different Hessians (T6 6.5(a)).
- Feedback equals open loop, T5-1, T5-3, T5-4 or Lemma B as new results.
- The T4 threshold results as exact (EQ cannot hold), uniqueness of A*, or A*(m) returning from above.
- "Noise favours late replay" (H7 has both signs); "rho > 1.1 refutes model M + noise".
- "No quadratic produces the S2b sign" (only commuting GD quadratics, F3); F6 as a theorem (it is
  computer-assisted, floating point, commuting only).
- T6 6.1(b) terms as separable channels; 6.4(e) with momentum; 6.4(e) as strict.
- Conjectures as theorems: T1 Thm 1(e), Cor 1(c), D1(e) remainder, D2(e), D2(f), D4(c), T6 6.3(e')
  threshold, 6.3(f), 6.5(d), T3-F regime, T4(c) rise, T5-5c.
- Data agreement as confirmation: every data comparison is labelled consistent, and several miss
  (hump width with one kappa, base-0.1 early windows, lr-schedule size ordering, span arms, buffer
  dependence of the data-share ramp).
- Anything about neural networks, and anything about the CIFAR outcome, which this track has not seen.

## 13. Inconsistencies found between files

Status after the Consistency fix (integration, 2026-11-18): items 1-10 are fixed in the source files as noted (each fix carries a dated note there); item 1 (T3 vs REPORT figure) was not in scope and is unchanged. No label was upgraded except E5-K (item 4), justified in pillars/E/THM.md.

1. T3.md gives the T3-F CIFAR loss as 23% of E(0); REPORT.md (before this edit) said 24%.
2. T4.md: the summary table marks T4(c) "from above" FAILED, but the body (sec. 2, Theorem 4(c)) still
   states "decreases toward w from above" as a CONJECTURE; T2(iii) body still says "the flat level falls
   as the buffer grows" while the table calls it overclaimed; T3 uniqueness support is "3000/3000" in the
   table and "300 out of 300" in the body. **FIXED** (T4.md body now agrees with the table).
3. pillars/C/THM.md states C8 for beta in [0,1) with strict increase; lean/README-pillarC.md gives a
   beta = 0 counterexample (flat step) and formalizes C8 only for 0 < beta < 1. THM was not updated. **FIXED** (C8 restricted to 0 < beta < 1 in pillars/C/THM.md, row and final table).
4. pillars/E/THM.md labels E5-K a CONJECTURE ("Pillar C's THM.md was not present"); pillar C's C1/C2 now
   prove positivity, TP2 and single crossing for heavy ball under (OD), which covers E5's use of (K+)
   in that regime. The E label is stale. **FIXED** (relabeled PROVED UNDER ASSUMPTION (OD) via C1-C2).
5. T1.md still labels Thm 1(e) a CONJECTURE without pointing to C3, which proves the comparison on the
   overdamped tail and shows FALSE for kappa > R; T2.md's T2.4(b,c) and T2.5 rows likewise do not point
   to C7 and C8. **FIXED** (pointers added in T1.md and T2.md; labels there unchanged).
6. T6.md states 6.4(e) as "always substitutes" (strict in the source); the Lean module proves only
   Cmix >= 0 and notes strict positivity fails when all delta_i = 0 (lean/README-PillarAB_T6.md). **FIXED** (T6.md 6.4(e) restated as weak with the strictness condition).
7. pillars/F/THM.md F5 leaves w < 1 implicit; lean/README-PillarF.md shows `F5c_exists_lamc` is false at
   w = 1. Pillar D's D1(a) leaves kappa > 0 implicit (lean/README-pillarD.md). **FIXED** (w < 1 added to F5; kappa > 0 added to D1(a)).
8. Citations of Bergsma: LITERATURE.md puts the SGD coefficient at 2509.25380 "App. J, Eq. 23";
   lit/wen-2610.29348.md shows Eq. 23 is the AdamW form (App. J.4) and the curvature form is App. J.3
   Eqs. 14-16. lit/lr-kernel.md cites "Bergsma et al. 2025, Sec. 3.1 Eq. (5)", which is in 2502.15938.
   lit/data-placement.md has the mis-citation recorded in the Wen note. **FIXED** (LITERATURE.md, lit/lr-kernel.md corrected; pillars/D/THM.md pointer made specific; other files already cite J.3 Eqs. 14-16).
9. Spectrum fits: `checks/spread_check.py` prints "alpha=0.00 kappa in [11.9, 257.3]" (4 constants,
   RMSE 0.051) and "single kappa~100 ... RMSE=0.074"; pillars/D/THM.md reports the same range as
   "alpha = 1.00 (log-uniform)", a separate log-uniform fit [11.9, 300.0], and single kappa = 69.8 with
   RMSE 0.067. The alpha conventions differ between the two scripts; the files do not say so. **FIXED** (convention note in spread_check.py docstring and pillars/D/THM.md: alpha_D = alpha_code + 1; single-kappa gap due to 61- vs 121-point grid and nearest-point vs fitted kappa).
10. lean/README.md (T1) says Prop B concrete and B' are not formalized; they are covered by PillarE `E2`
    (constant base, y_0 = 1 is a special case, for distinct curvatures) and PillarC `C2_B'_deriv`
    (beta = 0 with X < 1). **FIXED** (lean/README.md updated; names checked by grep).
