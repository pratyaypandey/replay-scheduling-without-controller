"""Pillar F, repair checks after the adversarial review (REVIEW.md). Seed 20261118.
Run from theory/: python3 pillars/F/checks/f_repair.py      (about 1-2 min)

R1  Cor. F1(f): r(1 - phi)/phi == (1 - L)/L for every r (the ratio carries no r).
R2  Section 3: post-split lr-mass fractions of the harness cosine and the exact equilibration exponents.
R3  Non-commuting fixed-Hessian quadratics at the harness setting (HB 0.9, cosine, R = 1200, theta_0 = a):
    T0Q80 vs T2Q80 newest loss. A concrete counterexample to "no quadratic gives the S2b sign", its frequency,
    the commuting control (angle 0), and the GD analogue under the step condition.
R4  F3-HB scope: a wider commuting heavy-ball hunt (tail level q, tail length, prefix level p), stable atoms only.
R5  F6 per-buffer robustness (drop the lam = 1 arm; late arms + windows only), next to the joint values.
R6  F4-num: the quoted m-sequence is at sigma^2/(h0 d) = 0.
Ends with REPAIR CHECKS PASS or a list of failures.
"""
import numpy as np
import f_lib as F

rng = np.random.default_rng(20261118)
FAILS = []


def check(name, ok, msg=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name} {msg}")
    if not ok:
        FAILS.append(name)


def phi(L, r):
    return L * r / (1 - L + L * r)


R, BETA, ETA = F.R, F.BETA, F.ETA
T0 = np.r_[np.zeros(R // 2), np.full(R // 2, .8)]
T2 = np.r_[np.full(R // 2, .2), np.full(R // 2, .8)]

# ------------------------------------------------------------------ R1
print("R1. Cor. F1(f): r(1-phi)/phi vs (1-L)/L")
Ls = np.linspace(.01, .99, 99)
worst = 0.
for r in np.r_[np.geomspace(1e-3, 1e3, 61)]:
    worst = max(worst, np.max(np.abs(r * (1 - phi(Ls, r)) / phi(Ls, r) - (1 - Ls) / Ls) / ((1 - Ls) / Ls)))
check("r(1-phi)/phi == (1-L)/L for 61 r in [1e-3, 1e3], 99 L", worst < 1e-10, f"(max rel err {worst:.1e})")

# ------------------------------------------------------------------ R2
print("R2. Section 3: lr mass after the split (harness cosine, model.cosine) and exact exponents")
tot = ETA.sum()
frac = {s: ETA[int(R * s):].sum() / tot for s in (.4, .5)}
for s in (.4, .5):
    print(f"     split {s}: post-split lr-mass fraction {frac[s]:.3f}")
# ramp tails: last 420 updates of ramp_E0.5_a1 (level >= 0.65)
print(f"     last 420 updates (ramp_E0.5_a1 tail >= 0.65): fraction {ETA[-420:].sum() / tot:.3f}")
check("post-split fractions are 0.30 (split 0.4) and 0.19 (split 0.5)", abs(frac[.4] - .30) < .01 and abs(frac[.5] - .19) < .01)
ex = []
for k, r in ((40, .2), (40, .3), (100, .2), (100, .3)):
    hn = F.kappa_to_h(k)
    for s in (.4, .5):
        e = r * hn * ETA[int(R * s):].sum() / (1 - BETA)        # q = 1 rate r h_n, effective lr eta/(1-beta)
        ex.append(e)
        print(f"     kappa_n={k:3d} r={r}: split {s}: exponent r h_n sum eta/(1-beta) = {e:.2f}  (exp(-e) = {np.exp(-e):.2f})")
print(f"     range {min(ex):.2f} - {max(ex):.2f}")
# the late arm's actual level at split 0.5 is 1.0, at split 0.4 E/(0.6); exact residual y_R - phi(q) from a direct run
for k, r in ((40, .2), (100, .3)):
    hn = F.kappa_to_h(k)
    for E, s in ((.5, .5), (.5, .4)):
        lam = F.late(E, s)
        yR = F.sim(lam, hn, r * hn, 1.)[0, 0]
        q = lam[-1]
        print(f"     direct: late_E{E}_s{s} kappa_n={k} r={r}: y_R = {yR:.3f}, phi(q={q:.3f}) = {phi(q, r):.3f}")

# ------------------------------------------------------------------ R3
print("R3. Non-commuting fixed-Hessian quadratics, harness HB, T0Q80 vs T2Q80, theta_0 = a")


def hb_batch(Ho, Hn, a, b, lam, beta=BETA, eta=ETA):
    """Ho, Hn (N,d,d); a, b (N,d). Full-gradient mixed heavy ball. Returns newest loss at R."""
    th, v = a.copy(), np.zeros_like(a)
    for t in range(len(lam)):
        g = lam[t] * np.einsum("nij,nj->ni", Ho, th - a) + (1 - lam[t]) * np.einsum("nij,nj->ni", Hn, th - b)
        v = beta * v + g
        th = th - eta[t] * v
    e = th - b
    return .5 * np.einsum("ni,nij,nj->n", e, Hn, e)


def draw(N, commuting=False, scale_gd=False):
    ang = np.zeros(N) if commuting else rng.uniform(0, np.pi, N)
    c, s = np.cos(ang), np.sin(ang)
    Q = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)
    kn = 10 ** rng.uniform(0, 2.7, (N, 2))
    ko = 10 ** rng.uniform(-1, 2.7, (N, 2))
    hn, ho = F.kappa_to_h(kn), F.kappa_to_h(ko)
    Hn = np.einsum("ni,ij->nij", hn, np.eye(2))
    Ho = Q @ np.einsum("ni,ij->nij", ho, np.eye(2)) @ np.swapaxes(Q, 1, 2)
    a, b = rng.standard_normal((N, 2)), rng.standard_normal((N, 2))
    return ang, kn, ko, Ho, Hn, a, b


N = 1500
ang, kn, ko, Ho, Hn, a, b = draw(N)
L0, L2 = hb_batch(Ho, Hn, a, b, T0), hb_batch(Ho, Hn, a, b, T2)
sc = .5 * np.einsum("ni,nij,nj->n", a - b, Hn, a - b)
eff = (L0 - L2) / sc
j = int(np.argmax(eff))
print(f"     {N} random 2D pairs (kappa_n in [1, 500], kappa_o in [0.1, 500], random angle):")
print(f"       share with S2b sign (T0Q80 newest worse) above 1e-3 / 1e-2 / 1e-1 of L_new(a): "
      f"{np.mean(eff > 1e-3):.3f} / {np.mean(eff > 1e-2):.3f} / {np.mean(eff > .1):.3f}")
print(f"       largest: {eff[j]:+.3f} of L_new(a); angle {ang[j]:.3f}, kappa_n {kn[j].round(2)}, kappa_o {ko[j].round(2)},")
print(f"       a {a[j].round(4)}, b {b[j].round(4)}; L_new(T0Q80) {L0[j]:.5f}, L_new(T2Q80) {L2[j]:.5f}, L_new(a) {sc[j]:.5f}")
check("a non-commuting fixed-Hessian quadratic gives the S2b sign at the harness setting (> 0.1 of L_new(a))", eff[j] > .1)
# re-run the worst case alone, as an explicit instance, with a scalar loop (independent of the batch code)
Hoj, Hnj, aj, bj = Ho[j], Hn[j], a[j], b[j]


def hb_one(lam):
    th, v = aj.copy(), np.zeros(2)
    for t in range(R):
        v = BETA * v + lam[t] * Hoj @ (th - aj) + (1 - lam[t]) * Hnj @ (th - bj)
        th = th - ETA[t] * v
    return .5 * (th - bj) @ Hnj @ (th - bj), th


l0, th0 = hb_one(T0)
l2, th2 = hb_one(T2)
check("explicit instance reproduced by a scalar loop", abs(l0 - L0[j]) < 1e-12 and abs(l2 - L2[j]) < 1e-12,
      f"({l0:.6f} vs {l2:.6f})")
stab = max(np.linalg.eigvalsh(Hoj).max(), np.linalg.eigvalsh(Hnj).max()) * ETA[0]
check("instance is inside the heavy-ball stability range (eta_0 h_max < 2(1+beta))", stab < 2 * (1 + BETA), f"(eta_0 h_max = {stab:.3f})")
# same draw with the angle set to 0 (commuting control)
ang0, kn0, ko0, Ho0, Hn0, a0, b0 = draw(N, commuting=True)
e0 = (hb_batch(Ho0, Hn0, a0, b0, T0) - hb_batch(Ho0, Hn0, a0, b0, T2)) / (.5 * np.einsum("ni,nij,nj->n", a0 - b0, Hn0, a0 - b0))
print(f"     commuting control (angle 0, {N} draws): largest S2b-sign effect {e0.max():+.2e}")
check("commuting control stays below 1e-4", e0.max() < 1e-4)
# GD analogue: beta = 0, cosine lr, curvatures scaled so that eta_0 max eig(H_o, H_n) <= 1 (F3's step condition)
_, kn, ko, Ho, Hn, a, b = draw(N)
hmax = np.maximum(np.linalg.eigvalsh(Ho).max(1), np.linalg.eigvalsh(Hn).max(1))
fac = np.minimum(1., 1. / (ETA[0] * hmax))[:, None, None]
Ho, Hn = Ho * fac, Hn * fac
eg = (hb_batch(Ho, Hn, a, b, T0, beta=0.) - hb_batch(Ho, Hn, a, b, T2, beta=0.)) / (.5 * np.einsum("ni,nij,nj->n", a - b, Hn, a - b))
print(f"     GD (beta = 0), step condition eta_t max eig <= 1, theta_0 = a: largest S2b-sign effect {eg.max():+.3f}; "
      f"share above 1e-3 {np.mean(eg > 1e-3):.3f}")
check("non-commuting GD under the step condition also gives the S2b sign", eg.max() > 1e-3)

# ------------------------------------------------------------------ R4
print("R4. F3-HB scope: wider commuting heavy-ball hunt (prefix 0 vs p, then q for the last D updates; stable atoms)")
KAP = np.geomspace(.1, 2e4, 161)
best = (-np.inf, None)
grid_best = -np.inf
for q in (.5, .6, .7, .8, .9, 1.):
    for D in (100, 300, 600, 900):
        for p in (.05, .2, .4):
            A0 = np.r_[np.zeros(R - D), np.full(D, q)]
            Ap = np.r_[np.full(R - D, p), np.full(D, q)]
            for r in (0., .1, .3, 1., 3.):
                ok = np.maximum(KAP, KAP * r) <= 3e4          # eta_0 h <= 2.5 < 2(1 + beta) = 3.8
                hn = F.kappa_to_h(KAP[ok])
                y0_, yp_ = F.sim([A0, Ap], hn, r * hn, 1.)
                dl = y0_ ** 2 - yp_ ** 2
                k = int(np.argmax(dl))
                if q == .8 and D == 600 and p == .2:
                    grid_best = max(grid_best, dl.max())
                if dl[k] > best[0]:
                    best = (dl[k], dict(q=q, D=D, p=p, r=r, kappa=round(float(KAP[ok][k]), 1)))
print(f"     original F3-HB pair (q 0.8, D 600, p 0.2): largest S2b sign {grid_best:+.2e}")
print(f"     wider hunt (q 0.5-1, D 100-900, p 0.05-0.4, r 0-3): largest S2b sign {best[0]:+.2e} at {best[1]}")
check("original F3-HB maximum reproduced (< 1e-5)", grid_best < 1e-5)
check("wider hunt finds a commuting HB S2b sign of order 1e-2", 1e-3 < best[0] < 5e-2)

# ------------------------------------------------------------------ R5
print("R5. F6 robustness per buffer (joint values in brackets come from f_lp.py section 2)")
import f_lp as P  # noqa: E402

for lab, rs, ys in (("M y0=1", [1.], [1.]), ("M y0 in [0,1]", [1.], P.Y01), ("r>=1 y0 in [0,1]", P.RS_HI, P.Y01)):
    K, Rr, Y = P.atoms(rs, ys)
    Ysq = {n: v ** 2 for n, v in P.responses(K, Rr, Y).items()}
    cells = []
    for mem in (P.B2, P.B10, P.BJ):
        A, o, tol, ids = P.design(Ysq, mem)
        k1 = np.array([not i.startswith("late_E0.5_s0.5") for i in ids])
        k3 = np.array([i.startswith("late") or i.startswith("window") for i in ids])
        cells.append(f"{mem[0][0] if len(mem) == 1 else 'joint'}: all {P.solve(A, o, tol)[0]:.2f}, "
                     f"no lam=1 {P.solve(A[k1], o[k1], tol[k1])[0]:.2f}, late+win {P.solve(A[k3], o[k3], tol[k3])[0]:.2f}")
    print(f"     {lab:17s} " + " | ".join(cells))
    if lab == "r>=1 y0 in [0,1]":
        A, o, tol, ids = P.design(Ysq, P.B2)
        k1 = np.array([not i.startswith("late_E0.5_s0.5") for i in ids])
        t2 = P.solve(A[k1], o[k1], tol[k1])[0]
        A, o, tol, ids = P.design(Ysq, P.B10)
        k1 = np.array([not i.startswith("late_E0.5_s0.5") for i in ids])
        t10 = P.solve(A[k1], o[k1], tol[k1])[0]
        check("per-buffer t* without the lam = 1 arm is > 1 (exclusion survives) and below the joint 2.33", 1 < min(t2, t10) and max(t2, t10) < 2.33,
              f"({t2:.2f} / {t10:.2f})")

# ------------------------------------------------------------------ R6
print("R6. F4-num: late_E0.5_s0.5 newest contrast at kappa0 = 120, sigma^2/(h0 d) = 0 vs 5 (12 buffers each)")
import importlib.util, io, contextlib  # noqa: E402

spec = importlib.util.spec_from_file_location("fb", F.HERE + "/f_buffer.py")
fb = importlib.util.module_from_spec(spec)
with contextlib.redirect_stdout(io.StringIO()):
    spec.loader.exec_module(fb)
for c in (0., 5.):
    T = fb.table(120., c, (10, 20, 50, 100))
    print(f"     sigma^2/(h0 d) = {c:g}: " + ", ".join(f"m={m_}: {T[m_][0][3]:.4f}" for m_ in (10, 20, 50, 100)))

print("\n" + ("REPAIR CHECKS PASS" if not FAILS else f"FAILED: {FAILS}"))
