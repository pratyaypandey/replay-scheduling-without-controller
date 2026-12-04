"""Pillar D, result D4 (general lr schedules: peak condition (1/e)' = kappa, unimodality iff 1/e convex,
closed forms for linear decay, WSD, step, warmup-cosine, constant, reversed cosine; spectrum version).
Run from theory/:  python3 pillars/D/checks/d4_schedules.py
"""
import numpy as np
from scipy.optimize import brentq
from dlib import (sched, disc_sched, roots_floor, crit_floor, ustar, kernel, peak_interp, chi_powerlaw, m, Check)

C = Check("D4")
rng = np.random.default_rng(20261118)
EPS = .01
U_D = .8


def peak_formula(name, kappa, eps=EPS):
    """continuum beta = 0 global peak location from Theorem D4 (main peak for cosine-type with floor)."""
    if name in ("constant", "reversed_cosine"):
        return 1.0
    if name == "linear":
        e = np.sqrt((1 - eps) / kappa)
        if e >= 1:  # repair: kappa <= (1/e)'(0) = 1 - eps, K nonincreasing, peak at u = 0
            return 0.0
        return 1.0 if e <= eps else 1 - (e - eps) / (1 - eps)
    if name == "wsd_linear":
        if kappa <= (1 - eps) / (1 - U_D):
            return U_D
        e = np.sqrt((1 - eps) / ((1 - U_D) * kappa))
        return 1.0 if e <= eps else U_D + (1 - U_D) * (1 - e) / (1 - eps)
    if name == "step":
        return .5 if kappa < np.log(10) / .025 else (.75 if kappa < np.log(10) / .0025 else 1.0)
    if name == "cosine":
        return roots_floor(kappa, eps)[0] if kappa < crit_floor(eps)[1] else 1.0
    if name == "warmup_cosine":
        w = .1
        kk = (1 - w) * kappa
        return w + (1 - w) * roots_floor(kk, eps)[0] if kk < crit_floor(eps)[1] else 1.0
    raise KeyError(name)


print("D4(a): discrete beta = 0, 0 < h < 1/max_{t>=1} eta_t: kernel unimodal for every such h iff the clipped")
print("       increments clip(d_s, 0, 1/max eta), d_s = 1/eta_{s+1} - 1/eta_s, are nondecreasing (sufficient: 1/eta convex)")


def unimodal(G):
    dG = np.diff(G)
    sg = np.sign(dG[np.abs(dG) > 1e-12 * np.abs(G).max()])
    ch = np.count_nonzero(np.diff(sg))
    return not (ch > 1 or (ch == 1 and sg[0] < 0))


def criterion(eta):
    d = np.diff(1 / eta)
    dp = np.clip(d, 0, 1 / eta[1:].max())
    return bool(np.all(np.diff(dp) >= -1e-9 * (np.abs(dp).max() + 1e-300)))


def witness_hs(eta):
    """h values that the necessity proof uses: between max(d_{s'}, 0) and d_s for violating s < s'."""
    d = np.diff(1 / eta)
    hmax = 1 / eta[1:].max()
    out = []
    run_max = -np.inf
    for sp in range(len(d)):
        if run_max > max(d[sp], 0):
            lo = max(d[sp], 0)
            hi = min(run_max, hmax)
            if hi > lo:
                out.append((lo + hi) / 2)
        run_max = max(run_max, d[sp])
    return out[:50]


fails = 0
named = []
for name in ("cosine", "linear", "wsd_linear", "step", "warmup_cosine", "constant", "reversed_cosine"):
    for eps in (0.0, .01):
        R = 300
        eta = disc_sched(name, R, 1e-12 if (name in ("cosine", "warmup_cosine") and eps == 0) else eps)
        if name == "cosine" and eps == 0:
            eta = eta[:-1]
        named.append((f"{name} floor={eps:g}", eta))
named.append(("reversed step (lr rises by jumps)", disc_sched("step", 300)[::-1].copy()))
for k in range(200):
    R = int(rng.integers(4, 40))
    named.append((f"random {k}", rng.uniform(.05, 1, R) if k % 2 else np.sort(rng.uniform(.05, 1, R))[::-1] ** rng.uniform(.3, 3)))
shown = 0
for label, eta in named:
    crit = criterion(eta)
    hs = list(np.geomspace(1e-6, .999, 200) / eta[1:].max()) + witness_hs(eta)
    nonuni = sum(not unimodal(m.G(eta, h, 0.0)) for h in hs)
    ok = (nonuni == 0) == crit
    fails += not ok
    if not label.startswith("random") or not ok:
        convex = bool(np.all(np.diff(1 / eta, 2) >= -1e-9 * np.abs(1 / eta).max()))
        print(f"  {label:34s}: criterion {str(crit):5s} (1/eta convex {str(convex):5s}); non-unimodal h found {nonuni}")
C("iff statement on 15 named + 200 random schedules", fails == 0, f"{fails} failures")

print("D4(b): continuum peak formulas vs discrete beta = 0 kernel at R = 20000 (global argmax)")
fails = 0
R = 20000
for name in ("linear", "wsd_linear", "step", "cosine", "warmup_cosine", "constant", "reversed_cosine"):
    eta = disc_sched(name, R, EPS)
    row = []
    for kappa in (5., 20., 60., 100., 300., 1000., 5000.):
        G, _ = kernel(eta, kappa, 0.0)
        up = peak_formula(name, kappa)
        if name in ("cosine", "warmup_cosine") and up < 1:
            # global argmax may be the end-point uptick; compare the main (first) local max
            s = np.argmax(np.diff(G) < 0)
            ud = s / (R - 1)
        else:
            ud = np.argmax(G) / (R - 1)
        row.append((kappa, up, ud))
        fails += not abs(up - ud) < 2e-3
    print(f"  {name:16s} " + "  ".join(f"k={k:g}: {a:.4f}/{b:.4f}" for k, a, b in row))
C("formula/discrete agree to 2e-3 in u for 49 (schedule, kappa) pairs", fails == 0, f"{fails} failures")

print("D4(b) repair: small kappa. Linear: peak at u = 0 iff kappa <= 1 - eps; polynomial tail (1-u)^p: u = 0 iff kappa <= p")
fails = 0
R = 20000
eta = disc_sched("linear", R, EPS)
for kappa in (.3, .9, .98, 1.0, 1.2, 2., 5.):
    G, _ = kernel(eta, kappa, 0.0)
    up, ud = peak_formula("linear", kappa), np.argmax(G) / (R - 1)
    e = np.sqrt((1 - EPS) / kappa)
    print(f"  linear kappa={kappa:g}: clipped formula {up:.4f} (unclipped {1 - (e - EPS) / (1 - EPS):+.4f}); discrete argmax {ud:.4f}")
    fails += not abs(up - ud) < 2e-3
s_ = np.arange(R) / (R - 1)
for pp in (1., 2., 3.):
    eta = np.maximum((1 - s_) ** pp, 1e-12)
    for kappa in (.5 * pp, .9 * pp, 1.5 * pp, 5 * pp):
        G, _ = kernel(eta, kappa, 0.0)
        ud = np.argmax(G) / (R - 1)
        up = max(0.0, 1 - (pp / kappa) ** (1 / (pp + 1)))
        print(f"  poly p={pp:g} kappa={kappa:g}: clipped formula {up:.4f} (unclipped {1 - (pp / kappa) ** (1 / (pp + 1)):+.4f}); discrete argmax {ud:.4f}")
        fails += not abs(up - ud) < 2e-3
C("clipped linear / polynomial-tail formulas vs discrete argmax at small kappa (19 cases)", fails == 0, f"{fails} failures")
print("D4(b) repair: global peak of floored cosine / warmup-cosine = u1 if the D1(f) ratio r < 0, else u = 1")
fails = 0
for name, kk_of in (("cosine", lambda k: k), ("warmup_cosine", lambda k: .9 * k)):
    eta = disc_sched(name, R, EPS)
    for kappa in (300., 700., 1000.):
        kk = kk_of(kappa)
        if kk < crit_floor(EPS)[1]:
            u1 = roots_floor(kk, EPS)[0]
            from dlib import e_cos, E_cos
            r = np.log(EPS) - np.log(e_cos(u1, EPS)) + kk * E_cos(u1, EPS)
        else:
            r = np.inf
        up = peak_formula(name, kappa) if r < 0 else 1.0
        G, _ = kernel(eta, kappa, 0.0)
        ud = np.argmax(G) / (R - 1)
        print(f"  {name} kappa={kappa:g} (kappa_eff={kk:g}): r={r:+.3f}; predicted global peak {up:.4f}; discrete global argmax {ud:.4f}")
        fails += not abs(up - ud) < 2e-3
C("global peak with the endpoint comparison (6 cases straddling kappa_x(0.01) = 812)", fails == 0, f"{fails} failures")

print("D4(c): step schedule (1, 1/10, 1/100 at u = 1/2, 3/4): global peak switches at kappa = ln10/0.025 = "
      f"{np.log(10) / .025:.2f} and ln10/0.0025 = {np.log(10) / .0025:.1f}")
eta = disc_sched("step", R)
fails = 0
for kappa in (90., 94., 900., 940.):
    G, _ = kernel(eta, kappa, 0.0)
    print(f"  kappa={kappa:g}: discrete argmax u = {np.argmax(G) / (R - 1):.4f}; formula {peak_formula('step', kappa):.2f}")
    fails += not abs(np.argmax(G) / (R - 1) - peak_formula("step", kappa)) < 1e-3
C("step thresholds", fails == 0)

print("D4(d): heavy ball beta = 0.9 on the same schedules: peak (main hump) minus beta=0 effective-lr peak, in steps")
fails = 0
for name in ("linear", "wsd_linear", "cosine", "warmup_cosine"):
    out = []
    for R_ in (1200, 4800):
        eta = disc_sched(name, R_, EPS)
        for kappa in (20., 100., 300.):
            Gb, _ = kernel(eta, kappa, .9)
            G0 = m.G(eta / .1, kappa * .1 / R_, 0.0)
            if name in ("cosine", "warmup_cosine"):
                cut = np.argmax(np.diff(G0) < 0) + R_ // 20
                Gb, G0 = Gb[:cut], G0[:cut]
            out.append((R_, kappa, peak_interp(Gb) - peak_interp(G0)))
    print(f"  {name:14s} " + "  ".join(f"R={a},k={b:g}: {c:+.2f}" for a, b, c in out))
    fails += not all(abs(c + 9) < (2.1 if a == 1200 else 1.1) for a, b, c in out)
print("  (all kappa here exceed (1-eps)/(1-u_d) = 4.95, so the WSD peak is in the decay, not at the kink)")
C("lag = beta/(1-beta) = 9 steps within 2.1 steps at R=1200 and 1.1 at R=4800", fails == 0)

print("D4(e): spectrum on polynomial-tail schedules: Lambda = (1/e)' E = p/(p+1) is constant for e = (1-u)^p, so the")
print("       mixture peak solves chi(E(u)) = p/(p+1); log-uniform [k1, k2] with k1 E << 1: a/(e^a - 1) = 1/(p+1), a = k2 E")
fails = 0
for p in (1., 2., 3.):
    a_p = brentq(lambda a: a / np.expm1(a) - 1 / (p + 1), 1e-6, 50)
    for k1, k2 in ((1e-3, 200.), (12., 257.)):
        ee = lambda u: (1 - u) ** p
        EE = lambda u: (1 - u) ** (p + 1) / (p + 1)
        uu = np.linspace(0, 1, 2000001)[1:-1]
        from dlib import phi_powerlaw
        Kb = ee(uu) * phi_powerlaw(EE(uu), k1, k2, 1.)
        ug = uu[np.argmax(Kb)]
        z = brentq(lambda z: chi_powerlaw(z, k1, k2, 1.) - p / (p + 1), 1e-9, 10)
        u_law = 1 - ((p + 1) * z) ** (1 / (p + 1))
        u_small = 1 - ((p + 1) * a_p / k2) ** (1 / (p + 1))
        fails += not abs(ug - u_law) < 2e-6
        print(f"  p={p:g}, [{k1:g},{k2:g}]: grid argmax {ug:.5f}; law chi = p/(p+1): {u_law:.5f}; "
              f"k1->0 closed form (a_p = {a_p:.4f}): {u_small:.5f}; single kappa = k2: {1 - (p / k2) ** (1 / (p + 1)):.5f}")
C("spectral peak law on polynomial-tail schedules", fails == 0)
raise SystemExit(C.done())
