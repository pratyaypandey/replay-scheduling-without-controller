"""Pillar D, results D1 (cosine with floor) and D0 (exact discrete beta = 0 criterion).
Run from theory/:  python3 pillars/D/checks/d1_floor.py
"""
import numpy as np
from scipy.optimize import brentq
from dlib import (e_cos, E_cos, p_cos, g_eps, K_cos, t0, ustar, crit_floor, roots_floor, kernel, m, Check)

C = Check("D1/D0")
rng = np.random.default_rng(20261118)
EPSS = [1e-4, 1e-3, 3e-3, .01, .03, .1, .3, .6]

print("D0: discrete beta = 0: G(s+1) >= G(s) iff 1/eta_{s+1} - 1/eta_s <= h (exact; T2.1)")
bad = 0
for trial in range(200):
    R = int(rng.integers(5, 400))
    name = ["cosine", "step", "warmup_cosine", "reversed_cosine", "constant"][trial % 5]
    eta = m.SCHEDULES[name](R, 1.0, 10 ** rng.uniform(-4, -1))
    h = rng.uniform(0, .999) / eta[1:].max()
    G = m.G(eta, h, 0.0)
    d = 1 / eta[1:] - 1 / eta[:-1]
    inc = G[1:] >= G[:-1] * (1 - 1e-13)
    pred = d <= h
    amb = np.abs(d - h) < 1e-9 * np.abs(d).max()
    bad += np.sum((inc != pred) & ~amb)
C("criterion holds step by step, 200 random (schedule, R, floor, h)", bad == 0, f"{bad} mismatches")

print("D1(a): (log K)'(u) = e(u) (kappa - p(u)),  p = (1/e)' = pi g_eps(tan(pi u/2))")
err1 = err2 = 0
for eps in EPSS:
    u = np.linspace(.01, .99, 197)
    du = 1e-6
    p_fd = (1 / e_cos(u + du, eps) - 1 / e_cos(u - du, eps)) / (2 * du)
    err1 = max(err1, np.max(np.abs(p_fd - p_cos(u, eps)) / (1 + np.abs(p_cos(u, eps)))))
    err2 = max(err2, np.max(np.abs(np.pi * g_eps(np.tan(np.pi * u / 2), eps) - p_cos(u, eps)) / (1 + p_cos(u, eps))))
    for kappa in (3., 50., 400.):
        lk = (np.log(K_cos(u + du, kappa, eps)) - np.log(K_cos(u - du, kappa, eps))) / (2 * du)
        err1 = max(err1, np.max(np.abs(lk - e_cos(u, eps) * (kappa - p_cos(u, eps))) / (1 + np.abs(lk))))
C("p = (1/e)' and (log K)' identity (finite differences)", err1 < 1e-7, f"max rel {err1:.1e}")
C("p = pi (1-eps) t(1+t^2)/(1+eps t^2)^2", err2 < 1e-12, f"max rel {err2:.1e}")

print("D1(b): p is unimodal on (0,1), max at u_c = arccos(c*)/pi, c* = (b - sqrt(b^2+8a^2))/(2a), value P(eps)")
worst = 0
print(f"  {'eps':>7s} {'u_c':>8s} {'P(eps)':>12s} {'grid max':>12s} {'P eps^1.5/(9pi/(16 sqrt3))':>28s}")
for eps in EPSS:
    u_c, P = crit_floor(eps)
    # dense grid concentrated near the end
    u = 1 - np.geomspace(1e-7, 1, 400001)
    pu = p_cos(u, eps)
    j = np.argmax(pu)
    worst = max(worst, abs(pu[j] - P) / P)
    # unimodality of p along the grid: increasing then decreasing in u
    us = np.sort(u)
    ps = p_cos(us, eps)
    dp = np.diff(ps)
    sc = np.count_nonzero(np.diff(np.sign(dp[np.abs(dp) > 1e-12 * P])))
    C(f"eps={eps:g}: p has one turning point on the grid", sc == 1, f"{sc} turns")
    print(f"  {eps:7.0e} {u_c:8.5f} {P:12.5g} {pu[j]:12.5g} {P * eps ** 1.5 / (9 * np.pi / (16 * np.sqrt(3))):28.4f}")
C("P(eps) equals grid max", worst < 1e-8, f"max rel {worst:.1e}")

print("D1(c): kappa < P: K up / down / up (two interior critical points); kappa >= P: K increasing")
fails = 0
for eps in EPSS:
    u_c, P = crit_floor(eps)
    for f in (.001, .3, .9, .999, 1.001, 1.5):
        kappa = f * P
        u = np.sort(1 - np.geomspace(1e-9, 1, 200001))
        dl = e_cos(u, eps) * (kappa - p_cos(u, eps))  # exact derivative of log K
        s = np.sign(dl[np.abs(dl) > 0])
        nch = np.count_nonzero(np.diff(s))
        want = 2 if f < 1 else 0
        if f < 1:
            u1, u2 = roots_floor(kappa, eps)
            ok = (nch == 2) and (u1 < u_c < u2) and abs(p_cos(u1, eps) - kappa) < 1e-8 * kappa and abs(p_cos(u2, eps) - kappa) < 1e-6 * kappa
        else:
            ok = nch == 0 and np.all(s > 0)
        fails += not ok
C("sign pattern of (log K)' for kappa/P in {.001,.3,.9,.999,1.001,1.5}, 8 floors", fails == 0, f"{fails} failures")

print("D1(d): main peak t1: monotone fixed-point lower sequence and closed upper bound")
fails, maxit = 0, 0
for eps in EPSS[:6]:
    u_c, P = crit_floor(eps)
    tc = np.tan(np.pi * u_c / 2)
    for kappa in np.geomspace(.5, .95 * P, 9):
        u1, _ = roots_floor(kappa, eps)
        t1 = np.tan(np.pi * u1 / 2)
        lo = t0(kappa)
        up = t0(kappa * (1 + eps * tc * tc) ** 2 / (1 - eps))
        seq = [lo]
        for _ in range(200):
            seq.append(t0(kappa * (1 + eps * seq[-1] ** 2) ** 2 / (1 - eps)))
        mono = np.all(np.diff(seq) >= -1e-12 * t1) and np.all(np.array(seq) <= t1 * (1 + 1e-10))
        ok = lo <= t1 <= up and mono and abs(seq[-1] - t1) < 1e-6 * t1
        fails += not ok
C("t0(kappa) <= t1 <= t0(kappa (1+eps tc^2)^2/(1-eps)); iteration increases to t1", fails == 0, f"{fails} failures")
# repair (review): monotonicity in eps holds only on the range where the hump exists, kappa < P(eps).
# P(eps) = pi max_t g_eps(t) is strictly decreasing (g_eps decreases pointwise), so the range is eps < eps_max(kappa).
eg = np.linspace(0, .95, 400)
Pg = np.array([crit_floor(x)[1] if x > 0 else np.inf for x in eg])
C("P(eps) strictly decreasing in eps (grid of 400 eps in (0, .95])", np.all(np.diff(Pg[1:]) < 0))
fails = 0
for kappa in (1., 10., 50., 100., 300., 1000.):
    emax = brentq(lambda x: crit_floor(x)[1] - kappa, 1e-9, .999)
    es = np.linspace(0, emax * (1 - 1e-6), 200)
    us = np.array([ustar(kappa)] + [roots_floor(kappa, x)[0] for x in es[1:]])
    fails += not np.all(np.diff(us) > 0)
    print(f"  kappa={kappa:g}: hump exists for eps < eps_max = {emax:.4g}; u1 increases from {us[0]:.4f} to {us[-1]:.4f} over that range")
C("u1 strictly increasing in eps on [0, eps_max(kappa)), 6 kappa x 200 eps", fails == 0, f"{fails} failures")

print("D1(e): first-order floor shift du1 = (2/pi) eps t(1+2t^2)/(1+3t^2), t = t0(kappa)")


def shift_exact(kappa, eps):
    """u1 - u*(kappa) without cancellation: d = t1 - t0 solves
    d(1+3a^2) + 3a d^2 + d^3 = a(1+a^2) (eps + 2 eps t1^2 + eps^2 t1^4)/(1-eps), a = t0(kappa), t1 = a + d."""
    a = t0(kappa)
    q = a * (1 + a * a)
    tc = np.tan(np.pi * crit_floor(eps)[0] / 2)
    f = lambda d: d * (1 + 3 * a * a) + 3 * a * d * d + d ** 3 - q * (eps + 2 * eps * (a + d) ** 2 + eps ** 2 * (a + d) ** 4) / (1 - eps)
    d = brentq(f, 0, tc - a, xtol=1e-300, rtol=1e-15, maxiter=500)
    return 2 / np.pi * np.arctan(d / (1 + a * (a + d))), a


print(f"  {'kappa':>6s} {'eps':>6s} {'eps t^2':>8s} {'u*(no floor)':>12s} {'shift':>9s} {'1st order':>9s} {'rel err':>8s}")
for kappa in (10., 50., 100., 146., 300., 1000.):
    for eps in (.001, .01, .03):
        if kappa > .5 * crit_floor(eps)[1]:
            continue
        sh, t = shift_exact(kappa, eps)
        u1, _ = roots_floor(kappa, eps)
        assert abs(u1 - ustar(kappa) - sh) < 1e-9
        fo = 2 / np.pi * eps * t * (1 + 2 * t * t) / (1 + 3 * t * t)
        print(f"  {kappa:6.0f} {eps:6.3f} {eps * t * t:8.3f} {ustar(kappa):12.5f} {sh:9.5f} {fo:9.5f} {(sh - fo) / sh:8.3f}")
print("  review counterexamples to the ORIGINAL bound 1.5 eps t^2 (now withdrawn):")
old_bad = 0
for eps, kappa in ((.01, 1.), (.01, 5.), (.1, 5.), (.1, .01)):
    sh, t = shift_exact(kappa, eps)
    rel = abs(1 - 2 / np.pi * eps * t * (1 + 2 * t * t) / (1 + 3 * t * t) / sh)
    old_bad += rel > 1.5 * eps * t * t
    print(f"    eps={eps:g} kappa={kappa:g} t0={t:.4f}: rel err {rel:.4f}; old bound {1.5 * eps * t * t:.4g}; "
          f"new bound eps(1+1.5t^2) {eps * (1 + 1.5 * t * t):.4f}")
C("original bound 1.5 eps t^2 is violated by the 4 review cases (it is false)", old_bad == 4)
mx, n, mx_small = 0, 0, 0
for eps in (1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, .01, .03, .1, .2, .3, .4):
    P = crit_floor(eps)[1]
    for kappa in np.geomspace(1e-4, 1e5, 400):
        if kappa >= P:
            continue
        sh, t = shift_exact(kappa, eps)
        if eps * t * t > .5:
            continue
        rel = abs(1 - 2 / np.pi * eps * t * (1 + 2 * t * t) / (1 + 3 * t * t) / sh)
        mx = max(mx, rel / (eps * (1 + 1.5 * t * t)))
        if t < 1e-3:
            mx_small = max(mx_small, abs(rel / eps - 1))
        n += 1
C(f"repaired bound: rel err <= eps (1 + 1.5 t^2) when eps <= 0.4, eps t^2 <= 1/2, kappa < P ({n} cases)", mx <= 1 + 1e-6,
  f"max rel err/(eps(1+1.5t^2)) = {mx:.6f}")
C("small-kappa limit rel err -> eps (the bound is sharp there)", mx_small < 1e-5, f"max |rel/eps - 1| at t0 < 1e-3: {mx_small:.1e}")
sh, t = shift_exact(1.7402, .5)
rel = abs(1 - 2 / np.pi * .5 * t * (1 + 2 * t * t) / (1 + 3 * t * t) / sh)
print(f"  outside the stated range: eps=0.5, kappa=1.74: rel err {rel:.4f} > eps(1+1.5t^2) = {.5 * (1 + 1.5 * t * t):.4f}")

print("D1(f): endpoint vs main peak: r(kappa) = log K(1) - log K(u1) = log eps - log e(u1) + kappa E(u1); dr/dkappa = E(u1) > 0")
fails = 0
for eps in (.001, .01, .05):
    u_c, P = crit_floor(eps)
    def r(k):
        u1, _ = roots_floor(k, eps)
        return np.log(eps) - np.log(e_cos(u1, eps)) + k * E_cos(u1, eps)
    for kappa in np.geomspace(1, .9 * P, 7):
        dk = 1e-5 * kappa
        fd = (r(kappa + dk) - r(kappa - dk)) / (2 * dk)
        u1, _ = roots_floor(kappa, eps)
        direct = np.log(K_cos(1.0, kappa, eps)) - np.log(K_cos(u1, kappa, eps))
        fails += not (abs(fd - E_cos(u1, eps)) < 1e-5 * E_cos(u1, eps) and abs(direct - r(kappa)) < 1e-10)
    kx = brentq(r, 1e-3, .999 * P)
    print(f"  eps={eps:g}: P={P:.5g}; endpoint overtakes the hump at kappa_x = {kx:.4g}; "
          + ", ".join(f"K(1) >= {rho} K(u1) from kappa = {brentq(lambda k: r(k) - np.log(rho), 1e-3, .999 * P):.4g}"
                      for rho in (.1, .25, .5)))
C("envelope derivative dr/dkappa = E(u1) (finite differences) and r formula", fails == 0, f"{fails} failures")
print("  range of rho (repair): r runs from log eps (kappa -> 0) to r(P-) = log eps - log e(u_c) + P E(u_c)")
for eps in (1e-4, .001, .01, .05, .1, .3):
    u_c, P = crit_floor(eps)
    rP = np.log(eps) - np.log(e_cos(u_c, eps)) + P * E_cos(u_c, eps)
    print(f"    eps={eps:g}: r(P-) = {rP:.5f}, so kappa_rho exists iff rho in ({eps:g}, {np.exp(rP):.4f})")
for kappa in (50, 86, 146):
    u1, _ = roots_floor(kappa, .01)
    print(f"  MNIST floor eps=0.01, kappa={kappa}: u1={u1:.4f}, K(1)/K(u1) = {K_cos(1, kappa, .01) / K_cos(u1, kappa, .01):.3f}")

print("D1(g): window masses M_k = exp(-kappa E(b_k)) - exp(-kappa E(a_k)) (exact for K); M_W / max_{k<W} M_k increasing in kappa")
fails = 0
for eps, W in ((.01, 12), (.001, 10), (.01, 6), (0.0, 12)):
    edges = np.linspace(0, 1, W + 1)
    ks = np.geomspace(.3, 3000, 400)
    Mk = np.exp(-ks[:, None] * E_cos(edges[1:], eps)) - np.exp(-ks[:, None] * E_cos(edges[:-1], eps))
    # quadrature check of the closed form at a few kappas
    for kappa in (5., 100., 900.):
        uu = np.linspace(0, 1, 400001)
        Kq = K_cos(uu, kappa, eps)
        cum = np.concatenate([[0], np.cumsum((Kq[1:] + Kq[:-1]) / 2 * np.diff(uu))])
        Mq = np.diff(np.interp(edges, uu, cum))
        Mc = np.exp(-kappa * E_cos(edges[1:], eps)) - np.exp(-kappa * E_cos(edges[:-1], eps))
        fails += not np.allclose(Mq, Mc, rtol=1e-6, atol=1e-10)
    ratio = Mk[:, -1] / Mk[:, :-1].max(1)
    fails += not np.all(np.diff(ratio) > 0)
    def wr(k):
        Mk1 = np.exp(-k * E_cos(edges[1:], eps)) - np.exp(-k * E_cos(edges[:-1], eps))
        return Mk1[-1] / Mk1[:-1].max()
    thr = {rho: brentq(lambda k: wr(k) - rho, .3, 3000, xtol=1e-10) if wr(3000) >= rho else np.inf for rho in (.25, .5, 1.0)}
    print(f"  eps={eps:g}, W={W}: last-window/peak-window ratio reaches .25 at kappa = {thr[.25]:.4g}, "
          f".5 at {thr[.5]:.4g}, 1 at {thr[1.0]:.4g} (root-found)")
C("closed-form window masses vs quadrature, and monotone ratio", fails == 0, f"{fails} failures")

print("D1(h): discrete kernels (R = 1200 and R = 500) vs continuum peaks and window ratios")
for R, eps, W in ((1200, .01, 12), (500, .001, 10)):
    eta = m.cosine(R, 1.0, eps)
    for kappa in (30., 100., 146., 300.):
        G0, _ = kernel(eta, kappa, 0.0)
        G9, _ = kernel(eta, kappa, 0.9)
        u1, _ = roots_floor(kappa, eps)
        # main peak = argmax over the first u2 part
        _, u2 = roots_floor(kappa, eps)
        cut = int(u2 * (R - 1))
        pk0 = np.argmax(G0[:cut]) / (R - 1)
        pk9 = np.argmax(G9[:cut]) / (R - 1)
        w0, w9 = m.windows(G0, W), m.windows(G9, W)
        edges = np.linspace(0, 1, W + 1)
        Mc = np.exp(-kappa * E_cos(edges[1:], eps)) - np.exp(-kappa * E_cos(edges[:-1], eps))
        print(f"  R={R} eps={eps} kappa={kappa:5.0f}: u1={u1:.4f} | beta=0 peak {pk0:.4f} | beta=.9 peak {pk9:.4f}"
              f" | last/peak window: cont {Mc[-1] / Mc.max():.3f}, beta=0 {w0[-1] / w0.max():.3f}, beta=.9 {w9[-1] / w9.max():.3f}")
raise SystemExit(C.done())
