"""Pillar D, result D2 (heavy-ball kernel: exact recursion, lag decomposition, peak lag law).
Run from theory/:  python3 pillars/D/checks/d2_momentum.py
Kernels are computed independently with model.G (costate, model M) and model2.grad_lam (general model).
"""
import numpy as np
from dlib import m, m2, kernel, peak_interp, roots_floor, ustar, Check

C = Check("D2")
rng = np.random.default_rng(20261118)


def G_model2(eta, h, beta, y0=1.0, w=.37):
    """kernel from model2: one direction, H_o = H_n = h, a = 1, b = 0; dF/dlam = h (y_R - w) G."""
    lam = np.full(len(eta), .3)
    ph, obj = m2.two_task(np.array([[h]]), np.array([1.0]), np.array([[h]]), np.array([0.0]), lam, eta, w, beta=beta)
    F, grads, dth0, _ = m2.grad_lam(ph, obj, np.array([y0]))
    yR = m2.simulate(ph, np.array([y0]))[0][0]
    return grads[0] / (h * (yR - w)), dth0[0] / (h * (yR - w)), yR


def recursion(eta, h, beta):
    """G(s) = h eta_s A(s) + beta G(s+1), A(s) = 1 - sum_{j>s} G(j)  (Theorem D2(a))."""
    R = len(eta)
    G = np.zeros(R + 1)
    tail = 0.0
    for s in range(R - 1, -1, -1):
        G[s] = h * eta[s] * (1 - tail) + beta * G[s + 1]
        tail += G[s]
    return G[:R]


print("D2(a,b): exact recursion and mass identity vs model.G and model2.grad_lam")
e_rec = e_m2 = e_mass = 0
for trial in range(60):
    R = int(rng.integers(3, 300))
    beta = [0.0, .5, .9, .99, -.3][trial % 5]
    kind = trial % 3
    eta = (m.cosine(R, 1.0, 10 ** rng.uniform(-4, -1)) if kind == 0 else
           rng.uniform(.05, 1, R) if kind == 1 else m.step(R, 1.0))
    h = rng.uniform(.01, 3) / eta.max()  # includes unstable / underdamped cases
    G1 = m.G(eta, h, beta)
    Gr = recursion(eta, h, beta)
    sc = np.abs(G1).max() + 1e-300
    e_rec = max(e_rec, np.abs(Gr - G1).max() / sc)
    if R <= 120 and np.abs(G1).max() < 1e6:
        G2, dy0, yR = G_model2(eta, h, beta)
        e_m2 = max(e_m2, np.abs(G2 - G1).max() / sc)
        e_mass = max(e_mass, abs(G1.sum() - (1 - dy0)) / (1 + abs(dy0)))
C("recursion = model.G (60 random cases, beta in {0,.5,.9,.99,-.3}, incl. unstable)", e_rec < 1e-8, f"max rel {e_rec:.1e}")
C("model2 costate kernel = model.G", e_m2 < 1e-9, f"max rel {e_m2:.1e}")
C("sum_s G(s) = 1 - dy_R/dy_0", e_mass < 1e-9, f"max err {e_mass:.1e}")

print("D2(c): decomposition G = L_beta Gt + rho with E(t) = T(t) - Tt(t), and the bounds (need 0 <= h eta_t/(1-beta) <= 2)")


def decomposition(eta, h, beta):
    R = len(eta)
    G = m.G(eta, h, beta)
    x = h * eta
    xt = x / (1 - beta)
    Gt = m.G(eta / (1 - beta), h, 0.0)                    # effective-lr beta = 0 kernel
    T = 1 - np.concatenate([np.cumsum(G[::-1])[::-1], [0]])   # T(t) = 1 - sum_{s>=t} G(s), t = 0..R
    Tt = 1 - np.concatenate([np.cumsum(Gt[::-1])[::-1], [0]])
    E = T - Tt
    LG = np.zeros(R)
    acc = 0.0
    for t in range(R - 1, -1, -1):
        acc = (1 - beta) * Gt[t] + beta * acc
        LG[t] = acc
    rho = G - LG
    Gp = np.concatenate([G, [0]])
    TV = np.concatenate([np.cumsum(np.abs(np.diff(Gp))[::-1])[::-1], [0]])  # TV_t = sum_{j>=t} |G(j)-G(j+1)|
    return G, Gt, LG, rho, E, TV, x, xt


worst_rec = worst_E = worst_rho = 0
viol_out = 0
for trial in range(80):
    R = int(rng.integers(20, 1500))
    beta = [.5, .9, .95, .99][trial % 4]
    eta = m.SCHEDULES[["cosine", "step", "warmup_cosine", "constant"][trial % 4]](R, 1.0, 10 ** rng.uniform(-4, -1))
    inside = trial % 5 != 0
    xt_max = rng.uniform(.01, 2) if inside else rng.uniform(2.05, 3)
    h = xt_max * (1 - beta) / eta.max()
    G, Gt, LG, rho, E, TV, x, xt = decomposition(eta, h, beta)
    f = beta / (1 - beta) * np.concatenate([G, [0]])
    # recursion E(t) = (1 - xt_t) E(t+1) + f(t) - f(t+1)
    rec = np.max(np.abs(E[:-1] - ((1 - xt) * E[1:] + f[:-1] - f[1:]))) / (np.abs(E).max() + 1e-300)
    worst_rec = max(worst_rec, rec)
    bE = beta / (1 - beta) * TV
    xbar = np.maximum.accumulate(x[::-1])[::-1]
    Ebar = np.maximum.accumulate(np.abs(E)[::-1])[::-1]
    brho = xbar / (1 - beta) * np.concatenate([Ebar[1:], [0]])[:R]
    okE = np.all(np.abs(E) <= bE * (1 + 1e-9) + 1e-15)
    okr = np.all(np.abs(rho) <= brho * (1 + 1e-9) + 1e-15)
    if inside:
        worst_E = max(worst_E, np.max(np.abs(E) / (bE + 1e-300)))
        sig = brho > 1e-12 * np.abs(G).max()
        worst_rho = max(worst_rho, np.max(np.abs(rho[sig]) / brho[sig]))
        worst_rho = max(worst_rho, 0 if np.all(np.abs(rho[~sig]) <= 1e-12 * np.abs(G).max()) else np.inf)
    else:
        viol_out += not okE
C("E recursion holds exactly", worst_rec < 1e-9, f"max rel {worst_rec:.1e}")
C("|E(t)| <= beta/(1-beta) TV_t(G) inside 0 <= xt <= 2 (64 cases)", worst_E <= 1 + 1e-9, f"max ratio {worst_E:.3f}")
C("|rho(t)| <= max_{j>=t} x_j / (1-beta) * max_{j>t} |E(j)| (64 cases)", worst_rho <= 1 + 1e-9, f"max ratio {worst_rho:.3f}")
print(f"  outside (max xt in (2.05, 3), 16 cases): E bound violated in {viol_out}/16 -- the hypothesis is used")

print("D2(c) repair: beta < 0. The signed bound beta/(1-beta) TV is negative there and fails; the |beta| form")
print("       |E| <= |beta|/(1-beta) TV_t(G), |rho(t)| <= max_{j>=t} x_j/(1-|beta|) max_{j>t}|E(j)| holds for -1 < beta < 1")
eta = m.cosine(30, .05, .01)
G, Gt, LG, rho, E, TV, x, xt = decomposition(eta, 2.0, -.3)
print(f"  review case beta=-0.3, h=2, cosine eta0=.05 floor .01, R=30: max xt {xt.max():.3f}; "
      f"max(|E| - (beta/(1-beta)) TV) = {np.max(np.abs(E) - (-.3 / 1.3) * TV):.4f} (> 0: signed bound fails)")
C("signed bound fails at the review case (beta < 0 is outside the signed statement)", np.max(np.abs(E) - (-.3 / 1.3) * TV) > 0)
worst_E = worst_rho = 0
for trial in range(300):
    R = int(rng.integers(5, 800))
    beta = rng.uniform(-.95, .99)
    eta = m.SCHEDULES[["cosine", "step", "warmup_cosine", "constant"][trial % 4]](R, 1.0, 10 ** rng.uniform(-4, -1))
    h = rng.uniform(.01, 2) * (1 - beta) / eta.max()
    G, Gt, LG, rho, E, TV, x, xt = decomposition(eta, h, beta)
    bE = abs(beta) / (1 - beta) * TV
    xbar = np.maximum.accumulate(x[::-1])[::-1]
    Ebar = np.maximum.accumulate(np.abs(E)[::-1])[::-1]
    brho = xbar / (1 - abs(beta)) * np.concatenate([Ebar[1:], [0]])[:R]
    sc = np.abs(G).max()
    worst_E = max(worst_E, np.max(np.abs(E) - bE * (1 + 1e-9)) / sc)
    worst_rho = max(worst_rho, np.max(np.abs(rho) - brho * (1 + 1e-9)) / sc)
C("|beta| form of the E and rho bounds, 300 random cases with beta in (-0.95, 0.99), 0 <= xt <= 2",
  worst_E <= 1e-12 and worst_rho <= 1e-12, f"max excess/max G: E {worst_E:.1e}, rho {worst_rho:.1e}")

print("D2(d): size of the remainder on the harness schedules (rho relative to max G)")
for R, lo, nm in ((1200, .01, "MNIST"), (500, .001, "CIFAR")):
    eta = m.cosine(R, 1.0, lo)
    for kappa in (10., 30., 100., 300.):
        G, h = kernel(eta, kappa, .9)
        G_, Gt, LG, rho, E, TV, x, xt = decomposition(eta, h, .9)
        xbar = np.maximum.accumulate(x[::-1])[::-1]
        bnd = (xbar / .1 * np.concatenate([9 * TV[1:], [0]])[:R]).max()   # a priori TV form of the rho bound
        print(f"  {nm} kappa={kappa:5.0f}: rho bound (TV form) / sup|rho| = {bnd / np.abs(rho).max():.1f}; "
              f"sup|G - L Gt|/max G = {np.abs(rho).max() / G.max():.3f}; "
              f"sup|G - Gt|/max G = {np.abs(G - Gt).max() / G.max():.3f}; peaks (steps) G {peak_interp(G):.1f}, "
              f"L Gt {peak_interp(LG):.1f}, Gt {peak_interp(Gt):.1f}")

print("D2(d'): if g = G - beta G(.+1) = h eta A is >= 0 and nonincreasing on [s0, R-1], G is nonincreasing there")
fails = tested = 0
for trial in range(800):
    R = int(rng.integers(20, 800))
    beta = rng.uniform(0, .99)
    eta = m.SCHEDULES[["cosine", "step", "warmup_cosine", "constant"][trial % 4]](R, 1.0, 10 ** rng.uniform(-4, -1))
    h = rng.uniform(.001, 2) * (1 - beta) / eta.max()
    G = m.G(eta, h, beta)
    g = G - beta * np.concatenate([G[1:], [0]])
    # largest s0 such that g >= 0 and nonincreasing on [s0, R-1]
    ok_tail = (g[:-1] >= g[1:]) & (g[:-1] >= 0)
    s0 = R - 1
    while s0 > 0 and ok_tail[s0 - 1]:
        s0 -= 1
    if s0 < R - 2 and g[-1] >= 0:
        tested += 1
        fails += not np.all(np.diff(G[s0:]) <= 1e-14 * np.abs(G).max())
C(f"G nonincreasing after the start of g's nonincreasing nonnegative tail ({tested} random cases)", fails == 0 and tested > 100,
  f"{fails} failures")
G = m.G(np.array([1., 1., .35]), 1.6, -.3)
g = G - (-.3) * np.concatenate([G[1:], [0]])
print(f"  review counterexample beta=-0.3, eta=(1,1,.35), h=1.6: G={np.round(G, 4)}, g={np.round(g, 4)}")
C("D2(d) needs beta >= 0: at beta = -0.3, g >= 0 and nonincreasing on [1,2] but G rises", g[1] >= g[2] >= 0 and G[2] > G[1])

print("D2(e): lag law: s_peak(beta) - s_peak(effective-lr beta = 0) -> -beta/(1-beta) as R grows (kappa fixed)")
print(f"  {'beta':>5s} {'eps':>6s} {'kappa':>6s}  " + "  ".join(f"R={R:>6d}" for R in (1200, 4800, 19200)) + "   target")
worst = {}
from dlib import crit_floor
for beta in (.5, .9, .95):
    for eps in (0.0, .01):
        for kappa in (3., 10., 30., 100., 300., 1000.):
            row = []
            for R in (1200, 4800, 19200):
                eta = m.cosine(R, 1.0, eps)
                Gb, h = kernel(eta, kappa, beta)
                G0 = m.G(eta / (1 - beta), h, 0.0)
                if eps > 0:  # restrict to the main hump (before the trough)
                    cut = int(roots_floor(kappa, eps)[1] * (R - 1))
                    Gb, G0 = Gb[:cut], G0[:cut]
                row.append(peak_interp(Gb) - peak_interp(G0))
            lag = beta / (1 - beta)
            inscope = eps == 0 or kappa <= crit_floor(eps)[1] / 3
            if inscope:
                for R_, r_ in zip((1200, 4800, 19200), row):
                    worst[(beta, R_)] = max(worst.get((beta, R_), 0), abs(r_ + lag))
            print(f"  {beta:5.2f} {eps:6.2f} {kappa:6.0f}  " + "  ".join(f"{r:8.2f}" for r in row) + f"   {-lag:6.2f}" + ("" if inscope else "   (kappa > P(eps)/3: excluded)"))
for beta in (.5, .9, .95):
    print(f"  beta={beta}: max |shift + beta/(1-beta)| in steps (kappa <= P(eps)/3): " +
          ", ".join(f"R={R}: {worst[(beta, R)]:.2f}" for R in (1200, 4800, 19200)))
C("lag-law deviation shrinks like 1/R: worst(R=19200) <= worst(R=1200)/4 and <= 0.5 step (beta .5,.9,.95)",
  all(worst[(b, 19200)] <= worst[(b, 1200)] / 4 and worst[(b, 19200)] < .5 for b in (.5, .9, .95)))
C("lag law within 1.5 steps at R=1200 for beta <= 0.9", all(worst[(b, 1200)] < 1.5 for b in (.5, .9)))

print("D2(e) repair: first-order expansion G(s) = Gt(s + c) - (c/R^2) Gammat(u) Qt(u) + O(1/R^3) away from the end,")
print("       c = beta/(1-beta), Gammat = K the continuum kernel, Qt(u) = kappa^2 int_u^1 e^2 - kappa e(u); Qt'(u*) = 0 at the peak")
print(f"  {'eps':>5s} {'kappa':>6s}  R sup|G-Gt(.+9)|/max G -> 9 sup|K Qt|/max K;   R sup|G - Gt(.+9) + pred|/max G (should fall ~1/R)")
uu = np.linspace(0, 1, 200001)
fails = 0
for eps in (0.0, .01):
    for kappa in (30., 100., 300.):
        e_ = eps + (1 - eps) * .5 * (1 + np.cos(np.pi * uu))
        I = np.concatenate([[0], np.cumsum((e_[1:] ** 2 + e_[:-1] ** 2) / 2 * np.diff(uu))])
        Qt = kappa ** 2 * (I[-1] - I) - kappa * e_
        Ku = kappa * e_ * np.exp(-kappa * (np.concatenate([[0], np.cumsum((e_[1:] + e_[:-1]) / 2 * np.diff(uu))])[-1]
                                         - np.concatenate([[0], np.cumsum((e_[1:] + e_[:-1]) / 2 * np.diff(uu))])))
        res, raw = [], []
        for R in (1200, 4800, 19200):
            eta = m.cosine(R, 1.0, eps)
            Gb, h = kernel(eta, kappa, .9)
            G0 = m.G(eta / .1, h, 0.0)
            n = int(.9 * (R - 1))
            u = np.arange(n) / (R - 1)
            diff = R * (Gb[:n] - G0[9:n + 9]) / Gb.max()
            pred = -9 * np.interp(u, uu, Ku * Qt) / Ku.max()
            raw.append(np.abs(diff).max())
            res.append(np.abs(diff - pred).max())
        fails += not (res[2] < res[0] / 10)
        print(f"  {eps:5.2f} {kappa:6.0f}  " + " ".join(f"{r:6.1f}" for r in raw) + f" -> {9 * np.abs(Ku * Qt).max() / Ku.max():6.1f};   "
              + " ".join(f"{r:6.2f}" for r in res))
C("shape term: residual after the corrected expansion falls by > 10x from R=1200 to R=19200 (6 cases)", fails == 0, f"{fails} failures")
# the reviewer's Q = kappa (e(1) - e) + kappa^2 int e^2 differs by the constant kappa e(1): it misses the end boundary layer
print("  (with a floor, using Q = Qt + kappa e(1) instead leaves an O(1) residual: the end boundary layer of width ~c steps")
print("   loses mass c Gt(R-1), which shifts A by a constant c kappa e(1)/R)")

print("D2(f): breakdown near the hypothesis boundary kappa ~ R (effective step h eta_0/(1-beta) ~ 1)")
for R in (500, 1200):
    eta = m.cosine(R, 1.0, .001)
    for f in (.25, .5, 1., 1.5, 2.5):
        kappa = f * R
        Gb, h = kernel(eta, kappa, .9)
        G0 = m.G(eta / .1, h, 0.0)
        sc0 = np.count_nonzero(np.diff(np.sign(G0[G0 != 0])))
        xpk = kappa / R * (eta[int(peak_interp(Gb))])
        print(f"  R={R} kappa/R={f:4.2f}: HB peak {peak_interp(Gb):7.1f}, eff-lr peak {peak_interp(G0):7.1f}, "
              f"eff-lr sign changes (any magnitude) {sc0}; local effective step at the peak {xpk:.3f}")

print("D2(g): position of the peak in u for the harness settings (beta = .9): HB, continuum u1 - 9/R")
for R, eps, nm in ((1200, .01, "MNIST"), (500, .001, "CIFAR")):
    eta = m.cosine(R, 1.0, eps)
    for kappa in (30., 50., 100., 146., 300.):
        Gb, _ = kernel(eta, kappa, .9)
        cut = int(roots_floor(kappa, eps)[1] * (R - 1))
        uh = peak_interp(Gb[:cut]) / (R - 1)
        u1 = roots_floor(kappa, eps)[0]
        print(f"  {nm} kappa={kappa:5.0f}: HB peak u={uh:.4f}; u1(kappa,eps)={u1:.4f}; u1 - 9/R = {u1 - 9 / R:.4f}; "
              f"diff {uh - (u1 - 9 / R):+.4f} (= {R * (uh - u1 + 9 / R):+.2f} steps)")
raise SystemExit(C.done())
