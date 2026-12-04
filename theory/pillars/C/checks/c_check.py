"""Numerical checks for pillar C (pillars/C/THM.md). Run from theory:
    python3 pillars/C/checks/c_check.py
Every [PASS]/[FAIL] line is a statement of THM.md checked on the stated model (model.py / model2.py
heavy ball, PyTorch convention). Seed 20261118. Runtime about one minute."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_lib as L  # noqa: E402
import model as m  # noqa: E402
import model2 as m2  # noqa: E402

rng = np.random.default_rng(20261118)
ALL_OK = True
NO_RESET = 0


def report(name, ok, detail=""):
    global ALL_OK
    ALL_OK &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def info(s):
    print("       " + s)


# ------------------------------------------------------------------ schedule generators
def rand_schedule(R, kind, rng):
    if kind == "noninc":
        return np.sort(rng.uniform(.05, 1, R))[::-1] * rng.uniform(.2, 1)
    if kind == "arbitrary":
        return rng.uniform(.05, 1, R)
    if kind == "smooth":
        f = np.cumsum(rng.standard_normal(R)) / np.sqrt(R)
        e = np.exp(f - f.max())
        return .05 + e
    name = kind if not (kind == "warmup_cosine" and R < 10) else "cosine"
    return m.SCHEDULES[name](R, 1.0, float(rng.choice([1e-3, 1e-2])))   # lr > 0 everywhere (model M)


KINDS = ["noninc", "arbitrary", "smooth", "cosine", "constant", "step", "warmup_cosine", "reversed_cosine"]
MN = dict(e0=.01, R=1200, lo=1e-4)     # MNIST harness lr
CF = dict(e0=.1, R=500, lo=1e-4)       # CIFAR runner lr
beta9 = .9

print("=" * 100)
print("C0  representation: reversed Polyak heavy ball, Volterra form, mass identity")
errs, errs_imp, errs_mass, errs_volt = [], [], [], []
for trial in range(60):
    R = int(rng.integers(5, 300))
    beta = float(rng.choice([0.0, .3, .5, .9, .99, -.3]))
    eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    h = float(rng.choice([1e-3, .05, .5, 2.0, 5.0])) / eta.max()   # includes unstable eta h
    Gc = m.G(eta, h, beta)
    sc = max(np.abs(Gc).max(), 1e-300)
    errs.append(np.abs(L.G_rev(eta, h, beta) - Gc).max() / sc)
    errs_volt.append(np.abs(L.G_volterra(eta, h, beta) - Gc).max() / sc)
    errs_imp.append(np.abs(L.G_impulse(eta, h, beta) - Gc).max() / sc)
    p = L.persistence(eta, h, beta)
    errs_mass.append(abs(Gc.sum() - (1 - p[0])) / max(1, abs(p[0])))
    # Volterra form G(s) = h sum_{t>=s} beta^{t-s} eta_t P_t
    P = p[1:-1]
    acc = 0.0
    vf = np.empty(R)
    for s in range(R - 1, -1, -1):
        acc = h * eta[s] * P[s] + beta * acc
        vf[s] = acc
    errs_volt.append(np.abs(vf - Gc).max() / max(sc, np.abs(vf).max()))
report("C0(a) G(s) = P_s - P_{s-1} (reversed recursion) vs costate model.G, 60 random cases incl. "
       "beta<0, beta=.99, unstable eta h", max(errs) < 1e-6, f"max rel err {max(errs):.1e} "
       "(differencing; growth in unstable cases)")
report("C0(c) Volterra form and V-recursion vs model.G", max(errs_volt) < 1e-9, f"max rel err {max(errs_volt):.1e}")
report("C0 forward impulse simulation vs model.G", max(errs_imp) < 1e-9, f"max rel err {max(errs_imp):.1e}")
report("C0(b) sum_s G(s) = 1 - P_{-1}", max(errs_mass) < 1e-9, f"max err {max(errs_mass):.1e}")
# stable cases with smaller error budget
e2 = []
for trial in range(40):
    R = int(rng.integers(50, 1500)); eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    h = float(rng.uniform(.001, .2)) / eta.max(); Gc = m.G(eta, h, .9)
    e2.append(np.abs(L.G_volterra(eta, h, .9) - Gc).max() / np.abs(Gc).max())
report("C0 V-recursion vs costate, 40 stable cases R up to 1500", max(e2) < 1e-12, f"{max(e2):.1e}")
# model2 cross-check: 1-d two-task problem, dF/dlam via model2 costate equals c (y_R - w) G
H = np.array([[0.7]]); a, b = np.array([1.0]), np.array([0.0]); R = 200
eta = m.cosine(R, .02, 1e-4); lam = rng.uniform(0, 1, R)
phases, obj = m2.two_task(H, a, H, b, lam, eta, w=.6, beta=.9)
F, gl, _, _ = m2.grad_lam(phases, obj, np.array([1.0]))
yR = m.simulate(lam, eta, .7, 1.0, 0.0, .9)
ref = .7 * (yR - .6) * L.G_volterra(eta, .7, .9)
report("C0 model2 costate dF/dlam = c (y_R - w) G (1-d instance)", np.abs(gl[0] - ref).max() / np.abs(ref).max() < 1e-12,
       f"{np.abs(gl[0] - ref).max() / np.abs(ref).max():.1e}")

print("=" * 100)
print("C1  overdamped tail: positivity, cone, monotone persistence (any lr schedule)")
viol = 0; cases = 0; cone_viol = 0
for trial in range(400):
    R = int(rng.integers(2, 800)); beta = float(rng.choice([.1, .5, .9, .95, .99]))
    eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    X = L.x_minus(beta) * float(rng.choice([1.0, .999, .5, .1, 1e-3]))
    h = X / eta.max()
    p = L.persistence(eta, h, beta); P = p[1:-1]; G = L.G_volterra(eta, h, beta)
    cases += 1
    ok = (G.min() > 0) and (P.min() > 0) and np.all(np.diff(p[:-1]) > -1e-15) and P.max() <= 1 + 1e-12
    viol += not ok
    # cone: r_n = V_{n-1}/Q_n <= r_-(X)
    V = G[::-1]; Q = P[::-1]
    r = np.concatenate([[0], V[:-1] / Q[1:]])
    cone_viol += np.any(r > L.r_minus(X, beta) * (1 + 1e-9) + 1e-15)
report("C1 G > 0, 0 < P <= 1, P increasing, for max_t eta_t h <= x_- (incl. = x_-), 400 random cases",
       viol == 0, f"{viol} violations")
report("C1 cone r_n <= r_-(X), X = max_t x_t", cone_viol == 0, f"{cone_viol} violations")
# sharpness: constant x slightly above x_-: negative entries iff R phi > pi (T2.4(b)); positivity
# therefore cannot hold uniformly in R once x > x_-
beta = .9; sh = []
for fac in [1.0001, 1.001, 1.01, 1.1]:
    x = L.x_minus(beta) * fac; phi = np.arccos((1 + beta - x) / (2 * np.sqrt(beta)))
    Rc = int(np.floor(np.pi / phi))
    for R, expect in [(Rc, False), (Rc + 1, True)]:
        G = L.G_volterra(np.full(R, 1.0), x, beta)
        sh.append((G.min() < 0) == expect)
report("C1 sharpness: constant x = x_-(1+eps), G has a negative entry iff R > pi/phi", all(sh),
       "x_- cannot be raised uniformly in R")

print("=" * 100)
print("C2  Props A, B, B', C for heavy ball in the overdamped regime (any lr schedule)")
tp2_viol = 0; strict_viol = 0
for trial in range(400):
    R = int(rng.integers(3, 600)); beta = float(rng.choice([0.0, .5, .9, .99]))
    eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    Xp = L.x_minus(beta) * float(rng.choice([1.0, .9, .3, .01])) if beta > 0 else rng.uniform(.01, .99)
    hp = Xp / eta.max(); hh = hp * float(rng.uniform(.01, .999))
    G1, G2 = L.G_volterra(eta, hh, beta), L.G_volterra(eta, hp, beta)
    small = np.nonzero((G1 <= 1e-280) | (G2 <= 1e-280))[0]       # entries lost to underflow (early s)
    keep = np.arange(small.max() + 1 if small.size else 0, R)
    ratio = G2[keep] / G1[keep]
    d = np.diff(ratio) / ratio[:-1]
    tp2_viol += np.any(d < -1e-11) or not np.all(np.isfinite(d))
    strict_viol += np.any(d <= 0) and beta > 0
report("C2/Prop A TP2: G_h'(s)/G_h(s) non-decreasing in s for h < h', max x' <= x_-, 400 random cases",
       tp2_viol == 0, f"{tp2_viol} violations")
info(f"strict increase fails (ratio step <= 0, roundoff level) in {strict_viol} of 400 cases with beta > 0")
# Prop B, B', C with momentum, random spectra
nB = 0; badB = 0; badBp = 0; badC = 0
for trial in range(300):
    R = int(rng.integers(20, 800)); beta = float(rng.choice([.5, .9, .99]))
    eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    k = int(rng.integers(2, 8))
    hs = np.sort(L.x_minus(beta) * 10 ** rng.uniform(-4, 0, k)) / eta.max()
    c = rng.uniform(.1, 3, k); lam0 = rng.uniform(.05, .7); w = rng.uniform(.3, .95)
    if rng.random() < .3:
        w = lam0 + rng.uniform(-1e-3, 1e-3)
    Gs = np.array([L.G_volterra(eta, h, beta) for h in hs])
    yR = np.array([m.simulate(np.full(R, lam0), eta, h, 1.0, 0.0, beta) for h in hs])
    D = (c * (yR - w)) @ Gs
    sg = np.sign(D[np.abs(D) > 1e-14 * np.abs(D).max()])
    changes = np.nonzero(np.diff(sg))[0]
    nB += 1
    badB += len(changes) > 1 or (len(changes) == 1 and sg[0] < 0)
    # B': dD/dlam0 = sum c (1 - P_-1) G > 0
    Pm1 = np.array([L.persistence(eta, h, beta)[0] for h in hs])
    badBp += np.any((c * (1 - Pm1)) @ Gs <= 0)
    # C: substitutes, random ordered bases and delta >= 0
    lamA = rng.uniform(0, .5, R); lamB = lamA + rng.uniform(0, .5, R); dl = rng.uniform(0, .3, R) * (rng.random(R) < .2)
    y0 = rng.uniform(-1, 2, k)
    def Fval(lam):
        y = np.array([m.simulate(lam, eta, h, y0i, 0.0, beta) for h, y0i in zip(hs, y0)])
        return m.F(y, c, w)
    badC += (Fval(lamB + dl) - Fval(lamB)) < (Fval(lamA + dl) - Fval(lamA)) - 1e-12
report("C2/Prop B single crossing hurts->helps (beta in {.5,.9,.99}, overdamped spectra, 300 cases, "
       "30% with w within 1e-3 of lam0)", badB == 0, f"{badB} violations")
report("C2/Prop B' dD/dlam0 > 0", badBp == 0, f"{badBp} violations")
report("C2/Prop C substitutes (random y0, ordered bases)", badC == 0, f"{badC} violations")
# counterexample attempt just outside the regime: one underdamped direction breaks Prop A (TP2)
beta = .9; R = 1200; eta = np.full(R, 1.0)
x = L.x_minus(beta) * 1.05; G2 = L.G_volterra(eta, x, beta); G1 = L.G_volterra(eta, x / 2, beta)
report("C2 boundary: x' = 1.05 x_- at constant lr, R = 1200 gives a negative kernel and breaks TP2",
       G2.min() < 0 and np.any(np.diff(G2 / G1) < 0), f"min G' = {G2.min():.2e}")

print("=" * 100)
print("C3  effective-lr comparison (T1 Thm 1(e) made rigorous on the overdamped tail)")
# algebra of the frozen quantities
xs = np.linspace(1e-7, L.x_minus(.9), 2000)
for beta in [.5, .9, .99]:
    xs = np.linspace(1e-7, L.x_minus(beta) * (1 - 1e-12), 3000)
    v = L.v_minus(xs, beta)
    mu = np.array([np.max(np.roots([1, -(1 + beta - x), beta]).real) for x in xs[::100]])
    e1 = np.abs((1 - v[::100]) - mu).max()
    ep = L.e_plus(xs, beta); ep2 = (1 - beta) * v / xs - 1
    up = 4 * beta * xs / ((1 - beta) ** 2 - xs ** 2); lw = beta * xs / ((1 - beta) ** 2 - xs ** 2)
    th = L.theta(xs, beta)
    ok = e1 < 1e-7 and np.abs(ep - ep2).max() < 1e-9 and np.all(ep <= up * (1 + 1e-12)) and np.all(ep >= lw * (1 - 1e-12)) \
        and np.all(np.diff(th) > 0) and abs(float(L.theta(0.0, beta)) - beta) < 1e-14 and abs(L.e_plus(L.x_minus(beta), beta) - np.sqrt(beta)) < 1e-6
    report(f"C3 frozen algebra beta={beta}: v_- = 1 - mu_1, e^+ closed form, beta x/((1-b)^2-x^2) <= e^+ <= 4 beta x/(...), "
           "theta increasing from beta, e^+(x_-) = sqrt(beta)", ok, f"root err {e1:.1e}")
# exact last step
eta = m.cosine(1200, .01, 1e-4); h = L.kappa_h(100, .01, 1200)
G = m.G(eta, h, .9); Ge = L.G_eff(eta, h, .9)
report("C3 last step: G(R-1) = h eta_{R-1}, G/G_eff = 1 - beta (the factor 10)",
       abs(G[-1] / Ge[-1] - .1) < 1e-12 and abs(G[-1] - h * eta[-1]) < 1e-18, f"ratio {G[-1] / Ge[-1]:.15f}")
# envelope contains the truth
env_viol = 0; env_cases = 0; rows = []
for (name, P_) in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m.cosine(P_["R"], P_["e0"], P_["lo"])
    for kap in [.1, 1, 3, 10, 30, 100, 300, 1000]:
        h = L.kappa_h(kap, P_["e0"], P_["R"])
        G = L.G_volterra(eta, h, .9); Ge = L.G_eff(eta, h, .9)
        s, Lm, Lp = L.c3_envelope(eta, h, .9)
        if s.size == 0:
            continue
        lr = np.log(G[s] / Ge[s])
        env_cases += 1
        env_viol += np.any(lr < Lm - 1e-9) or np.any(lr > Lp + 1e-9)
        pk = int(np.argmax(G))
        if pk in set(s):
            j = int(np.nonzero(s == pk)[0][0])
            rows.append((name, kap, pk, lr[j], Lm[j], Lp[j], s.min()))
        else:
            rows.append((name, kap, pk, np.nan, np.nan, np.nan, s.min()))
for kind in ["noninc", "cosine", "step", "constant"]:
    for trial in range(40):
        R = int(rng.integers(5, 900)); beta = float(rng.choice([.5, .9, .99]))
        eta = rand_schedule(R, kind, rng) if kind != "noninc" else rand_schedule(R, "noninc", rng)
        if kind in ("cosine", "step", "constant"):
            eta = m.SCHEDULES[kind](R, 1.0, float(rng.choice([1e-3, 1e-2])))
        h = L.x_minus(beta) * float(rng.uniform(.001, 1.5)) / eta.max()
        G = L.G_volterra(eta, h, beta); Ge = L.G_eff(eta, h, beta)
        s, Lm, Lp = L.c3_envelope(eta, h, beta)
        if s.size == 0 or np.any(Ge[s] <= 0):
            continue
        lr = np.log(G[s] / Ge[s]); env_cases += 1
        env_viol += np.any(lr < Lm - 1e-9) or np.any(lr > Lp + 1e-9)
report(f"C3 envelope L^- <= log(G/G_eff) <= L^+ on the overdamped non-increasing tail ({env_cases} cases)",
       env_viol == 0, f"{env_viol} violations")
info("kernel peak s*, true log(G/G_eff) at s*, envelope [L^-, L^+]; tail = s >= s_tail:")
for r in rows:
    info(f"{r[0]} kappa={r[1]:>6}: s*={r[2]:4d}  log-ratio {r[3]:+.4f}  envelope [{r[4]:+.4f}, {r[5]:+.4f}]  s_tail={r[6]}")
# G_eff sign changes: exactly #{t >= 1 : a_t > 1} (repaired C3(e)(ii)). Signs are computed in sign
# space, sign G_eff(s) = prod_{t > s} sign(1 - a_t), because the naive product underflows to 0 for
# large kappa and np.sign then hides sign changes (the review's finding on the first version).
def geff_sign_changes(eta, h, beta):
    a = h * eta / (1 - beta)
    f = np.sign(1 - a)
    sg = np.concatenate([np.cumprod(f[1:][::-1])[::-1], [1.0]])   # sign G_eff(s), s = 0..R-1
    return int(np.sum(sg[1:] != sg[:-1])), int(np.sum(a[1:] > 1)), a


for (name, P_) in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m.cosine(P_["R"], P_["e0"], P_["lo"])
    for kap in [.5 * P_["R"], .99 * P_["R"], P_["R"] + 1e-3, 1.2 * P_["R"], 2 * P_["R"]]:
        h = L.kappa_h(kap, P_["e0"], P_["R"])
        ch, cnt, a = geff_sign_changes(eta, h, .9)
        report(f"C3(e) {name} kappa={kap:.3f}: #sign changes of G_eff = #{{t >= 1: a_t > 1}}", ch == cnt,
               f"a_0 = {a[0]:.7f}, max_(t>=1) a_t = {a[1:].max():.7f}, sign changes {ch}")
badS = 0
for trial in range(300):
    R = int(rng.integers(3, 600)); beta = float(rng.choice([0.0, .5, .9]))
    eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    h = (1 - beta) * float(10 ** rng.uniform(-1, 1)) / eta.max()
    ch, cnt, _ = geff_sign_changes(eta, h, beta)
    badS += ch != cnt
report("C3(e) sign-change count of G_eff = #{t >= 1: a_t > 1}, 300 random schedules", badS == 0, f"{badS}")
# heavy-ball boundedness is NOT inherited from frozen coefficients (review counterexample, C3(e)(ii))
xs = np.tile([0.010, 3.790], 100)
pm1 = L.persistence(xs, 1.0, .9)[0]
A2 = np.array([[1 + .9 - 3.79, -.9], [1, 0]]) @ np.array([[1 + .9 - .01, -.9], [1, 0]])
report("C3(e) switched heavy ball: x alternating (0.010, 3.790) < 2(1+beta) = 3.8 is unstable", abs(pm1) > 1e60,
       f"2-step spectral radius {max(abs(np.linalg.eigvals(A2))):.2f}, |P_-1| = {abs(pm1):.1e} at R = 200")

print("=" * 100)
print("C4  terminal layer")
sand = 0; frac = 0; dec = 0; cases = 0
for trial in range(400):
    R = int(rng.integers(3, 900)); beta = float(rng.choice([.5, .9, .99]))
    kind = KINDS[trial % len(KINDS)]
    eta = rand_schedule(R, kind, rng)
    h = L.x_minus(beta) * float(rng.uniform(1e-3, 1)) / eta.max()
    G = L.G_volterra(eta, h, beta); P = L.persistence(eta, h, beta)[1:-1]
    et = L.delivered_lr(eta, beta)
    cases += 1
    sand += np.any(G < h * et * P * (1 - 1e-12)) or np.any(G > h * et * (1 + 1e-12))
    if np.all(np.diff(eta) <= 0):
        n = R - 1 - np.arange(R)
        om = (1 - beta) * et / eta
        delta = np.max(np.abs(np.diff(eta))) if R > 1 else 0
        lo1 = (1 - beta ** (n + 1)) * eta[-1] / eta
        lo2 = (1 - beta ** (n + 1)) - beta * delta / ((1 - beta) * eta)
        frac += np.any(om > 1 - beta ** (n + 1) + 1e-12) or np.any(om < np.maximum(lo1, lo2) - 1e-12)
        # decreasing on the last n steps while M_n < beta^n (schedule-only)
        xr = h * eta[::-1]
        Mn = np.concatenate([[0], np.cumsum(xr * (1 - beta ** (np.arange(R) + 1)) / (1 - beta))])
        for nn in range(1, R):
            if Mn[nn] < beta ** nn:
                s = R - 1 - nn
                if not G[s] > G[s + 1]:
                    dec += 1
                    break
            else:
                break
report("C4(b) sandwich h eta~_s P_s <= G(s) <= h eta~_s (overdamped, any schedule, 400 cases)", sand == 0, f"{sand} violations")
report("C4(c) delivered fraction bounds (non-increasing lr)", frac == 0, f"{frac} violations")
report("C4(d) G strictly decreasing on the last n steps while M_n < beta^n", dec == 0, f"{dec} violations")
for (name, P_) in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m.cosine(P_["R"], P_["e0"], P_["lo"])
    for kap in [1, 10, 30]:
        h = L.kappa_h(kap, P_["e0"], P_["R"])
        G = L.G_volterra(eta, h, .9); Ge = L.G_eff(eta, h, .9)
        xr = h * eta[::-1]; R = P_["R"]
        Mn = np.concatenate([[0], np.cumsum(xr * (1 - .9 ** (np.arange(R) + 1)) / .1)])
        nlay = max(nn for nn in range(R) if Mn[nn] < .9 ** nn)
        info(f"{name} kappa={kap}: G/G_eff at the last 1, 5, 10, 22, 50 steps = "
             + ", ".join(f"{G[R - 1 - j] / Ge[R - 1 - j]:.3f}" for j in [0, 4, 9, 21, 49])
             + f"; certified decreasing layer >= {nlay} steps; true layer {R - 1 - int(np.argmax(G))}")

print("=" * 100)
print("C5  underdamped head: negative lobes")
# invariant form and generalized eigenvalue
okF = True
for beta in [.3, .9, .99]:
    for x in np.linspace(L.x_minus(beta) * 1.001, L.x_plus(beta) * .999, 50):
        T = 1 + beta - x
        C = np.array([[T, -beta], [1, 0]]); Fm = np.array([[2, -T], [-T, 2 * beta]])
        okF &= np.abs(C.T @ Fm @ C - beta * Fm).max() < 1e-12
        S = np.array([[0, 1], [1, 0]])
        lam = np.linalg.eigvals(np.linalg.solve(Fm, S)).real
        okF &= abs(np.abs(lam).max() - 1 / (2 * np.sqrt(beta) - abs(T))) < 1e-8 * np.abs(lam).max()
        okF &= abs(np.linalg.eigvalsh(Fm).min()) > 0 and np.linalg.eigvalsh(Fm).min() > 0
report("C5 Lemma C5.3: C^T F C = beta F, F > 0, max|2QQ'|/N = 1/(2 sqrt(beta) - |T|)", okF)
viol_Q = 0; viol_neg = 0; viol_pos = 0; viol_ratio = 0; viol_pm1 = 0; viol_hm = 0; ncase = 0; table = []
for (name, P_) in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m.cosine(P_["R"], P_["e0"], P_["lo"])
    for kap in [40, 50, 100, 146, 300, 1000]:
        h = L.kappa_h(kap, P_["e0"], P_["R"])
        b = L.best_head_bound(eta, h, .9)
        G = L.G_volterra(eta, h, .9); p = L.persistence(eta, h, .9); Q = p[::-1][1:]   # Q[n], n = 0..R
        neg, pos = L.neg_pos_mass(G)
        n1 = b["n1"]; R = P_["R"]
        table.append((name, kap, n1, R - n1, b["Kstar"], int(np.nonzero(Q < 0)[0][0]) if np.any(Q < 0) else None,
                      neg / pos, b["neg_bound"] / b["pos_lower"], b["head_mass_bound"], abs(p[0]), b["P_m1_bound"]))
for trial in range(150):
    R = int(rng.integers(100, 1500)); eta = rand_schedule(R, ["noninc", "cosine"][trial % 2], rng)
    if trial % 2:
        eta = m.cosine(R, 1.0, float(rng.choice([1e-3, 1e-2])))
    h = L.x_minus(.9) * float(10 ** rng.uniform(0, 1.6)) / eta.max()
    b = L.best_head_bound(eta, h, .9)
    if b is None or b["n1"] >= R:
        continue
    ncase += 1
    G = L.G_volterra(eta, h, .9); p = L.persistence(eta, h, .9); Q = p[::-1][1:]
    neg, pos = L.neg_pos_mass(G)
    n1 = b["n1"]
    idx = b["Qidx"]; Qb = b["Qbound"]
    viol_Q += np.any(np.abs(Q[idx]) > Qb * (1 + 1e-9) + 1e-300)
    viol_neg += neg > b["neg_bound"] * (1 + 1e-9) + 1e-300
    viol_pos += np.any(Q[n1:min(R, n1 + int(b["Kstar"]) + 2) + 1] <= 0)
    viol_ratio += Q[n1] / (Q[n1 - 1] if n1 >= 1 else 1.0) < np.sqrt(.9) - 1e-12
    viol_pm1 += abs(p[0]) > b["P_m1_bound"] * (1 + 1e-9)
    viol_hm += np.abs(G[: R - n1]).sum() > b["head_mass_bound"] * (1 + 1e-9)
    viol_pos += pos < b["pos_lower"] - 1e-12
report(f"C5 |Q_n| <= envelope on the head ({ncase} random cosine / non-increasing cases + harness)", viol_Q == 0, f"{viol_Q}")
report("C5 sign persistence: Q_n > 0 for n <= n1 + K* + 1, and Q_{n1}/Q_{n1-1} >= sqrt(beta)", viol_pos == 0 and viol_ratio == 0,
       f"{viol_pos}, {viol_ratio}")
report("C5 negative mass <= bound; head mass <= bound; |P_-1| <= bound", viol_neg == 0 and viol_hm == 0 and viol_pm1 == 0,
       f"{viol_neg}, {viol_hm}, {viol_pm1}")
info("schedule kappa  n1(=tail length) head-steps K*  first-neg-n  neg/pos(true)  bound  head-mass-bound  |P_-1|  bound")
for r in table:
    info(f"{r[0]} {r[1]:>5}  {r[2]:5d} {r[3]:5d} {r[4]:4}  {str(r[5]):>5}  {r[6]:.2e}  {r[7]:.2e}  {r[8]:.2e}  {r[9]:.1e}  {r[10]:.1e}")

print("=" * 100)
print("C6  Props B and C with underdamped heads: exact on the common overdamped tail, explicit defect")
badB = 0; nB = 0; head_flip = 0; head_share = 0.0; badC = 0; nC = 0
for (name, P_) in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m.cosine(P_["R"], P_["e0"], P_["lo"]); R = P_["R"]
    for trial in range(150):
        k = int(rng.integers(2, 7))
        kap = np.sort(10 ** rng.uniform(-1, np.log10(1000 if name == "MNIST" else 300), k))
        hs = L.kappa_h(kap, P_["e0"], R)
        c = rng.uniform(.1, 3, k); lam0 = rng.uniform(.05, .7); w = rng.uniform(.3, .95)
        Gs = np.array([L.G_volterra(eta, h, .9) for h in hs])
        Pm1 = np.array([L.persistence(eta, h, .9)[0] for h in hs])
        yR = lam0 + (1 - lam0) * Pm1
        n1s = [L.tail_split(eta, h, .9) for h in hs]
        head_dirs = [i for i in range(k) if n1s[i] < R]
        epsP = max([abs(Pm1[i]) for i in head_dirs], default=0.0)
        sstar = R - min(n1s)          # T* = [sstar, R-1]
        D = (c * (yR - w)) @ Gs
        if abs(w - lam0) > (1 - lam0) * epsP:
            nB += 1
            Dt = D[sstar:]
            sg = np.sign(Dt[np.abs(Dt) > 1e-14 * np.abs(D).max()])
            ch = np.nonzero(np.diff(sg))[0]
            badB += len(ch) > 1 or (len(ch) == 1 and sg[0] < 0)
            sgall = np.sign(D[np.abs(D) > 1e-14 * np.abs(D).max()])
            if np.sum(np.diff(sgall) != 0) > 1:
                head_flip += 1
                head_share = max(head_share, np.abs(D[:sstar]).sum() / np.abs(D).sum())
        # Prop C with defect
        y0 = rng.uniform(-1, 2, k)
        lamA = rng.uniform(0, .5, R); lamB = lamA + rng.uniform(0, .5, R); dl = .3 * (rng.random(R) < .1)
        GA = Gs @ (lamB - lamA); GB = Gs @ dl
        lhs = np.sum(c * GA * GB)        # exact cross term (Thm 1(b) / C6)
        negm = np.array([L.neg_pos_mass(g) for g in Gs])
        bound = -np.sum(c * np.abs(lamB - lamA).max() * np.abs(dl).max() * negm[:, 0] * negm[:, 1])
        nC += 1
        badC += lhs < bound - 1e-15
report(f"C6/Prop B_delta: single hurts->helps crossing on T* when |w - lam0| > (1 - lam0) eps_P ({nB} spectra, "
       "kappa up to 1000 MNIST / 300 CIFAR)", badB == 0, f"{badB} violations")
info(f"spectra whose D has >1 sign change over the whole task (changes in the head): {head_flip} of {nB}; "
     f"largest share of sum|D| lying in the head among them: {head_share:.2e}")
report(f"C6/Prop C_delta: cross term >= -sum c_i |u|_inf |delta|_inf N^-_i M^+_i ({nC} cases)", badC == 0, f"{badC}")

print("=" * 100)
print("C7  T2.4 repairs (constant lr)")
okb = True
for beta in [.1, .5, .9]:
    xm, xp = L.x_minus(beta), L.x_plus(beta)
    for x in list(np.linspace(xm * 1.0001, xp * .9999, 25)) + [xp, xp * 1.0001, (xp + 2 * (1 + beta)) / 2, 2 * (1 + beta) * 1.01]:
        for R in [2, 3, 7, 40, 400]:
            G = L.G_volterra(np.ones(R), x, beta)
            if x < xp:
                phi = np.arccos((1 + beta - x) / (2 * np.sqrt(beta)))
                pred = R * phi > np.pi
            else:
                pred = R >= 2
            okb &= (G.min() < 0) == pred
            if x >= xp and R >= 2:
                okb &= np.all(np.sign(G[::-1]) == (-1) ** np.arange(R))
report("C7 T2.4(b'): x in (x_-, x_+): negative entry iff R phi > pi; x >= x_+: strictly alternating signs "
       "(stable iff x < 2(1+beta))", okb)


def proj_capped(y, B):
    lo, hi = y.min() - 1, y.max()
    for _ in range(200):
        tau = (lo + hi) / 2
        if np.clip(y - tau, 0, 1).sum() > B:
            lo = tau
        else:
            hi = tau
    return np.clip(y - (lo + hi) / 2, 0, 1)


def fista(G, yfree, c, w, B, iters=4000):
    R = len(G); Lc = c * G @ G
    lam = proj_capped(np.full(R, B / R), B); z = lam.copy(); t = 1.0
    for _ in range(iters):
        grad = c * (yfree + G @ z - w) * G
        new = proj_capped(z - grad / Lc, B)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = new + (t - 1) / tn * (new - lam); lam, t = new, tn
    return lam


def knapsack(G, B):
    k = int(np.floor(B)); order = np.argsort(-G)
    lam = np.zeros(len(G)); lam[order[:k]] = 1
    if B > k:
        lam[order[k]] = B - k
    return lam


R = 1200; eta = np.full(R, .01); h = L.kappa_h(10, .01, R)
G = L.G_volterra(eta, h, .9); yfree = m.simulate(np.zeros(R), eta, h, -3.0, 0.0, .9)
N = int(np.sum(G > G[-1]))
res = []
for B in [272.5, 273.0, 273.5, 0.5, 100.25]:
    lk = knapsack(G, B); lf = fista(G, yfree, 1.0, .99, B)
    F = lambda l: .5 * (yfree + G @ l - .99) ** 2
    nondec = np.all(np.diff(lk) >= -1e-12)
    crit = (np.floor(B) > N) or N == 0
    res.append((B, nondec, crit, F(lf) - F(lk), np.abs(lf - lk).max()))
okc = all(r[1] == r[2] and r[3] > -1e-12 for r in res)
report(f"C7 T2.4(c'): review counterexample (N = {N}); optimum non-decreasing iff floor(B) > N or N = 0", okc,
       "; ".join(f"B={r[0]}: nondec={r[1]} crit={r[2]} F(fista)-F(knap)={r[3]:.1e} |dlam|={r[4]:.1e}" for r in res))
badc = 0
for trial in range(200):
    R = int(rng.integers(10, 200)); beta = float(rng.choice([.5, .9]))
    kind = ["constant", "reversed_cosine", "cosine", "warmup_cosine"][trial % 4]
    eta = m.SCHEDULES[kind](R, 1.0, float(rng.choice([1e-3, 1e-2])))
    h = L.x_minus(beta) * float(rng.uniform(.01, 1)) / eta.max()
    G = L.G_volterra(eta, h, beta)
    dG = np.sign(np.diff(G))
    if np.sum(dG[1:] != dG[:-1]) > 1 or len(np.unique(G)) < R:
        continue           # (c') needs a unimodal kernel without ties
    N = int(np.sum(G > G[-1])); B = float(rng.uniform(.1, R - .1))
    lk = knapsack(G, B)
    badc += (np.all(np.diff(lk) >= -1e-12)) != ((np.floor(B) > N) or N == 0)
report("C7 T2.4(c') criterion on 200 random unimodal tie-free kernels (constant/cosine/warmup/reversed)", badc == 0, f"{badc}")

print("=" * 100)
print("C8  T2.5 repaired: schedule-only condition (SC) implies a unimodal kernel")


def sc_holds(eta, h, beta):
    """(SC) of Theorem C8, computed from the schedule only."""
    R = len(eta)
    fail = 1 / eta[1:] - 1 / eta[:-1] > h / (1 - beta)      # index s = 1..R-1
    Fs = np.nonzero(fail)[0] + 1
    if Fs.size == 0:
        return True, 0
    if np.any(np.diff(Fs) != 1):
        return False, None
    nb = R - 1 - Fs[-1]
    if nb == 0:
        return True, 0
    if np.any(np.diff(eta[R - 1 - nb:]) > 0):
        return False, None
    xr = h * eta[::-1]
    Mnb = np.sum(xr[:nb] * (1 - beta ** (np.arange(nb) + 1)) / (1 - beta))
    return bool(Mnb <= beta ** nb), nb


def unimodal(G):
    G = G[G > 1e-250 * G.max()]          # drop entries lost to underflow (exact zeros in floating point)
    d = np.diff(G)
    up = d > 0
    # strictly increasing then non-increasing
    k = np.argmax(~up) if np.any(~up) else len(up)
    return not np.any(up[k:])


bad8 = 0; n8 = 0; non_sc = 0; non_sc_uni = 0
for trial in range(600):
    R = int(rng.integers(3, 900)); beta = float(rng.choice([0.0, .5, .9, .99]))
    kind = KINDS[trial % len(KINDS)]
    eta = rand_schedule(R, kind, rng)
    xm = L.x_minus(beta) if beta > 0 else .999
    h = xm * float(10 ** rng.uniform(-4, 0)) / eta.max()
    if h * eta.max() / (1 - beta) >= 1:
        continue
    G = L.G_volterra(eta, h, beta)
    ok, nb = sc_holds(eta, h, beta)
    if ok:
        n8 += 1
        bad8 += not unimodal(G)
    else:
        non_sc += 1
        non_sc_uni += unimodal(G)
report(f"C8 (SC) => unimodal ({n8} random schedules incl. arbitrary/step/smooth, beta in {{0,.5,.9,.99}})", bad8 == 0, f"{bad8}")
info(f"cases failing (SC): {non_sc}, of which unimodal anyway: {non_sc_uni}")
for (name, P_) in [("MNIST", MN), ("CIFAR", CF)]:
    for sched in ["cosine", "warmup_cosine", "reversed_cosine"]:
        eta = m.SCHEDULES[sched](P_["R"], P_["e0"], P_["lo"])
        kmax = L.x_minus(.9) / (L.kappa_h(1, P_["e0"], P_["R"]) * eta.max())
        ks = np.concatenate([np.geomspace(.003, kmax, 400), [kmax]])
        scs = [sc_holds(eta, L.kappa_h(k, P_["e0"], P_["R"]), .9)[0] for k in ks]
        unis = [unimodal(L.G_volterra(eta, L.kappa_h(k, P_["e0"], P_["R"]), .9)) for k in ks]
        peaks0 = [int(np.argmax(L.G_volterra(eta, L.kappa_h(k, P_["e0"], P_["R"]), .9)) == 0) for k in ks]
        dp = 1 / eta[1:] - 1 / eta[:-1]
        k_ = int(np.argmax(dp)); qc = np.all(np.diff(dp[:k_ + 1]) >= 0) and np.all(np.diff(dp[k_:]) <= 0)
        info(f"{name} {sched}: 1/eta_s - 1/eta_(s-1) quasi-concave in s (failing sets are intervals for every h): {qc}")
        report(f"C8 {name} {sched}: overdamped kappa in [0.003, {kmax:.1f}] ({len(ks)} values): (SC) holds in "
               f"{sum(scs)}/{len(ks)}, unimodal in {sum(unis)}/{len(ks)}; peak at s=0 in {sum(peaks0)}", all(unis) and all(
                   (not s) or u for s, u in zip(scs, unis)))
# Lemma U directly: transitions of z
badU = 0
for trial in range(300):
    R = int(rng.integers(3, 500)); beta = float(rng.choice([.5, .9, .99]))
    eta = rand_schedule(R, KINDS[trial % len(KINDS)], rng)
    h = L.x_minus(beta) * float(rng.uniform(.001, 1)) / eta.max()
    G = L.G_volterra(eta, h, beta); V = G[::-1]; Q = L.persistence(eta, h, beta)[1:-1][::-1]
    xr = h * eta[::-1]; a = xr / (1 - beta)
    z = np.concatenate([[0], (1 - beta) * V[:-1] / (Q[1:] * xr[1:])])
    for n in range(R - 1):
        hold = xr[n + 1] * (1 - a[n]) <= xr[n]
        if hold and z[n] > 1 and not z[n + 1] > 1:
            badU += 1
        if (not hold) and z[n] <= 1 and not z[n + 1] < 1:
            badU += 1
report("C8 Lemma U: rising propagates through holding steps, falling through failing steps (300 cases)", badU == 0, f"{badU}")

print("=" * 100)
print("ALL PASS" if ALL_OK else "SOME CHECKS FAILED")
sys.exit(0 if ALL_OK else 1)
