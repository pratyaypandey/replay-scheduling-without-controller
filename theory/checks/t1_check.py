"""Numerical checks for T1 (theory/T1.md). Run: theory/python3 checks/t1_check.py
from theory/. Every printed 'max err' is an identity that the proof says is exact."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import model as m

rng = np.random.default_rng(0)
ok = True


def report(name, err, tol):
    global ok
    flag = "PASS" if err <= tol else "FAIL"
    ok &= err <= tol
    print(f"[{flag}] {name}: {err:.3e} (tol {tol:.0e})")


# ---------- T1(a): affine identity and gradient, momentum 0.9, cosine with floor ----------
R = 400
eta = m.cosine(R, .01, 1e-4)
hs = m.kappa_to_h(np.geomspace(1, 2000, 12), .01, R)
c = rng.uniform(.1, 2, hs.size)
y0 = rng.uniform(.5, 1.2, hs.size)
w = .6
lam = rng.uniform(0, 1, R)
Gs = np.array([m.G(eta, h) for h in hs])
free = m.simulate_vec(np.zeros(R), eta, hs, y0)
yR = m.simulate_vec(lam, eta, hs, y0)
report("T1a affine: y_R = y_free + G lam", np.max(np.abs(yR - (free + Gs @ lam))), 1e-12)
# G independent of initial state
G_alt = np.array([(m.simulate(lam + np.eye(R)[37] * 1e-6, eta, h, 5.0, 3.0) - m.simulate(lam, eta, h, 5.0, 3.0)) / 1e-6 for h in hs])
report("T1a G independent of (y0,u0) [fd at s=37]", np.max(np.abs(G_alt - Gs[:, 37])), 1e-8)
# exact quadratic expansion of F
delta = rng.normal(0, .3, R)
F0 = m.F(yR, c, w)
F1 = m.F(m.simulate_vec(lam + delta, eta, hs, y0), c, w)
grad = (c * (yR - w)) @ Gs
quad = .5 * np.sum(c * (Gs @ delta) ** 2)
report("T1a F(lam+d) = F + grad.d + 1/2 sum c (G.d)^2", abs(F1 - F0 - grad @ delta - quad), 1e-12)

# ---------- T1(b): beta = 0 closed form ----------
for h in hs[[0, 5, 11]]:
    g0 = m.G(eta, h, beta=0)
    closed = np.array([h * eta[s] * np.prod(1 - eta[s + 1:] * h) for s in range(R)])
    report(f"T1b beta=0 closed form h*eta0={h*.01:.2e}", np.max(np.abs(g0 - closed)) / np.max(closed), 1e-12)


# ---------- Corollary: continuum kernel, limit, and peak ----------
def K_cont(u, kappa, eps=0.0):
    """kappa * eta_hat(u) * exp(-kappa * int_u^1 eta_hat), eta_hat = eps + (1-eps)(1+cos pi u)/2."""
    eh = eps + (1 - eps) * (1 + np.cos(np.pi * u)) / 2
    I = eps * (1 - u) + (1 - eps) * ((1 - u) / 2 - np.sin(np.pi * u) / (2 * np.pi))
    return kappa * eh * np.exp(-kappa * I)


def peak_formula(kappa):
    # tan(pi u/2) (1 + tan^2(pi u/2)) = kappa / pi
    t = np.roots([1, 0, 1, -kappa / np.pi])
    t = t[np.abs(t.imag) < 1e-9].real.max()
    return 2 / np.pi * np.arctan(t)


print("\nContinuum limit, beta = 0, no floor: sup_s |R G(s) - K(s/(R-1))| / max K")
for kappa in (10, 100, 1000):
    for R_ in (500, 2000, 8000):
        e = m.cosine(R_, 1.0, 0.0)
        h = kappa / R_
        u = np.arange(R_) / (R_ - 1)
        g = m.G(e, h, beta=0) * R_
        Kc = K_cont(u, kappa)
        print(f"  kappa={kappa:5d} R={R_:5d}  rel sup err={np.max(np.abs(g - Kc)) / Kc.max():.2e}   R*err={R_*np.max(np.abs(g - Kc)) / Kc.max():.2f}")

print("\nPeak location: formula vs discrete argmax")
print("  kappa   formula  beta0/noFloor(R=8000)  beta.9/eff-lr(R=8000)")
for kappa in (3, 10, 30, 100, 300, 1000):
    R_ = 8000
    e = m.cosine(R_, 1.0, 0.0)
    u0 = np.argmax(m.G(e, kappa / R_, beta=0)) / (R_ - 1)
    u9 = np.argmax(m.G(e, kappa * .1 / R_, beta=.9)) / (R_ - 1)
    pf = peak_formula(kappa)
    print(f"  {kappa:5d}   {pf:.4f}   {u0:.4f}   {u9:.4f}")
    if kappa <= 300:
        report(f"   peak formula vs beta=0 discrete, kappa={kappa}", abs(pf - u0), 2e-3)

print("\nMomentum vs effective-lr beta=0 kernel (same kappa = h eta0 R/(1-beta)), MNIST schedule R=1200:")
for kappa in (10, 100, 1000):
    e = m.cosine(1200, .01, 1e-4)
    g9 = m.G(e, m.kappa_to_h(kappa, .01, 1200, .9), .9)
    g0 = m.G(e / .1, m.kappa_to_h(kappa, .01, 1200, .9), 0)  # eta/(1-beta), beta = 0
    print(f"  kappa={kappa:5d}  rel sup diff = {np.max(np.abs(g9 - g0)) / g0.max():.3e}   "
          f"peak window (12) beta.9={m.windows(g9, 12).argmax() + 1}  beta0-eff={m.windows(g0, 12).argmax() + 1}")

# ---------- regimes ----------
# beta = 0: monotone regime  eta_t h < 1 for all t  (kernel positive, proved)
# beta = 0.9: overdamped regime eta_t h <= (1 - sqrt(beta))^2 for all t (numerical claims only)
OD = (1 - np.sqrt(.9)) ** 2
SETTINGS = (("MNIST", .01, 1200), ("CIFAR", .1, 500))


def kappa_max(beta, hi, R):
    """largest kappa (= h eta0 R/(1-beta)) inside the regime."""
    lim = 1.0 if beta == 0 else OD
    return lim / hi * hi * R / (1 - beta) if beta == 0 else OD * R / (1 - beta)


def eta_for(beta, hi, R):
    e = m.cosine(R, hi, 1e-4)
    return e / (1 - .9) if beta == 0 else e  # beta=0 runs use the effective lr eta/(1-0.9)


print("\nRegime limits on kappa (= h eta0 R / (1-beta)):")
for name, hi, R_ in SETTINGS:
    print(f"  {name}: beta=0 monotone kappa < {R_:.0f};  beta=0.9 overdamped kappa <= {OD * R_ / .1:.1f}")


def tp2_check(beta, name, hi, R_, kap):
    e = eta_for(beta, hi, R_)
    Hs = m.kappa_to_h(kap, hi, R_, .9)
    Gm = np.array([m.G(e, h, beta) for h in Hs])
    mn = Gm.min()
    if mn <= 0:
        return mn, np.nan
    ratio = Gm[:, 1:] / Gm[:, :-1]
    return mn, np.min(np.diff(ratio, axis=0) / np.abs(ratio[:-1]))


print("\nProp A: G_h(s) > 0 and G_h(s+1)/G_h(s) nondecreasing in h (TP2)")
for beta in (0.0, 0.9):
    for name, hi, R_ in SETTINGS:
        kin = np.geomspace(.3, (.5 * R_ if beta == 0 else .999 * OD * R_ / .1), 60)
        mn, mono = tp2_check(beta, name, hi, R_, kin)
        good = mn > 0 and mono >= -1e-10
        tag = "proved" if beta == 0 else "numerical"
        print(f"  beta={beta} {name} inside regime ({tag}): min G={mn:.3e}, min rel ratio increment={mono:.3e} -> {'holds' if good else 'VIOLATED'}")
        if beta == 0:
            report(f"  Prop A beta=0 {name} inside regime", 0 if good else 1, 0)
        kout = np.geomspace(.3, 3000, 60)
        mn, mono = tp2_check(beta, name, hi, R_, kout)
        print(f"  beta={beta} {name} kappa up to 3000 (outside regime): min G={mn:.3e}, TP2 {'holds' if (mn > 0 and mono >= -1e-10) else 'fails'}")

print("\nProp B: constant base lam0, y0 = 1 in every direction: sign changes of dF/dlam_s")
for beta in (0.0, 0.9):
    for inside in (True, False):
        worst, order_ok, n = 0, True, 0
        for trial in range(300):
            name, hi, R_ = SETTINGS[trial % 2]
            e = eta_for(beta, hi, R_)
            top = (.999 * R_ if beta == 0 else .999 * OD * R_ / .1) if inside else 3000
            d = rng.integers(2, 8)
            Hs = m.kappa_to_h(np.exp(rng.uniform(np.log(.3), np.log(top), d)), hi, R_, .9)
            cc = rng.uniform(.01, 1, d)
            lam0, ww = rng.uniform(.05, .7), rng.uniform(.5, .9)
            Gm = np.array([m.G(e, h, beta) for h in Hs])
            y = m.simulate_vec(np.full(R_, lam0), e, Hs, np.ones(d), beta)
            dF = (cc * (y - ww)) @ Gm
            sg = np.sign(dF[np.abs(dF) > 1e-12 * np.abs(dF).max()])
            ch = np.count_nonzero(np.diff(sg))
            worst = max(worst, ch)
            order_ok &= not (ch >= 1 and sg[0] < 0)
        where = "inside regime" if inside else "kappa up to 3000"
        print(f"  beta={beta} {where}: max sign changes over 300 spectra = {worst}; first sign is 'hurts' whenever it changes = {order_ok}")
        if beta == 0 and inside:
            report("  Prop B beta=0 inside regime: <= 1 sign change, hurts->helps", int(worst > 1 or not order_ok), 0)

print("\nProp C: window loss-response nondecreasing in the base schedule whenever all G_i >= 0")
for inside in (True, False):
    viol = checked = 0
    for trial in range(200):
        e = m.cosine(1200, .01, 1e-4)
        top = .999 * OD * 1200 / .1 if inside else 3000
        Hs = m.kappa_to_h(np.exp(rng.uniform(0, np.log(top), 5)), .01, 1200)
        Gm = np.array([m.G(e, h) for h in Hs])
        cc, y0r = rng.uniform(.01, 1, 5), rng.uniform(0, 1.5, 5)
        b1 = rng.uniform(0, .6, 1200)
        b2 = b1 + rng.uniform(0, .3, 1200)
        k = rng.integers(12)
        resp = [m.F(m.simulate_vec(m.window(1200, 12, k, b), e, Hs, y0r), cc, .7) - m.F(m.simulate_vec(b, e, Hs, y0r), cc, .7) for b in (b1, b2)]
        v = resp[1] < resp[0] - 1e-12
        if Gm.min() >= 0:
            checked += 1
            viol += v
        elif v:
            print(f"    (outside: violation with min G = {Gm.min():.2e})")
    print(f"  beta=0.9 {'inside overdamped regime' if inside else 'kappa up to 3000'}: trials with all G>=0: {checked}, violations among them: {viol}")
    report(f"  Prop C violations when G>=0 ({'inside' if inside else 'wide'})", viol, 0)

print("\nALL EXACT CHECKS PASS" if ok else "\nSOME CHECK FAILED")
