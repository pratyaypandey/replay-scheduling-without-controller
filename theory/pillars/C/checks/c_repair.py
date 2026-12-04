"""Checks for the repairs made after the adversarial review (pillars/C/REVIEW.md); THM.md section 8.
Run from theory:  python3 pillars/C/checks/c_repair.py   (a few seconds, seed 20261119)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c_lib as L  # noqa: E402
import model as m  # noqa: E402

rng = np.random.default_rng(20261119)
ALL_OK = True


def report(name, ok, detail=""):
    global ALL_OK
    ALL_OK &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def info(s):
    print("       " + s)


def rand_eta(R, rng):
    k = rng.integers(3)
    if k == 0:
        return np.sort(rng.uniform(.05, 1, R))[::-1].copy()
    if k == 1:
        return rng.uniform(.05, 1, R)
    return m.cosine(R, 1.0, float(rng.choice([1e-3, 1e-2])))


# ---------------------------------------------------------------- R1: beta = 0 boundary of (OD-tail)
G = L.G_volterra(np.array([.5, 1.0, .3]), 1.0, 0.0); P = L.persistence(np.array([.5, 1.0, .3]), 1.0, 0.0)
report("R1 review counterexample beta = 0, x = (0.5, 1, 0.3): G(0) = 0, P_-1 = P_0 = 0 (old (OD-tail) too weak)",
       abs(G[0]) < 1e-15 and abs(P[0]) < 1e-15 and abs(P[1]) < 1e-15, f"G = {np.round(G, 12)}")
viol = 0; tp2 = 0
for trial in range(400):
    R = int(rng.integers(3, 400)); eta = rand_eta(R, rng)
    X = float(rng.choice([.999999, .99, .5, .01]))           # beta = 0 with X < 1 (repaired assumption)
    h = X / eta.max()
    G = L.G_volterra(eta, h, 0.0); p = L.persistence(eta, h, 0.0)
    viol += not (G.min() > 0 and p[:-1].min() > 0 and np.all(np.diff(p[:-1]) > 0))
    G1 = L.G_volterra(eta, h * rng.uniform(.01, .99), 0.0)
    keep = (G > 1e-250) & (G1 > 1e-250)
    rt = G[keep] / G1[keep]
    tp2 += np.any(np.diff(rt) <= -1e-12 * rt[:-1])
report("R1 beta = 0, max x_t = X < 1: G > 0, 0 < P strictly increasing (400 random)", viol == 0, f"{viol}")
report("R1 beta = 0, X < 1: TP2 (Prop A) holds (400 random)", tp2 == 0, f"{tp2}")
viol = 0
for trial in range(400):
    R = int(rng.integers(3, 400)); eta = rand_eta(R, rng); beta = float(rng.uniform(1e-3, .999))
    h = L.x_minus(beta) / eta.max()                            # x_- attained exactly
    G = L.G_volterra(eta, h, beta)
    viol += not (G.min() > 0)
report("R1 beta in (0,1), max x_t = x_- attained: G > 0 (400 random)", viol == 0, f"{viol}")

# ---------------------------------------------------------------- R4: C4(d) L >= 1 needs xr_0 < beta
beta = .1; R = 50
G = L.G_volterra(np.full(R, .4), 1.0, beta)
report("R4 review counterexample beta = 0.1, constant x = 0.4 <= x_- = 0.4675: G(R-2) < G(R-1) (no decreasing layer)",
       G[-2] < G[-1] and .4 <= L.x_minus(beta), f"G(R-2)/G(R-1) = {G[-2] / G[-1]:.3f}")
bad = 0; mism = 0; n = 0
for trial in range(600):
    R = int(rng.integers(3, 300)); beta = float(rng.uniform(.001, .999))
    eta = np.sort(rng.uniform(.05, 1, R))[::-1].copy()
    h = L.x_minus(beta) * float(rng.uniform(.01, 1)) / eta.max()
    G = L.G_volterra(eta, h, beta); x0 = h * eta[-1]
    n += 1
    if x0 < beta:
        bad += not G[-2] > G[-1]                               # L >= 1 => last step strictly decreasing
    # exact criterion for the last step (C4(a)): G(R-2) > G(R-1) iff eta_{R-2}(1 - x_{R-1}) + beta eta_{R-1} > eta_{R-1}
    mism += (G[-2] > G[-1]) != (eta[-2] * (1 - x0) + beta * eta[-1] > eta[-1])
report("R4 xr_0 < beta => G(R-2) > G(R-1) (600 random, beta in (0,1), non-increasing lr, (OD))", bad == 0, f"{bad}")
report("R4 exact last-step criterion from C4(a)", mism == 0, f"{mism}")
bs = np.linspace(.01, .99, 99)
report("R4 x_- < beta iff beta > 1/4", np.all((L.x_minus(bs) < bs) == (bs > .25)))

# ---------------------------------------------------------------- R5: C6(B'_delta) needs eps_P < 1
beta = .9; eta = np.array([3.5, 3.5, .002]); hs = np.array([1.0, 7e-4]); c = np.array([1.0, 1.0]); lam0 = .95; w = .5
Pm1 = np.array([L.persistence(eta, h, beta)[0] for h in hs]); epsP = abs(Pm1[0])
Gs = np.array([L.G_volterra(eta, h, beta) for h in hs])


def Dfun(l0):
    yR = np.array([m.simulate(np.full(3, l0), eta, h, 1.0, 0.0, beta) for h in hs])
    return (c * (yR - w)) @ Gs


dD = (Dfun(lam0 + 1e-6) - Dfun(lam0 - 1e-6)) / 2e-6
ana = (c * (1 - Pm1)) @ Gs
n1s = [L.tail_split(eta, h, beta) for h in hs]; sstar = 3 - min(n1s)
report("R5 review counterexample: margin holds, eps_P = 3.10 > 1, dD/dlam0 < 0 on T*",
       abs(w - lam0) > (1 - lam0) * epsP and dD[sstar:].min() < 0 and np.allclose(dD, ana, atol=1e-7),
       f"P_-1 = {np.round(Pm1, 4)}, T* = [{sstar}, 2], dD/dlam0 = {np.round(dD, 5)}")
bad = 0; nb = 0
for trial in range(300):
    R = int(rng.integers(10, 400)); eta = m.cosine(R, 1.0, float(rng.choice([1e-3, 1e-2])))
    k = int(rng.integers(2, 6))
    hs = np.sort(L.x_minus(.9) * 10 ** rng.uniform(-2, 2.5, k)) / eta.max()
    hs = hs[hs * eta.max() < 3.7]
    if hs.size == 0:
        continue
    c = rng.uniform(.1, 3, hs.size)
    Pm1 = np.array([L.persistence(eta, h, .9)[0] for h in hs])
    head = [i for i, h in enumerate(hs) if L.tail_split(eta, h, .9) < R]
    epsP = max([abs(Pm1[i]) for i in head], default=0.0)
    if epsP >= 1:
        continue
    sstar = R - min(L.tail_split(eta, h, .9) for h in hs)
    Gs = np.array([L.G_volterra(eta, h, .9) for h in hs])
    nb += 1
    bad += np.any(((c * (1 - Pm1)) @ Gs)[sstar:] <= 0)
report(f"R5 eps_P < 1 => dD/dlam0 > 0 on T* ({nb} random cosine spectra with heads)", bad == 0, f"{bad}")

# ---------------------------------------------------------------- R6: C7(b) budget convention
# Under sum lam = B (T2's (B)) the criterion holds (c_check.py). Under sum lam <= B with negative G
# entries an LP need not use the whole budget; show one instance.
G = np.array([-.5, .2, 1.0, .4, -.3])                      # strictly unimodal, tie-free, G(0) < G(R-1) < 0
B = 4.5
lam_eq = np.zeros(5); order = np.argsort(-G); lam_eq[order[:4]] = 1; lam_eq[order[4]] = .5
lam_le = (G > 0).astype(float)                              # LP optimum of max <G, lam>, sum <= B, 0 <= lam <= 1
N = int(np.sum(G > G[-1]))
report("R6 sum lam <= B with a negative kernel entry: optimum leaves budget unused, criterion floor(B) > N "
       "does not decide it", (np.floor(B) > N) and np.all(np.diff(lam_eq) >= 0) and not np.all(np.diff(lam_le) >= 0) and lam_le.sum() < B,
       f"N = {N}, floor(B) = 4, lam(<=) = {lam_le}, lam(=) = {lam_eq}")

# ---------------------------------------------------------------- R7: section 5 numbers
MN = dict(e0=.01, R=1200, lo=1e-4); CF = dict(e0=.1, R=500, lo=1e-4)
eta = m.cosine(1200, .01, 1e-4)
rows = []
for kap in [50, 100, 122, 123, 130, 146]:
    h = L.kappa_h(kap, .01, 1200); s_tail = 1200 - L.tail_split(eta, h, .9)
    rows.append((kap, s_tail))
info("MNIST tail start sigma(h) for kappa (window j covers steps 100(j-1)..100j-1): " +
     ", ".join(f"{k}: {s}" for k, s in rows))
ks = np.linspace(50, 146, 400)
st = np.array([1200 - L.tail_split(eta, L.kappa_h(k, .01, 1200), .9) for k in ks])
k9 = ks[st <= 800].max()
report("R7 windows 10-12 lie in the common tail on the whole band [50, 146]; window 9 only for kappa <~ 122",
       st.max() <= 900 and st.min() <= 800 and 120 < k9 < 124, f"max tail start {st.max()}, window 9 covered up to kappa = {k9:.1f}")
for (name, P_, klo, khi) in [("MNIST", MN, 31.7, 50), ("MNIST", MN, 50, 1000), ("CIFAR", CF, 13.3, 40), ("CIFAR", CF, 40, 300)]:
    e = m.cosine(P_["R"], P_["e0"], P_["lo"])
    vals = [abs(L.persistence(e, L.kappa_h(k, P_["e0"], P_["R"]), .9)[0]) for k in np.geomspace(klo, khi, 300)]
    info(f"{name} kappa in [{klo}, {khi}] (head nonempty): max |P_-1| = {max(vals):.2e}")

print("=" * 100)
print("ALL PASS" if ALL_OK else "SOME CHECKS FAILED")
sys.exit(0 if ALL_OK else 1)
