"""Repair checks for T6 after the adversarial review (theory/review/T6-REVIEW.md).
Run from theory/:  python3 checks/t6_repair.py
'[PASS]/[FAIL]' lines are identities or inequalities T6 states as proved, or the existence of a stated
counterexample. Everything else is printed numbers that T6 quotes (scope notes, the uniqueness
threshold scan, the P1 robustness tables)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import model as m
import t6_lib as L

rng = np.random.default_rng(6)
ok = True


def report(name, err, tol):
    global ok
    flag = "PASS" if err <= tol else "FAIL"
    ok &= bool(err <= tol)
    print(f"[{flag}] {name}: {err:.3e} (tol {tol:.0e})")


def cos_noflor(R, eta0=1.0):
    return m.cosine(R, eta0, 0.0)


# ---------- vectorised commuting directions (normalised y, u) ----------
def sim_dirs(ho, hn, lam, eta, beta, y0=1.0):
    ho = np.asarray(ho, float); hn = np.asarray(hn, float)
    y = np.full(ho.shape, y0); u = np.zeros(ho.shape)
    for t in range(len(eta)):
        u = beta * u + (hn + lam[t] * (ho - hn)) * y - lam[t] * ho
        y = y - eta[t] * u
    return y


def F_dirs(ho, hn, D2, w, lam, eta, beta):
    ho = np.asarray(ho, float); hn = np.asarray(hn, float)
    y = sim_dirs(ho, hn, lam, eta, beta)
    return np.sum(.5 * D2 * (w * ho * (y - 1) ** 2 + (1 - w) * hn * y ** 2))


def window_resp(ho, hn, D2, w, base, eta, beta, W, amp=.3):
    R = len(eta); lam0 = np.full(R, base); F0 = F_dirs(ho, hn, D2, w, lam0, eta, beta)
    return np.array([F_dirs(ho, hn, D2, w, m.window(R, W, k, lam0, amp), eta, beta) - F0 for k in range(W)])


# =====================================================================================
print("== 6.1(b): the split is exact but mu-dependent, and its terms can dwarf D ==")
R, d = 120, 4
eta = m.cosine(R, 1.0, .01)
lamw = np.where((np.arange(R) >= 60) & (np.arange(R) < 72), .6, .3)
sp = np.array([2., 1., .5, .2]) * .45
for name, ho, hn in (("h_o = 50 h_n", sp, sp / 50), ("h_o = h_n/50", sp / 50, sp),
                     ("h_o = 1000 h_n", sp, sp / 1000), ("h_o = h_n/1000", sp / 1000, sp)):
    for beta in (0.0, .9):
        e_ = eta if beta == 0 else eta * .1
        Ho, Hn = np.diag(ho), np.diag(hn)
        a = rng.normal(size=d); b = rng.normal(size=d)
        Ds = {}
        for mu in (0.0, .3, .5):
            k = L.kernel(lamw, e_, Ho, Hn, a, b, a.copy(), None, beta, .8, mu)
            M = np.abs(k["D"]).max()
            Ds[mu] = k
            print(f"   {name} beta={beta} mu={mu}: max|D_T0|, max|D_X|, max|D_C| / max|D| = "
                  f"{np.abs(k['DT0']).max() / M:7.1f} {np.abs(k['DX']).max() / M:7.1f} {np.abs(k['DC']).max() / M:7.1f}")
        report(f"   6.1(b) {name} beta={beta}: D is the same for mu = 0, 0.3, 0.5 (rel)",
               max(np.abs(Ds[x]["D"] - Ds[0.0]["D"]).max() for x in (.3, .5)) / np.abs(Ds[0.0]["D"]).max(), 1e-12)
        report(f"   6.1(b) {name} beta={beta}: D = D_T0 + D_X + D_C at mu = 0.3 (rel)",
               np.abs(Ds[.3]["D"] - Ds[.3]["DT0"] - Ds[.3]["DX"] - Ds[.3]["DC"]).max() / np.abs(Ds[.3]["D"]).max(), 1e-11)

# =====================================================================================
print("\n== 6.1(d): product form without division; several directions can change sign ==")


def wen_form(lam, eta, ho, hn, x0, w):
    ht = hn[None, :] + lam[:, None] * (ho - hn)[None, :]
    fac = 1 - eta[:, None] * ht
    Pi = np.prod(fac, axis=0); hw = w * ho + (1 - w) * hn
    out = np.zeros(len(eta))
    for s in range(len(eta)):
        excl = np.prod(np.delete(fac, s, axis=0), axis=0)
        out[s] = -eta[s] * np.sum((ho - hn) * hw * x0 ** 2 * Pi * excl)
    return out


# degenerate case: eta_s h_s = 1 at one step (the old division form is 0/0 there)
R = 40; eta = m.cosine(R, .8, .01); ho = np.array([.6, 1.2, .3]); hn = np.array([1.4, .2, .9])
lam = np.full(R, .5); eta = eta.copy(); eta[7] = 1.0 / (hn[0] + .5 * (ho[0] - hn[0]))   # eta_7 h_{7,0} = 1
a = rng.normal(size=3); x0 = rng.normal(size=3)
k = L.kernel(lam, eta, np.diag(ho), np.diag(hn), a, a.copy(), a + x0, None, 0.0, .6)
report("6.1(d) product form = costate kernel, with eta_s h_s = 1 at one step (rel)",
       np.abs(k["D"] - wen_form(lam, eta, ho, hn, x0, .6)).max() / np.abs(k["D"]).max(), 1e-9)
# reviewer's example: two directions with opposite delta, eta h < 1, D changes sign
R = 30; eta = cos_noflor(R); ho = np.array([2.7, .01]); hn = np.array([.1, .2]); x0 = np.array([1.0, 5.29e-9])
lam = np.full(R, .3)
k = L.kernel(lam, eta, np.diag(ho), np.diag(hn), np.zeros(2), np.zeros(2), x0, None, 0.0, .5)
Dd = k["D"][:-1]   # eta_{R-1} = 0
sg = np.sign(Dd); ch = np.where(sg[1:] != sg[:-1])[0]
print(f"   two directions, delta = {ho - hn}, max eta h = {np.max(eta[:, None] * (hn + .3 * (ho - hn))):.2f}: "
      f"D(s) sign changes after s = {ch.tolist()} (start {'+' if sg[0] > 0 else '-'})")
report("6.1(d) multi-direction curvature-only kernel changes sign inside eta h < 1", float(len(ch) < 1), 0)

# =====================================================================================
print("\n== 6.3(c): base 0 and 1 are excluded ==")
for lam0 in (0.0, 1.0):
    kn, rho = 10., 5.; ko = rho * kn; kl = kn + lam0 * (ko - kn); psi = 1 - kl / ko
    r = L.peak_general(kl, psi, n=200001)[0]
    print(f"   lam0={lam0}: U(k_n)={L.U_peak(kn):.4f} U(k_lam)={L.U_peak(kl):.4f} U(k_o)={L.U_peak(ko):.4f} u*={r:.4f}")

# =====================================================================================
print("\n== 6.3(e): uniqueness threshold ==")


def Psi(u, kl):
    """Critical points of K solve psi = Psi(u; kl) := (1 - kl/L(u)) / E(u)  (L(u) = pi t (1+t^2))."""
    t = np.tan(np.pi * u / 2)
    return (1 - kl / (np.pi * t * (1 + t * t))) * np.exp(kl * L.tau(u))


u = np.linspace(1e-6, 1 - 1e-3, 400001)
print("   For fixed kappa_lam the number of critical points at psi is the number of solutions of Psi(u) = psi;")
print("   Psi runs from -inf (u -> 0) to e^{kl/2} (u -> 1). Non-uniqueness <=> psi strictly between a local min")
print("   and a local max value of Psi. Scan of the largest local-max value M(kl):")
best = (-np.inf, None)
rows = []
for kl in np.concatenate([np.geomspace(.1, 6, 40), np.arange(6, 12.0001, .005), np.geomspace(12, 1000, 60)]):
    P = Psi(u, kl); dP = np.diff(P)
    imax = np.where((dP[:-1] > 0) & (dP[1:] <= 0))[0] + 1
    imin = np.where((dP[:-1] < 0) & (dP[1:] >= 0))[0] + 1
    if len(imax) and len(imin):
        Mx = P[imax].max(); mn = P[imin].min()
        rows.append((kl, mn, Mx))
        if Mx > best[0]:
            best = (Mx, kl)
kls = np.array([r_[0] for r_ in rows]); Ms = np.array([r_[2] for r_ in rows])
print(f"   kappa_lam with a non-monotone Psi (scan up to 1000): [{kls.min():.3f}, {kls.max():.3f}]")
for r_ in [r for r in rows if r[0] <= 12][::40] + [r for r in rows if r[0] > 12][::12]:
    print(f"     kl={r_[0]:8.3f}: non-unique for psi in ({r_[1]:.4g}, {r_[2]:.4g})")
print(f"   M(kl) nonincreasing along the scan: {int(np.sum(np.diff(Ms) > 1e-9))} increases")
print(f"   coarse sup psi with >1 critical point: {best[0]:.3f} at kappa_lam = {best[1]:.3f}")
# cusp: smallest kl at which Psi has an interior local max; psi_c = Psi there (double inflection)
uu = np.linspace(.05, .5, 2000001)


def extrema(kl):
    P = Psi(uu, kl); dP = np.diff(P)
    imax = np.where((dP[:-1] > 0) & (dP[1:] <= 0))[0] + 1
    imin = np.where((dP[:-1] < 0) & (dP[1:] >= 0))[0] + 1
    return (P[imin].min(), P[imax].max()) if len(imax) and len(imin) else None


lo_, hi_ = best[1] - .05, best[1]
assert extrema(lo_) is None and extrema(hi_) is not None
for _ in range(30):
    mid = .5 * (lo_ + hi_)
    if extrema(mid) is None:
        lo_ = mid
    else:
        hi_ = mid
mn, Mx = extrema(hi_)
print(f"   cusp: kappa_lam_c = {hi_:.4f}, psi_c = {Mx:.3f} (band width there {Mx - mn:.1e})")
kt = hi_ + .01; mn, Mx = extrema(kt); pt = .5 * (mn + Mx)
crit = L.peak_general(kt, pt, n=2000001)
print(f"   kappa_lam = {kt:.4f}, psi = {pt:.3f} (inside band ({mn:.3f}, {Mx:.3f})): critical points {np.round(crit, 4)}")
report("6.3(e) three critical points just past the cusp, psi above the reviewer's -30.24", abs(len(crit) - 3) + float(pt <= -30.24), 0)
crit = L.peak_general(8.25, -31.2, n=400001)
print(f"   reviewer counterexample kappa_lam = 8.25, psi = -31.2: critical points {np.round(crit, 4)}")
report("6.3(e) counterexample at psi = -31.2 has 3 critical points", abs(len(crit) - 3), 0)
# discrete confirmation at the reviewer's point
Rr = 20000; e = cos_noflor(Rr); kl = 8.25; psi = -31.2; lam0 = .3
ho = kl / (1 - psi) / Rr; hl = kl / Rr; hn = (hl - lam0 * ho) / (1 - lam0)
G, *_ = L.scalar_kernel(np.full(Rr, lam0), e, ho, hn, 1.0, 0.0, 0.0)
loc = np.where((G[1:-1] > G[:-2]) & (G[1:-1] > G[2:]))[0] + 1
print(f"   discrete beta=0 kernel R={Rr}, h_n/h_o={hn / ho:.1f}: local maxima at u = {np.round(loc / (Rr - 1), 4)}")
report("6.3(e) discrete kernel at psi = -31.2 has 2 local maxima", abs(len(loc) - 2), 0)

# =====================================================================================
print("\n== 6.4(e): curvature-only channel with momentum ==")


def cross(lam, eta, Ho, Hn, a, b, th0, beta, w, r_, s_):
    th, _ = L.simulate(lam, eta, Ho, Hn, a, b, th0, None, beta)
    gR = L.gradF(th[-1], Ho, Hn, a, b, w); Hw = w * Ho + (1 - w) * Hn
    Pr = L.propagator_theta(lam, eta, Ho, Hn, beta, r_, len(eta)) @ L.q_of(th[r_], Ho, Hn, a, b)
    Ps = L.propagator_theta(lam, eta, Ho, Hn, beta, s_, len(eta)) @ L.q_of(th[s_], Ho, Hn, a, b)
    return Pr @ Hw @ Ps + gR @ L.propagator_theta(lam, eta, Ho, Hn, beta, s_, len(eta)) @ (Ho - Hn) @ \
        L.propagator_theta(lam, eta, Ho, Hn, beta, r_, s_) @ L.q_of(th[r_], Ho, Hn, a, b)


R = 80
for beta in (0.0, .5, .9):
    nc = tot = 0
    for trial in range(15):
        ho = rng.uniform(.05, 1, 3); hn = rng.uniform(.05, 1, 3)
        eta = m.cosine(R, (.5 if beta == 0 else .3) / max(ho.max(), hn.max()), 0.0)
        a = rng.normal(size=3); th0 = a + rng.normal(size=3); w = rng.uniform(.2, .9)
        for _ in range(10):
            r_, s_ = sorted(rng.choice(R - 1, 2, replace=False))
            c = cross(np.full(R, .3), eta, np.diag(ho), np.diag(hn), a, a.copy(), th0, beta, w, r_, s_)
            tot += 1; nc += c < 0
    print(f"   common optimum, commuting, beta={beta}: complementary step pairs {nc}/{tot}")
    if beta == 0:
        report("6.4(e) beta = 0: no complementary pair", nc, 0)
    else:
        report(f"6.4(e) scope: beta = {beta} has complementary step pairs (count > 0)", float(nc == 0), 0)
Rr, hi = 500, .1; eta = m.cosine(Rr, hi, 1e-4); kap = np.array([1, 3, 10, 30, 100, 300.])
for rho in (.25, 4.):
    hn = m.kappa_to_h(kap, hi, Rr); ho = rho * hn
    Ho, Hn = np.diag(ho), np.diag(hn); a = np.zeros(6); th0 = np.ones(6)

    def Fw(ws):
        lam_ = np.full(Rr, .3)
        for k_ in ws:
            lam_ = m.window(Rr, 10, k_, lam_, .3)
        th, _ = L.simulate(lam_, eta, Ho, Hn, a, a, th0, None, .9)
        return L.Fobj(th[-1], Ho, Hn, a, a, .8)
    F0 = Fw([]); single = [Fw([k_]) for k_ in range(10)]
    nc = sum(Fw([i, j]) - single[i] - single[j] + F0 < 0 for i in range(10) for j in range(i + 1, 10))
    print(f"   window level, CIFAR schedule, beta=0.9, Delta=0, rho={rho}: complementary window pairs {nc}/45")
for kp in (100, 300, 1000, 3000):
    h = m.kappa_to_h(kp, hi, Rr)
    G, *_ = L.scalar_kernel(np.full(Rr, .3), eta, h, h, 1.0, 0, .9)
    print(f"   (S), beta=0.9, CIFAR schedule, kappa={kp}: steps with G<0 {np.sum(G < 0)}/{Rr}, min G/max G = {G.min() / G.max():+.3f}")

# =====================================================================================
print("\n== P1 robustness (CIFAR schedule: R=500, cosine 0.1 -> 1e-4, beta=0.9, 10 windows) ==")
Rr, hi, beta, W = 500, .1, .9, 10
eta = m.cosine(Rr, hi, 1e-4)


def hs(kl3, rho):
    kn = kl3 / (1 + .3 * (rho - 1)); hn = m.kappa_to_h(kn, hi, Rr); return rho * hn, hn


print("   kernel argmax u at base 0.1 -> 0.5 (shift), and best window of the exact +0.3 window response (w = 0.8):")
print("   rho \\ kappa_lam(0.3)      10                 30                 86                 300")
shifts = {}
for rho in (1., 2., 5., 20., 100., .25, .1, .02):
    cells = []
    for kl3 in (10, 30, 86, 300):
        ho, hn = hs(kl3, rho); us = []; bw = []
        for bse in (.1, .5):
            G, *_ = L.scalar_kernel(np.full(Rr, bse), eta, ho, hn, 1.0, 0, beta)
            us.append(np.argmax(G) / (Rr - 1))
            bw.append(int(np.argmin(window_resp([ho], [hn], np.array([1.]), .8, bse, eta, beta, W))) + 1)
        shifts[(rho, kl3)] = us[1] - us[0]
        cells.append(f"{us[1] - us[0]:+.3f} (w{bw[0]}->w{bw[1]})")
    print(f"   {rho:6.2f}   " + "  ".join(cells))
report("P1 shared Hessian: zero kernel-peak shift at every kappa", max(abs(shifts[(1., k)]) for k in (10, 30, 86, 300)), 0)
report("P1 direction: sign(shift) = sign(h_o - h_n) in every row (violations)",
       sum(np.sign(v) != np.sign(r_ - 1) for (r_, k), v in shifts.items() if r_ != 1), 0)

print("   knife edge: kernel-argmax window, base 0.1 -> 0.5")
for kl3 in (70, 78, 86, 95, 105):
    cells = []
    for rho in (10., 20., 40.):
        ho, hn = hs(kl3, rho); ws = []
        for bse in (.1, .5):
            G, *_ = L.scalar_kernel(np.full(Rr, bse), eta, ho, hn, 1.0, 0, beta)
            ws.append(m.windows(G, W).argmax() + 1)
        cells.append(f"rho={rho:4.0f}: {ws[0]}->{ws[1]}")
    print(f"     kl={kl3:3d}  " + "   ".join(cells))

print("   spectra (7 directions kappa_lam(0.3) = 1..1000, w = 0.8): best window of +0.3 response at base 0.1/0.3/0.5")
kg = np.array([1, 3, 10, 30, 100, 300, 1000.])
for name, rf, Df in (("shared, flat Delta^2", lambda k: np.ones_like(k), lambda k: np.ones_like(k)),
                     ("rho=20 all, flat Delta^2", lambda k: 20 * np.ones_like(k), lambda k: np.ones_like(k)),
                     ("rho=20 fast (kappa>=100) only", lambda k: np.where(k >= 100, 20., 1.), lambda k: np.ones_like(k)),
                     ("rho=20 all, Delta^2 ~ 1/kappa", lambda k: 20 * np.ones_like(k), lambda k: 1 / k),
                     ("rho=20 slow (kappa<=30) only", lambda k: np.where(k <= 30, 20., 1.), lambda k: np.ones_like(k))):
    rho = rf(kg); kn = kg / (1 + .3 * (rho - 1)); hn = m.kappa_to_h(kn, hi, Rr); ho = rho * hn
    bw = [int(np.argmin(window_resp(ho, hn, Df(kg), .8, bse, eta, beta, W))) + 1 for bse in (.1, .3, .5)]
    print(f"     {name:32s}: {bw[0]} / {bw[1]} / {bw[2]}")

print("   shared-Hessian control: does the most helpful window move between base 0.1 and 0.5?")
moved = valid = big = 0
for trial in range(250):
    nd = rng.choice([2, 3])
    kap = np.exp(rng.uniform(np.log(.5), np.log(1000), nd)); D2 = np.exp(rng.uniform(-3, 3, nd))
    h = m.kappa_to_h(kap, hi, Rr); w = rng.choice([.5, .8])
    r1 = window_resp(h, h, D2, w, .1, eta, beta, W); r5 = window_resp(h, h, D2, w, .5, eta, beta, W)
    b1, b5 = int(np.argmin(r1)) + 1, int(np.argmin(r5)) + 1
    if r1.min() >= 0 or r5.min() >= 0 or b1 in (1, W) or b5 in (1, W):
        continue
    valid += 1
    if b1 != b5:
        moved += 1; big += abs(b5 - b1) >= 2
print(f"     random 2-3 direction (S) instances: helpful peak moved in {moved}/{valid} ({big} by >= 2 windows)")

print("\nALL PASS" if ok else "\nSOME FAILED")
