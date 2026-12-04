"""Numerical checks for T6 (theory/T6.md): different Hessians for the two tasks.
Run from theory/:  python3 checks/t6_check.py
Every '[PASS]/[FAIL]' line is an identity or inequality that T6 states as proved; the other
printed tables are the numbers T6 quotes (conjectures, examples, predictions)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import model as m
import t6_lib as L

rng = np.random.default_rng(0)
ok = True


def report(name, err, tol):
    global ok
    flag = "PASS" if err <= tol else "FAIL"
    ok &= bool(err <= tol)
    print(f"[{flag}] {name}: {err:.3e} (tol {tol:.0e})")


def rspd(d, lo=.05, hi=1.0, scale=1.0):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return Q @ np.diag(rng.uniform(lo, hi, d) * scale) @ Q.T


def Fval(lam, eta, Ho, Hn, a, b, th0, beta, w, v0=None):
    th, _ = L.simulate(lam, eta, Ho, Hn, a, b, th0, v0, beta)
    return L.Fobj(th[-1], Ho, Hn, a, b, w)


# =====================================================================================
print("== Thm 6.1: exact kernel by costate, non-commuting random cases ==")
R, d = 300, 5
worst_fd = worst_split = worst_dux = 0.0
for trial in range(6):
    beta = (.9, 0.0)[trial % 2]
    eta = m.cosine(R, .02 if beta else .2, 2e-4 if beta else 2e-3)
    Ho, Hn = rspd(d, scale=1.0), rspd(d, scale=1.0)
    a, b = rng.normal(size=d), rng.normal(size=d)
    th0 = a + .2 * rng.normal(size=d); v0 = .1 * rng.normal(size=d)
    lam = rng.uniform(0, 1, R); w = rng.uniform(.3, .9); mu = rng.uniform(0, 1)
    k = L.kernel(lam, eta, Ho, Hn, a, b, th0, v0, beta, w, mu)
    scale = np.abs(k["D"]).max()
    # F is exactly quadratic in each single lam_s, so the central difference is exact up to rounding
    for s in rng.choice(R, 8, replace=False):
        e = np.zeros(R); e[s] = 1e-4
        fd = (Fval(lam + e, eta, Ho, Hn, a, b, th0, beta, w, v0) - Fval(lam - e, eta, Ho, Hn, a, b, th0, beta, w, v0)) / 2e-4
        worst_fd = max(worst_fd, abs(fd - k["D"][s]) / scale)
    worst_split = max(worst_split, np.max(np.abs(k["D"] - (k["DT0"] + k["DX"] + k["DC"]))) / scale)
    # Duhamel double sum for the cross term D_X at three s
    P = L.costates(lam, eta, Ho, Hn, beta, k["gR"])
    Hmu = mu * Ho + (1 - mu) * Hn; dH = Ho - Hn; Delta = a - b
    for s in (10, 150, 280):
        tot = 0.0
        for t in range(s + 1, R):
            Pr = L.propagator_theta(np.full(R, mu), eta, Ho, Hn, beta, s, t)
            tot += -(lam[t] - mu) * L.rowP(P, t, eta, d) @ dH @ Pr @ Hmu @ Delta
        worst_dux = max(worst_dux, abs(tot - k["DX"][s]) / scale)
report("6.1(a) costate D(s) vs central differences (rel. to max|D|)", worst_fd, 1e-6)
report("6.1(b) D = D_T0 + D_X + D_C", worst_split, 1e-12)
report("6.1(b) D_X = Duhamel double sum", worst_dux, 1e-11)

# commuting normalized form and T1 reduction
eta = m.cosine(400, .01, 1e-4)
errs = []
for (ho, hn) in ((.3, .1), (.05, .4), (2., .02)):
    lam = rng.uniform(0, 1, 400)
    G, mm, Pk, ys = L.scalar_kernel(lam, eta, ho, hn, 1.0, 0.0, .9)
    for s in (3, 200, 399):
        e = np.zeros(400); e[s] = 1e-4
        fd = (L.scalar_sim(lam + e, eta, ho, hn)[-1] - L.scalar_sim(lam - e, eta, ho, hn)[-1]) / 2e-4
        errs.append(abs(fd - G[s]) / np.abs(G).max())
report("6.1(c) commuting: dy_R/dlam_s = m_s P_lam(s), m_s = h_o(1-y_s)+h_n y_s", max(errs), 1e-7)
h = .2
G, mm, Pk, ys = L.scalar_kernel(rng.uniform(0, 1, 400), eta, h, h)
report("6.1(c) H_o = H_n: kernel = T1 G_h", np.max(np.abs(G - m.G(eta, h))) / np.abs(m.G(eta, h)).max(), 1e-12)

# Wen-type corollary: common optimum, commuting, beta = 0
R = 300; eta = m.cosine(R, .05, 5e-4); d = 4
ho = rng.uniform(.05, 1, d); hn = rng.uniform(.05, 1, d)
Ho, Hn = np.diag(ho), np.diag(hn); a = b = rng.normal(size=d); th0 = a + rng.normal(size=d)
lam = rng.uniform(0, 1, R); w = .6
k = L.kernel(lam, eta, Ho, Hn, a, b, th0, None, 0.0, w)
ht = hn[None, :] + lam[:, None] * (ho - hn)[None, :]
Pall = np.prod(1 - eta[:, None] * ht, axis=0)
hw = w * ho + (1 - w) * hn
wen = -np.array([np.sum((ho - hn) * hw * Pall ** 2 * (th0 - a) ** 2 * eta[s] / (1 - eta[s] * ht[s])) for s in range(R)])
report("6.1(d) common optimum, beta=0: D(s) = -eta_s sum dh hw Pi^2 x0^2/(1-eta_s h_s)", np.max(np.abs(k["D"] - wen)) / np.abs(wen).max(), 1e-12)
rat = k['D'] / eta
print(f"   (Wen-type kernel: D(s)/eta_s varies only through 1/(1-eta_s h_s); max/min of D/eta over s = {rat.max() / rat.min():.4f})")

# =====================================================================================
print("\n== Thm 6.2: exact second-order remainder and explicit bound ==")


def gains(lam, eta, Ho, Hn, beta, Rr):
    """Gamma = max_s ||P(R<-s)||/eta_s and Gamma' = max_{r<s<=R} ||P(s<-r)||/eta_r."""
    dd = Ho.shape[0]
    g_end, g_all = 0.0, 0.0
    for r in range(Rr):
        Z = np.vstack([eta[r] * np.eye(dd), -np.eye(dd)])
        for u in range(r + 1, Rr + 1):
            nrm = np.linalg.norm(Z[:dd], 2) / eta[r]
            g_all = max(g_all, nrm)
            if u == Rr:
                g_end = max(g_end, nrm)
                break
            Hu = lam[u] * Ho + (1 - lam[u]) * Hn
            A = np.block([[np.eye(dd) - eta[u] * Hu, -eta[u] * beta * np.eye(dd)], [Hu, beta * np.eye(dd)]])
            Z = A @ Z
    return g_end, g_all


R, d, W = 120, 4, 6
rows = []
worst_id = 0.0
for trial in range(8):
    beta = 0.0 if trial < 4 else .9
    eta = m.cosine(R, .9 if beta == 0 else .05, 1e-2 if beta == 0 else 5e-4)
    Ho, Hn = rspd(d, scale=2.0), rspd(d, scale=2.0)
    a, b = rng.normal(size=d), rng.normal(size=d); th0 = a.copy(); w = .7
    base = np.full(R, .3)
    for kwin in (0, 3, 5):
        dl = m.window(R, W, kwin, base, .3) - base
        lam2 = base + dl
        th, _ = L.simulate(base, eta, Ho, Hn, a, b, th0, None, beta)
        th2, _ = L.simulate(lam2, eta, Ho, Hn, a, b, th0, None, beta)
        k = L.kernel(base, eta, Ho, Hn, a, b, th0, None, beta, w)
        F0, F1 = L.Fobj(th[-1], Ho, Hn, a, b, w), L.Fobj(th2[-1], Ho, Hn, a, b, w)
        rem = F1 - F0 - k["D"] @ dl
        # exact identity: rem = g_R^T rho_R + 1/2 e^T H_w e
        eR = th2[-1] - th[-1]
        Hw = w * Ho + (1 - w) * Hn
        gR = k["gR"]
        eps_lin = -sum(dl[s] * (L.propagator_theta(base, eta, Ho, Hn, beta, s, R) @ L.q_of(th[s], Ho, Hn, a, b)) for s in range(R) if dl[s])
        rho = eR - eps_lin
        worst_id = max(worst_id, abs(rem - (gR @ rho + .5 * eR @ Hw @ eR)) / F0)
        Q = max(np.linalg.norm(L.q_of(th[t], Ho, Hn, a, b)) for t in range(R))
        S = np.sum(np.abs(dl) * eta)
        if beta == 0:
            G1 = G2 = 1.0
        else:
            G1, _ = gains(base, eta, Ho, Hn, beta, R)
            _, G2 = gains(lam2, eta, Ho, Hn, beta, R)
        bound = np.linalg.norm(gR) * np.linalg.norm(Ho - Hn, 2) * G1 * G2 * Q * S ** 2 / 2 + .5 * np.linalg.norm(Hw, 2) * G2 ** 2 * Q ** 2 * S ** 2
        rows.append((beta, kwin + 1, rem, bound, G1, G2))
report("6.2 exact remainder identity (error / F(lam))", worst_id, 1e-12)
viol = sum(abs(r[2]) > r[3] for r in rows)
report("6.2 |remainder| <= bound (count of violations)", viol, 0)
print("   beta  window  remainder      bound     bound/|rem|  Gamma  Gamma'")
for r in rows[::2]:
    print(f"   {r[0]:.1f}   {r[1]}   {r[2]: .3e}  {r[3]:.3e}  {r[3] / abs(r[2]):9.1f}  {r[4]:.2f}  {r[5]:.2f}")
ratios0 = [r[3] / abs(r[2]) for r in rows if r[0] == 0]
ratios9 = [r[3] / abs(r[2]) for r in rows if r[0] == .9]
print(f"   bound/|remainder| over {len(rows)} cases: beta=0 min {min(ratios0):.1f}, median {np.median(ratios0):.3g}; "
      f"beta=0.9 min {min(ratios9):.1f}, median {np.median(ratios9):.3g} (late windows tightest, early windows have tiny remainders)")

# =====================================================================================
print("\n== Thm 6.3: continuum kernel, peak equation, sandwich, monotonicity (beta = 0, no floor) ==")


def K_cont(u, ko, kl, lam0):
    """continuum kernel (per unit h_n... up to the constant h_n h_o/h_lam^2 factor dropped consistently):
    K(u) = (m(u)/h_lam) * kl * etahat * exp(-kl (1/2 - tau(u)))."""
    psi = 1 - kl / ko
    eh = (1 + np.cos(np.pi * u)) / 2
    E = np.exp(-kl * L.tau(u))
    mrel = (1 - psi * E)  # m(u) = (h_n h_o / h_lam) (1 - psi E)
    return mrel * kl * eh * np.exp(-kl * (.5 - L.tau(u)))


print("   continuum limit: sup_s |R G(s) - K(u_s)| / K(u_s)  vs bound (1+C(e^eps-1))e^eps-1")
for (kn, rho, lam0) in ((3, 10, .3), (10, .1, .3), (30, 4, .5), (100, .25, .1)):
    for Rr in (1000, 8000):
        e = m.cosine(Rr, 1.0, 0.0)
        hn = kn / Rr; ho = rho * hn; hl = hn + lam0 * (ho - hn); kl, ko = hl * Rr, ho * Rr
        G, mm, Pk, ys = L.scalar_kernel(np.full(Rr, lam0), e, ho, hn, 1.0, 0.0, 0.0)
        u = np.arange(Rr) / (Rr - 1)
        Kc = K_cont(u, ko, kl, lam0) * (hn * ho / hl) / hl  # restore m(u)/h_lam normalization
        rel = np.max(np.abs(Rr * G - Kc)[:-1] / Kc[:-1])
        eps = (kl ** 2 + 3 * kl) / Rr
        C = max(1.0, ho / hl)
        bnd = (1 + C * (np.exp(eps) - 1)) * np.exp(eps) - 1
        print(f"   kn={kn:4} rho={rho:5} lam0={lam0}  R={Rr:5}: rel err {rel:.2e}  bound {bnd:.2e}  R*err {Rr * rel:.2f}")
        report(f"   6.3(a) limit bound kn={kn} rho={rho} R={Rr}", float(rel > bnd), 0)

print("\n   peak: formula root vs discrete argmax (R = 8000), sandwich U(k_o)..U(k_lam), direction vs shared U(k_lam)")
Rr = 8000; e = m.cosine(Rr, 1.0, 0.0)
worst_pk = 0.0; sand_fail = 0; dir_fail = 0
print("   kap_n   rho  lam0  kap_lam   U(k_lam)  U(k_o)   formula  discrete")
for kn in (1, 3, 10, 30, 100):
    for rho in (.1, .3, 1, 3, 10, 30):
        for lam0 in (.1, .3, .5):
            hn = kn / Rr; ho = rho * hn; hl = hn + lam0 * (ho - hn); kl, ko = hl * Rr, ho * Rr
            psi = 1 - kl / ko
            G, *_ = L.scalar_kernel(np.full(Rr, lam0), e, ho, hn, 1.0, 0.0, 0.0)
            ud = np.argmax(G) / (Rr - 1)
            r = L.peak_general(kl, psi, n=20001)
            assert len(r) == 1
            uf = r[0]
            worst_pk = max(worst_pk, abs(uf - ud))
            lo, hi = sorted((L.U_peak(ko), L.U_peak(kl)))
            sand_fail += not (lo - 1e-9 <= uf <= hi + 1e-9)
            dif_ = uf - L.U_peak(kl)
            dir_fail += (abs(dif_) > 1e-7) and (np.sign(dif_) != np.sign(rho - 1))
            if lam0 == .3:
                print(f"   {kn:5} {rho:5} {lam0:4} {kl:8.2f}   {L.U_peak(kl):.4f}   {L.U_peak(ko):.4f}   {uf:.4f}   {ud:.4f}")
report("6.3(b) peak formula vs discrete argmax, max |diff| over 90 cases", worst_pk, 1e-3)
report("6.3(c) sandwich between U(k_o) and U(k_lam): violations", sand_fail, 0)
report("6.3(c) sign(u* - U(k_lam)) = sign(h_o - h_n): violations", dir_fail, 0)

# monotonicity in lam0
mono_fail = 0
for kn in (1, 3, 10, 30, 100):
    for rho in (.1, .3, 3, 10, 30):
        us = []
        for lam0 in np.linspace(.05, .95, 19):
            kl = kn * (1 + lam0 * (rho - 1)); ko = rho * kn
            us.append(L.peak_general(kl, 1 - kl / ko, n=20001)[0])
        dif = np.diff(us)
        mono_fail += not np.all(np.sign(dif) == np.sign(rho - 1))
report("6.3(d) u* strictly monotone in lam0 with the sign of h_o - h_n: violations (50 curves)", mono_fail, 0)

# uniqueness: proved for psi >= -3/2; counterexample at psi = -45
cnt = 0
for kl in np.geomspace(.1, 3000, 40):
    for psi in np.concatenate([np.linspace(0, .99, 10), -np.linspace(0, 1.5, 10)]):
        cnt += len(L.peak_general(kl, psi, n=20001)) != 1
report("6.3(b) unique critical point for psi in [-3/2, 1): non-unique cases on a 40x20 grid", cnt, 0)
r = L.peak_general(9.4, -45.0)
print(f"   6.3(e) counterexample kappa_lam = 9.4, psi = -45: critical points of K at u = {np.round(r, 4)}")
# discrete confirmation: lam0 = .3, h_lam/h_o = 46  ->  h_n = (46 - .3) h_o / .7
Rr = 8000; e = m.cosine(Rr, 1.0, 0.0); kl = 9.4; ho = kl / 46 / Rr; hn = (kl / Rr - .3 * ho) / .7
G, *_ = L.scalar_kernel(np.full(Rr, .3), e, ho, hn, 1.0, 0.0, 0.0)
locmax = np.where((G[1:-1] > G[:-2]) & (G[1:-1] > G[2:]))[0] + 1
print(f"   discrete beta=0 kernel (R=8000, h_n/h_o = {hn / ho:.1f}): local maxima at u = {np.round(locmax / (Rr - 1), 4)}")
report("6.3(e) discrete kernel has 2 local maxima", abs(len(locmax) - 2), 0)
# numerical threshold for uniqueness
thr = None
for psi in -np.geomspace(1.5, 200, 120):
    if any(len(L.peak_general(kl, psi, n=8001)) > 1 for kl in np.geomspace(.5, 300, 80)):
        thr = psi; break
print(f"   largest psi on this coarse geometric grid with >1 critical point: {thr:.1f}"
      "  (coarse grid only; it misses the band near the cusp. The threshold is computed in t6_repair.py: about -29.84)")

print("\n   momentum (conjecture): beta = 0.9 kernel argmax vs beta = 0 formula with effective lr (R = 8000, no floor)")
Rr = 8000; e = m.cosine(Rr, 1.0, 0.0)
print("   kap_n  rho  lam0   formula  beta.9 discrete")
for kn in (3, 30, 100):
    for rho in (.25, 4, 20):
        lam0 = .3
        hn = kn * .1 / Rr; ho = rho * hn
        kl = kn * (1 + lam0 * (rho - 1)); ko = rho * kn
        uf = L.peak_general(kl, 1 - kl / ko, n=20001)[0]
        G, *_ = L.scalar_kernel(np.full(Rr, lam0), e, ho, hn, 1.0, 0.0, .9)
        print(f"   {kn:5} {rho:5} {lam0}   {uf:.4f}   {np.argmax(G) / (Rr - 1):.4f}")

# =====================================================================================
print("\n== Thm 6.4: cross second derivative (complements / substitutes) ==")
R, d = 200, 4
worst = 0.0
for trial in range(4):
    beta = (.9, 0.0)[trial % 2]
    eta = m.cosine(R, .03 if beta else .3, 3e-4 if beta else 3e-3)
    Ho, Hn = rspd(d, scale=1.5), rspd(d, scale=1.5)
    a, b = rng.normal(size=d), rng.normal(size=d); th0 = a.copy(); w = .7
    lam = rng.uniform(0, 1, R)
    th, _ = L.simulate(lam, eta, Ho, Hn, a, b, th0, None, beta)
    gR = L.gradF(th[-1], Ho, Hn, a, b, w); Hw = w * Ho + (1 - w) * Hn; dH = Ho - Hn
    for (r_, s_) in ((5, 50), (40, 41), (100, 190)):
        Pr = L.propagator_theta(lam, eta, Ho, Hn, beta, r_, R) @ L.q_of(th[r_], Ho, Hn, a, b)
        Ps = L.propagator_theta(lam, eta, Ho, Hn, beta, s_, R) @ L.q_of(th[s_], Ho, Hn, a, b)
        formula = Pr @ Hw @ Ps + gR @ L.propagator_theta(lam, eta, Ho, Hn, beta, s_, R) @ dH @ \
            L.propagator_theta(lam, eta, Ho, Hn, beta, r_, s_) @ L.q_of(th[r_], Ho, Hn, a, b)
        hh = 1.0  # F is a polynomial of degree <= 2 in each of (lam_r, lam_s): the 4-point formula is exact for any hh
        f = lambda x, y: Fval(lam + x * np.eye(R)[r_] + y * np.eye(R)[s_], eta, Ho, Hn, a, b, th0, beta, w)
        fd = (f(hh, hh) - f(hh, -hh) - f(-hh, hh) + f(-hh, -hh)) / (4 * hh * hh)
        F0_ = f(0.0, 0.0)
        worst = max(worst, abs(fd - formula) / max(abs(formula), 1e-9 * F0_))
report("6.4(a) cross derivative formula vs exact 4-point difference (rel, floor 1e-9 F)", worst, 1e-6)

# how common are complements in random non-commuting problems? constant base 0.3, theta_0 = a
negc = totc = 0
for trial in range(40):
    beta = .9
    eta = m.cosine(R, .03, 3e-4)
    Ho, Hn = rspd(d, scale=1.5), rspd(d, scale=1.5)
    a, b = rng.normal(size=d), rng.normal(size=d); th0 = a.copy(); w = .75
    lam = np.full(R, .3)
    th, _ = L.simulate(lam, eta, Ho, Hn, a, b, th0, None, beta)
    gR = L.gradF(th[-1], Ho, Hn, a, b, w); Hw = w * Ho + (1 - w) * Hn; dH = Ho - Hn
    for (r_, s_) in ((20, 60), (60, 120), (120, 180)):
        Pr = L.propagator_theta(lam, eta, Ho, Hn, beta, r_, R) @ L.q_of(th[r_], Ho, Hn, a, b)
        Ps = L.propagator_theta(lam, eta, Ho, Hn, beta, s_, R) @ L.q_of(th[s_], Ho, Hn, a, b)
        cr = Pr @ Hw @ Ps + gR @ L.propagator_theta(lam, eta, Ho, Hn, beta, s_, R) @ dH @ \
            L.propagator_theta(lam, eta, Ho, Hn, beta, r_, s_) @ L.q_of(th[r_], Ho, Hn, a, b)
        totc += 1; negc += cr < 0
print(f"   random non-commuting (d=4, beta=0.9, base 0.3, w=0.75, theta_0=a): {negc}/{totc} step pairs complementary")

# commuting beta = 0 sign criterion: complement iff delta (y_R - y*) > m_s prod_{t>=s}(1 - eta_t h_t)
R = 600; eta = m.cosine(R, 1.0, 1e-2)
mism = 0; tot = 0
for trial in range(200):
    hn = 10 ** rng.uniform(-2.5, -.5); ho = hn * 10 ** rng.uniform(-1.5, 1.5); w = rng.uniform(.3, .9)
    lam = np.full(R, rng.uniform(.05, .7))
    G, mm, Pk, ys = L.scalar_kernel(lam, eta, ho, hn, 1.0, 0.0, 0.0)
    ht = hn + lam * (ho - hn)
    ystar = L.ystar(ho, hn, w)
    for (r_, s_) in ((20, 100), (100, 300), (300, 590)):
        persist = np.prod(1 - eta[s_:] * ht[s_:])
        crit = (ho - hn) * (ys[-1] - ystar) > mm[s_] * persist
        Hw = w * ho + (1 - w) * hn
        cross = Hw * G[r_] * eta[s_] * (mm[s_] * np.prod(1 - eta[s_ + 1:] * ht[s_ + 1:]) - (ys[-1] - ystar) * (ho - hn) / (1 - eta[s_] * ht[s_]))
        f = lambda x, y: (lambda yy: .5 * (w * ho * (yy - 1) ** 2 + (1 - w) * hn * yy ** 2))(
            L.scalar_sim(lam + x * np.eye(R)[r_] + y * np.eye(R)[s_], eta, ho, hn, 1.0, 0.0, 0.0)[-1])
        hh = 1.0
        fd = (f(hh, hh) - f(hh, -hh) - f(-hh, hh) + f(-hh, -hh)) / (4 * hh * hh)
        tot += 1
        mism += bool(crit != (cross < 0)) and abs(cross) > 1e-14
        mism += abs(fd - cross) > 1e-7 * abs(cross) + 1e-16
        ncomp = locals().get('ncomp', 0) + bool(cross < 0)
report(f"6.4(b) commuting beta=0, {tot} (r,s) pairs ({ncomp} complementary): closed form + sign criterion mismatches", mism, 0)

# curvature-only (Wen-type) channel: common optimum, commuting, beta = 0, eta h < 1  ->  always substitutes
negw = totw = 0
R_ = 300; eta_ = m.cosine(R_, .5, 5e-3); d_ = 4
for trial in range(30):
    ho_ = rng.uniform(.05, 1.5, d_); hn_ = rng.uniform(.05, 1.5, d_)
    Ho_, Hn_ = np.diag(ho_), np.diag(hn_); a_ = rng.normal(size=d_); th0_ = a_ + rng.normal(size=d_)
    lam_ = rng.uniform(0, 1, R_); w_ = rng.uniform(.1, .9)
    th_, _ = L.simulate(lam_, eta_, Ho_, Hn_, a_, a_, th0_, None, 0.0)
    gR_ = L.gradF(th_[-1], Ho_, Hn_, a_, a_, w_); Hw_ = w_ * Ho_ + (1 - w_) * Hn_
    for (r_, s_) in ((3, 10), (10, 200), (150, 299)):
        Pr = L.propagator_theta(lam_, eta_, Ho_, Hn_, 0.0, r_, R_) @ L.q_of(th_[r_], Ho_, Hn_, a_, a_)
        Ps = L.propagator_theta(lam_, eta_, Ho_, Hn_, 0.0, s_, R_) @ L.q_of(th_[s_], Ho_, Hn_, a_, a_)
        cr = Pr @ Hw_ @ Ps + gR_ @ L.propagator_theta(lam_, eta_, Ho_, Hn_, 0.0, s_, R_) @ (Ho_ - Hn_) @ \
            L.propagator_theta(lam_, eta_, Ho_, Hn_, 0.0, r_, s_) @ L.q_of(th_[r_], Ho_, Hn_, a_, a_)
        totw += 1; negw += cr < 0
report(f"6.4(e) common optimum, commuting, beta=0: complementary pairs among {totw}", negw, 0)

print("\n   regime examples (momentum 0.9, base 0.3, +0.3 windows, y_0 = 1): window-pair interactions")


def make_F(hi, Rr, spec, w, beta=.9):
    eta_ = m.cosine(Rr, hi, 1e-4)
    k2h = lambda kk: m.kappa_to_h(kk, hi, Rr)

    def F(lam):
        tot_ = 0.0
        for (kn, rho, D2) in spec:
            hn_ = k2h(kn); ho_ = rho * hn_
            y = L.scalar_sim(lam, eta_, ho_, hn_, 1.0, 0, beta)[-1]
            tot_ += .5 * D2 * (w * ho_ * (y - 1) ** 2 + (1 - w) * hn_ * y ** 2)
        return tot_
    return F


kap = [1, 3, 10, 30, 100, 300]
SPECS = {"shared (DIL-like)": [(kk, 1., 1.) for kk in kap],
         "new-curvature-dominant h_o = h_n/4": [(kk, .25, 1.) for kk in kap],
         "mixture shared + h_o=h_n/4 + h_o=4h_n": [(kk, 1., 1.) for kk in kap] + [(kk, .25, 1.) for kk in kap] + [(kk / 4, 4., 1.) for kk in kap]}
for name, hi, Rr, W in (("MNIST", .01, 1200, 12), ("CIFAR", .1, 500, 10)):
    for sn, spec in SPECS.items():
        for w in (.5, .8):
            F = make_F(hi, Rr, spec, w); lam = np.full(Rr, .3); F0 = F(lam)
            single = np.array([F(m.window(Rr, W, kk, lam, .3)) for kk in range(W)])
            I = np.full((W, W), np.nan)
            for j in range(W):
                for kk in range(j + 1, W):
                    I[j, kk] = F(m.window(Rr, W, kk, m.window(Rr, W, j, lam, .3), .3)) - single[j] - single[kk] + F0
            neg = np.nansum(I < 0); npair = W * (W - 1) // 2
            jm, km = np.unravel_index(np.nanargmin(I), I.shape)
            print(f"   {name} {sn:38s} w={w}: complement pairs {neg:2d}/{npair}; most negative "
                  f"({jm + 1},{km + 1}) = {I[jm, km] / np.max(np.abs(F0 - single)):+.3f} x max single response")

# =====================================================================================
print("\n== Prop 6.5: single sign crossing ==")
R = 600; eta = m.cosine(R, 1.0, 1e-2); lam0, w = .3, .75


def dirn(kl, rho):
    hl = kl / R; hn = hl / (1 + lam0 * (rho - 1)); ho = rho * hn
    G, mm, Pk, ys = L.scalar_kernel(np.full(R, lam0), eta, ho, hn, 1.0, 0, 0.)
    return ho, hn, G, ys[-1]


hoA, hnA, GA, yA = dirn(.8, 1.0)
hoB, hnB, GB, yB = dirn(12., .01)
D2A, D2B = 1.0, 2.0
D = D2A * (w * hoA + (1 - w) * hnA) * (yA - L.ystar(hoA, hnA, w)) * GA + D2B * (w * hoB + (1 - w) * hnB) * (yB - L.ystar(hoB, hnB, w)) * GB
sg = np.sign(D); ch = np.where(sg[1:] != sg[:-1])[0]
print(f"   counterexample: beta=0, cosine 1 -> 0.01, R={R}, lam0={lam0}, w={w}, y_0=1, eta h < 1;")
print(f"   A: h_o = h_n = {hoA:.3e} (kappa {hoA * R:.2f}), Delta_A^2 = 1;  B: h_n = {hnB:.3e}, h_o = {hoB:.3e} (kappa_lam 12), Delta_B^2 = 2")
print(f"   residuals y_R - y*: A {yA - L.ystar(hoA, hnA, w):+.4f} (old-biased), B {yB - L.ystar(hoB, hnB, w):+.5f} (new-biased)")
print(f"   D(s) signs: start {'+' if sg[0] > 0 else '-'}, changes after steps {ch.tolist()}, end {'+' if sg[-1] > 0 else '-'}  (+ = replay hurts)")
report("6.5 counterexample has a helps -> hurts change (D<0 then D>0)", float(not (sg[0] < 0 and len(ch) >= 2)), 0)
# confirm D by finite differences on the 2-direction problem
Ho, Hn = np.diag([hoA, hoB]), np.diag([hnA, hnB]); a = np.array([1.0, np.sqrt(2)]); b = np.zeros(2)
k = L.kernel(np.full(R, lam0), eta, Ho, Hn, a, b, a.copy(), None, 0.0, w)
report("6.5 counterexample D equals costate kernel of the 2-d problem (rel)", np.max(np.abs(k["D"] - D)) / np.abs(D).max(), 1e-10)

# proportional Hessians: TP2 ordering of kernels (needed by the Prop B argument)
for lo_, hi_ in ((-1, 3), (-3, -1)):
    viol = tot = 0
    for trial in range(1500):
        e_ = m.cosine(R, 1., 10 ** rng.uniform(-3, -1))
        l0 = rng.uniform(.02, .95); rho = 10 ** rng.uniform(lo_, hi_)
        kls = np.sort(10 ** rng.uniform(-1.5, 2.7, 2)) / R
        hn_ = kls / (1 + l0 * (rho - 1)); ho_ = rho * hn_
        if np.max(np.maximum(ho_, hn_)) * e_[0] >= 1:
            continue
        Gs = [L.scalar_kernel(np.full(R, l0), e_, ho_[i], hn_[i], 1.0, 0, 0.)[0] for i in range(2)]
        lr = np.log(Gs[1] / Gs[0]); tot += 1
        viol += np.diff(lr).min() < -1e-10 * np.abs(lr).max()
    print(f"   proportional H_o = rho H_n, rho in [1e{lo_}, 1e{hi_}]: TP2 violations {viol}/{tot}")

# =====================================================================================
print("\n== Prediction table: per-direction kernel peak vs base ratio (momentum 0.9, harness schedules) ==")
for name, hi, Rr, W in (("MNIST", .01, 1200, 12), ("CIFAR", .1, 500, 10)):
    eta_ = m.cosine(Rr, hi, 1e-4)
    for rho in (1., 4., 20., .25):
        for k3 in (30, 86, 200):
            kn = k3 / (1 + .3 * (rho - 1)); hn = m.kappa_to_h(kn, hi, Rr); ho = rho * hn
            out = []
            for bse in (.1, .3, .5):
                G, *_ = L.scalar_kernel(np.full(Rr, bse), eta_, ho, hn, 1.0, 0, .9)
                out.append(f"w{m.windows(G, W).argmax() + 1:02d}/u{np.argmax(G) / (Rr - 1):.3f}")
            print(f"   {name} h_o/h_n={rho:5} kappa_lam(0.3)={k3:3}: base 0.1 {out[0]}  0.3 {out[1]}  0.5 {out[2]}")

print("\nALL PASS" if ok else "\nSOME FAILED")
