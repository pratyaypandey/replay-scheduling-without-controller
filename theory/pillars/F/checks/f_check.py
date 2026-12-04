"""Pillar F, theorem checks. Run from theory/: python3 pillars/F/checks/f_check.py  (about 1 min)
Seed 20261118. Prints PASS/FAIL per check and ALL PASS at the end (counterexample hunts print what they find)."""
import numpy as np
import f_lib as F

rng = np.random.default_rng(20261118)
FAILS = []


def check(name, ok, msg=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {msg}")
    if not ok:
        FAILS.append(name)


R, ETA = F.R, F.ETA
phi = lambda x, r: x * r / (1 - x + x * r)

# ---------------------------------------------------------------------------------------------- 0
print("0. f_lib.sim reduces to model M (r = 1)")
hs = F.kappa_to_h(np.geomspace(.3, 3000, 15))
lam = rng.uniform(0, 1, R)
err = max(abs(F.sim(lam, h, h, .7)[0, 0] - F.m.simulate(lam, ETA, h, .7)) for h in hs)
check("r=1 equals model.simulate", err < 1e-12, f"max err {err:.1e}")

# ---------------------------------------------------------------------------------------------- 1
print("1. Thm F1: equilibrium level law for non-commuting Hessians")


def rand_spd(d, lo, hi):
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return (Q * rng.uniform(lo, hi, d)) @ Q.T


def sqrtm(H):
    e, V = np.linalg.eigh(H)
    return (V * np.sqrt(e)) @ V.T


worst = 0.
for trial in range(200):
    d = rng.integers(2, 8)
    Ho = rand_spd(d, 1e-3, 3) if trial % 4 else np.diag(np.r_[0., rng.uniform(.1, 2, d - 1)])  # include a flat direction
    Hn = rand_spd(d, .05, 3)
    a, b = rng.standard_normal(d), rng.standard_normal(d)
    D = a - b
    S = sqrtm(Hn); Si = np.linalg.inv(S)
    rj, Fv = np.linalg.eigh(Si @ Ho @ Si)
    rj = np.clip(rj, 0, None)
    xi = Fv.T @ S @ D
    for L in (0., .3, .8, .95, .999, 1.):
        HL = L * Ho + (1 - L) * Hn
        if np.linalg.eigvalsh(HL).min() < 1e-9:
            continue
        th = np.linalg.solve(HL, L * Ho @ a + (1 - L) * Hn @ b)
        Lnew = .5 * (th - b) @ Hn @ (th - b)
        Lold = .5 * (th - a) @ Ho @ (th - a)
        ph = L * rj / (1 - L + L * rj)
        worst = max(worst, abs(Lnew - .5 * np.sum(xi ** 2 * ph ** 2)) / (1 + Lnew),
                    abs(Lold - .5 * np.sum(xi ** 2 * rj * (1 - ph) ** 2)) / (1 + Lold),
                    np.linalg.norm(th - b - L * np.linalg.solve(HL, Ho @ D)) / (1 + np.linalg.norm(th)))
check("theta*(L), L_new, L_old in the generalized eigenbasis (200 random pairs, 6 levels)", worst < 1e-10, f"max rel err {worst:.1e}")
# convergence of a long constant block (heavy ball) to theta*(L)
d = 5; Ho = rand_spd(d, .2, 2); Hn = rand_spd(d, .2, 2); a, b = rng.standard_normal(d), rng.standard_normal(d)
L = .8; HL = L * Ho + (1 - L) * Hn
th, v = b.copy(), np.zeros(d)
for t in range(4000):
    v = .9 * v + L * Ho @ (th - a) + (1 - L) * Hn @ (th - b)
    th = th - .05 * v
check("constant-L heavy ball converges to theta*(L)", np.linalg.norm(th - np.linalg.solve(HL, L * Ho @ a + (1 - L) * Hn @ b)) < 1e-10)
# convexity of phi in L iff r < 1
Ls = np.linspace(.01, .99, 99)
ok = True
for r in (0., .01, .2, .5, .99, 1., 1.01, 3., 50.):
    d2 = np.diff(phi(Ls, r), 2)
    ok &= (np.all(d2 > -1e-15) if r < 1 else np.all(d2 < 1e-15)) if r not in (0., 1.) else np.allclose(d2, 0, atol=1e-14)
check("phi(L; r) convex for r<1, concave for r>1, linear for r in {0,1}", ok)
# trade-off along the equilibrium path: dL_old/dL_new = -r (1 - phi)/phi
worst = 0.
for r in (.05, .3, 1., 4.):
    for L in (.2, .5, .8, .95):
        e = 1e-6
        Ln = lambda x: .5 * phi(x, r) ** 2; Lo = lambda x: .5 * r * (1 - phi(x, r)) ** 2
        fd = (Lo(L + e) - Lo(L - e)) / (Ln(L + e) - Ln(L - e))
        worst = max(worst, abs(fd + r * (1 - phi(L, r)) / phi(L, r)))
check("equilibrium trade-off dL_old/dL_new = -r(1 - phi)/phi", worst < 1e-6, f"max err {worst:.1e}")
print("     cliff ratio phi(1)^2/phi(L)^2 at L = 0.833, 0.8, 0.667 for r = 0.1, 0.2, 0.3, 1:")
for r in (.1, .2, .3, 1.):
    print(f"       r={r:.1f}: " + ", ".join(f"{1/phi(L, r)**2:6.2f}" for L in (.833, .8, .667)))

# ---------------------------------------------------------------------------------------------- 2
print("2. Thm F2: two-level closed form (GD, commuting); exact block representation (heavy ball)")
worst = 0.
for trial in range(400):
    kap = 10 ** rng.uniform(-.5, 3); r = [0., .05, .3, 1., 4.][trial % 5]
    hn = F.kappa_to_h(kap) * .1      # beta = 0 with the same eta: keep eta h <= 1
    ho = r * hn
    if ETA.max() * max(hn, ho) > 1:
        continue
    p, q = rng.uniform(0, 1, 2); q = 1. if trial % 7 == 0 else q
    tau = rng.integers(1, R - 1); y0 = rng.uniform(0, 1)
    lam = np.r_[np.full(tau, p), np.full(R - tau, q)]
    yR = F.sim_gd(lam, hn, ho, y0)[0, 0]
    hx = lambda x: hn * (1 - x + x * r)
    Pp, Pq = np.prod(1 - ETA[:tau] * hx(p)), np.prod(1 - ETA[tau:] * hx(q))
    fp = phi(p, r) if hx(p) > 0 else 0.
    fq = phi(q, r) if hx(q) > 0 else 0.
    yt = fp + (y0 - fp) * Pp if hx(p) > 0 else y0
    cf = fq + (yt - fq) * Pq if hx(q) > 0 else yt
    worst = max(worst, abs(cf - yR))
check("y_R = phi(q) + (y_tau - phi(q)) prod(1 - eta h(q)), y_tau likewise (400 cases incl. r = 0, q = 1)", worst < 1e-12, f"max err {worst:.1e}")
# heavy ball: y_R - phi(q) = e1^T Phi_q(R, tau) (z_tau - (phi(q), 0))
worst = 0.
for trial in range(100):
    kap = 10 ** rng.uniform(0, 3); r = rng.choice([.05, .3, 1., 3.]); hn = F.kappa_to_h(kap); ho = r * hn
    p, q = rng.uniform(0, 1, 2); tau = rng.integers(1, R - 1)
    lam = np.r_[np.full(tau, p), np.full(R - tau, q)]
    yR, P = F.sim(lam, hn, ho, 1., path=True)
    # recompute the tail from z_tau by the homogeneous recursion around phi(q)
    y = P[tau, 0, 0]; u = 0.
    # need u_tau: rerun prefix
    yy, uu = 1., 0.
    for t in range(tau):
        uu = .9 * uu + p * ho * (yy - 1) + (1 - p) * hn * yy; yy = yy - ETA[t] * uu
    e, w = yy - phi(q, r), uu
    hq = hn * (1 - q + q * r)
    for t in range(tau, R):
        w = .9 * w + hq * e; e = e - ETA[t] * w
    worst = max(worst, abs(phi(q, r) + e - yR[0, 0]))
check("heavy ball: prefix enters only through the homogeneous q-block propagator", worst < 1e-11, f"max err {worst:.1e}")

# ---------------------------------------------------------------------------------------------- 3
print("3. Thm F3: GD monotonicity (no S2b sign) and counterexample hunts at the hypothesis boundaries")


def dyR_dlam(lam, hn, ho, y0, eta, beta=0.):
    """exact central difference (y_R is affine in each lam_s)"""
    base = F.sim(lam, hn, ho, y0, 0., eta, beta)[0, 0]
    out = np.empty(len(lam))
    for s in range(len(lam)):
        l2 = lam.copy(); l2[s] += 1.
        out[s] = F.sim(l2, hn, ho, y0, 0., eta, beta)[0, 0] - base
    return out


Rs = 60
eta_s = F.m.cosine(Rs, .5, .005)
neg, n = 0, 0
for trial in range(300):
    hn, r = rng.uniform(.01, 2), rng.choice([0., .1, .5, 1., 2., 10.])
    ho = r * hn
    sc = 1 / (eta_s.max() * max(hn, ho, 1e-12))
    hn, ho = hn * min(1, sc), ho * min(1, sc)        # enforce eta h_t <= 1
    lam = rng.uniform(0, 1, Rs); y0 = rng.uniform(0, 1)
    g = dyR_dlam(lam, hn, ho, y0, eta_s)
    neg += np.sum(g < -1e-14); n += Rs
check("GD, eta h_t <= 1, y0 in [0,1]: every dy_R/dlam_s >= 0 (300 random cases x 60 steps)", neg == 0, f"{neg}/{n} negative")
# boundary hunts
found = {}
for trial in range(3000):
    hn, r = rng.uniform(.01, 2), rng.choice([.1, .5, 2., 10.])
    ho = r * hn
    case = trial % 3
    sc = 1 / (eta_s.max() * max(hn, ho))
    if case == 0:          # step condition violated: eta h up to 2.5
        k = rng.uniform(1.05, 2.5) * sc; y0 = rng.uniform(0, 1)
    elif case == 1:        # start outside [0, 1]
        k = min(1, sc); y0 = rng.choice([-1., 2.])
    else:                  # heavy ball beta = 0.9 inside the GD step condition
        k = min(1, sc) * .5; y0 = rng.uniform(0, 1)
    lam = rng.uniform(0, 1, Rs)
    g = dyR_dlam(lam, hn * k, ho * k, y0, eta_s, .9 if case == 2 else 0.)
    if g.min() < -1e-10 and case not in found:
        found[case] = (hn * k * eta_s.max(), r, y0, g.min())
for case, lab in ((0, "eta h_t > 1"), (1, "y0 outside [0,1]"), (2, "heavy ball beta=0.9")):
    print(f"     hunt [{lab}]: " + (f"violation found (eta_max h_n={found[case][0]:.2f}, r={found[case][1]}, y0={found[case][2]}, min dy_R/dlam={found[case][3]:.2e})"
                                   if case in found else "no violation in 1000 draws"))
check("each hypothesis of F3 is needed (violations found when dropped)", len(found) == 3)

# S2b-sign size at the harness setting (heavy ball): fixed tail, prefix 0 vs 0.2
print("     harness heavy ball, fixed tail 0.8 for the last 600 updates, prefix 0 vs 0.2 (T0Q80 - T2Q80):")
T0 = np.r_[np.zeros(R // 2), np.full(R // 2, .8)]; T2 = np.r_[np.full(R // 2, .2), np.full(R // 2, .8)]
KAP = np.geomspace(.1, 2e4, 161)
for r in (0., .1, .3, 1., 3.):
    hn = F.kappa_to_h(KAP); ok = np.maximum(KAP, KAP * r) <= 3e4
    y0_, y2_ = F.sim([T0, T2], hn[ok], r * hn[ok], 1.)
    dl = y0_ ** 2 - y2_ ** 2              # newest loss difference per unit c (positive = prefix 0 worse = S2b sign)
    j = np.argmax(dl)
    print(f"       r={r:3.1f}: max over kappa of [y_R^2(T0) - y_R^2(T2)] = {dl.max():+.2e} at kappa {KAP[ok][j]:.0f}; "
          f"min {dl.min():+.2e}; level scale y_R^2(T2) median {np.median(y2_**2):.2f}")

# ---------------------------------------------------------------------------------------------- 4
print("4. Thm F4: finite buffer with a time-varying schedule (isotropic T4 model)")
p, h0, sigma = 12, .6, .5
worst = 0.
for m_ in (4, 11, 12, 13, 30):
    for trial in range(4):
        a, b = rng.standard_normal(p), rng.standard_normal(p)
        X = np.sqrt(h0) * rng.standard_normal((m_, p)); eps = sigma * rng.standard_normal(m_)
        Yb = X @ a + eps
        lam = [F.late(.5, .5), F.span_ramp(.4, 1.), rng.uniform(0, 1, R), np.full(R, 1.)][trial]
        th, v = a.copy(), np.zeros(p)
        for t in range(R):
            g = lam[t] * X.T @ (X @ th - Yb) / m_ + (1 - lam[t]) * h0 * (th - b)
            v = .9 * v + g; th = th - ETA[t] * v
        G = X.T @ X / m_ / h0
        mu, V = np.linalg.eigh(G); mu = np.clip(mu, 0, None); mu[mu < 1e-10] = 0.
        dk = V.T @ (a - b); nk = V.T @ (np.linalg.pinv(X) @ eps)
        Yk = F.sim(lam, h0, h0 * mu, 1.)[0]; Pk = F.sim(lam, h0, h0 * mu, 0.)[0]
        pred = V @ (dk * Yk + nk * Pk) + b
        worst = max(worst, np.linalg.norm(pred - th) / np.linalg.norm(th))
check("per-draw: theta_R - b = sum_k (delta_k Y_k + n_k Psi_k) v_k (m in {4, 11, 12, 13, 30}, p = 12)", worst < 1e-8, f"max rel err {worst:.1e}")
# conditional expectation over the buffer noise (X fixed)
m_, Nmc = 8, 4000
X = np.sqrt(h0) * rng.standard_normal((m_, p)); a, b = rng.standard_normal(p), rng.standard_normal(p)
lam = F.late(.4, .5)
G = X.T @ X / m_ / h0; mu, V = np.linalg.eigh(G); mu[mu < 1e-10] = 0.
Yk = F.sim(lam, h0, h0 * mu, 1.)[0]; Pk = F.sim(lam, h0, h0 * mu, 0.)[0]
dk = V.T @ (a - b)
Enew = .5 * h0 * np.sum(dk ** 2 * Yk ** 2 + np.where(mu > 0, sigma ** 2 / (h0 * m_ * np.where(mu > 0, mu, 1)), 0) * Pk ** 2)
Eold = .5 * h0 * np.sum(dk ** 2 * (1 - Yk) ** 2 + np.where(mu > 0, sigma ** 2 / (h0 * m_ * np.where(mu > 0, mu, 1)), 0) * Pk ** 2)
# Monte Carlo by linearity (theta_R affine in eps): theta_R = th(eps=0) + J eps, J from the per-draw formula
J = V @ (Pk[:, None] * (V.T @ np.linalg.pinv(X)))
th0 = V @ (dk * Yk) + b
E = sigma * rng.standard_normal((Nmc, m_))
TH = th0 + E @ J.T
Ln = .5 * h0 * np.sum((TH - b) ** 2, 1); Lo = .5 * h0 * np.sum((TH - a) ** 2, 1)
zn = (Ln.mean() - Enew) / (Ln.std() / np.sqrt(Nmc)); zo = (Lo.mean() - Eold) / (Lo.std() / np.sqrt(Nmc))
check("E[L_new | X], E[L_old | X] - sigma^2/2 formulas vs Monte Carlo over buffer noise", abs(zn) < 3.5 and abs(zo) < 3.5, f"z = {zn:+.2f}, {zo:+.2f}")

# ---------------------------------------------------------------------------------------------- 5
print("5. Prop F5 (non-EQ freezing threshold, constant lam) on the T4-REVIEW cases (p = 100, c = sigma^2/(h0 d) = 5, kappa0 = 120)")
p, c_ = 100, 5.
hgrid = np.r_[0., np.geomspace(1e-4, 80, 4000)]
rho_tab = np.array([F.m.free_response(ETA, h) for h in hgrid])
rho = lambda h: np.interp(h, hgrid, rho_tab)
h0 = 1.
lams = np.r_[np.linspace(0, .99, 100), np.linspace(.99, .9999, 200)]


def EF(lmb, mu_all, w, nu):
    g = 1 - lmb + lmb * mu_all
    q = np.where(g > 0, (1 - rho(h0 * g)) / np.where(g > 0, g, 1), 0.)
    return np.sum((1 - w - (1 - lmb) * q) ** 2 + nu * lmb ** 2 * mu_all * q ** 2)   # units of h0 d / 2


for w, m_ in ((.3, 10), (.5, 10), (.8, 10), (.8, 50), (.3, 50), (.5, 50)):
    nu = c_ / m_
    vals = np.zeros(len(lams)); lhs, rhs = [], []
    for k in range(40):
        Z = rng.standard_normal((m_, p)); mu_all = np.r_[np.linalg.eigvalsh(Z @ Z.T / m_), np.zeros(p - m_)]
        vals += np.array([EF(l, mu_all, w, nu) for l in lams]) / 40
        span = mu_all[:m_]
        rhs.append(m_ * (1 - w) ** 2 + nu * np.sum(1 / span))
    lam1 = .9
    lb = (p - m_) * min((rho(h0 * (1 - l)) - w) ** 2 for l in np.linspace(0, lam1, 901))
    rh = np.mean(rhs)
    am = lams[np.argmin(vals)]
    pred = lb > rh
    print(f"     w={w} m={m_}: lower bound on [0,0.9] (p-m) min(rho-w)^2 = {lb:6.2f};  r(1-w)^2 + nu tr G+ = {rh:6.2f}  -> "
          f"predicts argmin in (0.9, 1]: {pred};  actual argmin {am:.4f} (E[F]-C in units h0 d/2: {vals.min():.3f})")
    check(f"F5 condition consistent with the exact curve (w={w}, m={m_})", (not pred) or am > lam1)
# rho in [0, 1] on the relevant range (needed for the bound S <= r(1-w)^2 + nu tr G+)
hh = np.geomspace(1e-4, 2.5, 3000)
rr = np.array([F.m.free_response(ETA, h) for h in hh])
print(f"     rho(h) on [1e-4, 2.5] (kappa up to 300): min {rr.min():+.2e}, max {rr.max():.4f}; "
      f"heavy ball makes rho slightly negative, so the S-bound uses (1 + |min rho|)^2 = {(1 + abs(min(rr.min(), 0)))**2:.6f}")

print("\n" + ("ALL PASS" if not FAILS else f"FAILED: {FAILS}"))
