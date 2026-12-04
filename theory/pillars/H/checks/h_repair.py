"""Pillar H: checks for the repairs made after the adversarial review (REVIEW.md). Run from theory/:
    python3 pillars/H/checks/h_repair.py
(R1) Thm H2 in raw units (bulk not at its optimum): new formula vs the exact series coefficient V_1, and the
     size of the error of the old y-unit formula (the reviewer's counterexample).
(R2) Cor H3: full lam(1-lam) constant 1/2 sum (2W + Gamma C)(lam - 1/2)^2; label part ramp vs reversed
     closed form (non-zero when sigma_o^2 != sigma_n^2).
(R3) Prop H4 one-direction threshold with label noise: lam = 1 noisier iff y < 3/8 + (s_o - s_n)/(4c).
(R4) Prop H7 sign is not general: a new-specific-block example where noise favours EARLY replay.
(R5) Reading 4 counterexample: rho > 1 inside model M + noise (slow conflict direction + bulk).
(R6) E2-3 sampling scheme: table (i) under iid AND under stratified (fixed old count) sampling.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import h_lib as H  # noqa: E402
import model as m1  # noqa: E402
import model2 as m2  # noqa: E402

ok = True


def report(name, err, tol, le=True):
    global ok
    good = (err <= tol) if le else (err >= tol)
    ok &= bool(good)
    print(f"[{'PASS' if good else 'FAIL'}] {name}: {err:.3e} ({'tol' if le else 'need >='} {tol:.3g})")


# ------------------------------------------------------------------ helpers with a general start x0
def path_x0(spec, lam, eta, x0, beta=.9):
    R, n = len(eta), len(spec.h)
    X = np.empty((R + 1, n))
    x, v = np.array(x0, float), np.zeros(n)
    X[0] = x
    for t in range(R):
        v = beta * v + spec.h * (x - lam[t] * spec.D)
        x = x - eta[t] * v
        X[t + 1] = x
    return X


def V1_series_x0(spec, lam, eta, x0, beta=.9, s_o=0., s_n=0.):
    """First-order covariance recursion (Thm H1(c), k = 1) from a general deterministic start x0."""
    h, k = spec.h, spec.k
    X = path_x0(spec, lam, eta, x0, beta)
    sxx, sxv, svv = 0 * h, 0 * h, 0 * h
    for t in range(len(eta)):
        e = eta[t]
        Nd = H._noise_diag(spec, lam[t], X[t], 0 * h, s_o, s_n, 1.0)
        a11, a12, a21, a22 = 1 - e * h, -e * beta, h, beta
        sxx, sxv, svv = (a11 * a11 * sxx + 2 * a11 * a12 * sxv + a12 * a12 * svv + e * e * Nd,
                         a11 * a21 * sxx + (a11 * a22 + a12 * a21) * sxv + a12 * a22 * svv - e * Nd,
                         a21 * a21 * sxx + 2 * a21 * a22 * sxv + a22 * a22 * svv + Nd)
    return .5 * np.sum(k * h * sxx)


def V1_raw(spec, lam, eta, x0, beta=.9, s_o=0., s_n=0., yunits=False):
    """Thm H2 (repaired, raw units): with r_i(s) = h_i (x_is - lam_s Delta_i)^2,
    V1 = 1/2 sum_s [ sum_i k_i G_i^2 (r_i + 2 lam(1-lam) c_i) + Gamma (sum_j k_j (r_j + lam(1-lam) c_j) + s_lam) ].
    yunits=True reproduces the ORIGINAL statement, which wrote r_i = c_i (y_i - lam)^2 and so set r_i = 0
    whenever Delta_i = 0."""
    R = len(eta)
    G = H.kernels(spec, eta, beta).T                    # (R, n)
    X = path_x0(spec, lam, eta, x0, beta)[:R]
    r = spec.h * (X - lam[:, None] * spec.D) ** 2
    if yunits:
        r = np.where(spec.D == 0, 0.0, r)
    ml = (lam * (1 - lam))[:, None]
    k, c = spec.k, spec.c
    Gam = (k * G ** 2).sum(1)
    per = (k * G ** 2 * (r + 2 * ml * c)).sum(1)
    S = (k * (r + ml * c)).sum(1) + lam * s_o + (1 - lam) * s_n
    return .5 * np.sum(per + Gam * S)


# ================================================================== (R1)
print("(R1) Thm H2 with a bulk direction away from its optimum (reviewer's counterexample)")
R = 300
eta = m1.cosine(R, .05, 1e-4)
spec = H.Spec([.4, .02], [1., 0.])
lam = m1.ramp(R)
for xb in [1.0, 0.0]:
    x0 = np.array([1.0, xb])
    ex = V1_series_x0(spec, lam, eta, x0)
    new = V1_raw(spec, lam, eta, x0)
    old = V1_raw(spec, lam, eta, x0, yunits=True)
    print(f"   x_bulk,0 = {xb}: exact V1 {ex:.6e}; repaired H2 {new:.6e}; original (y-unit) H2 {old:.6e}; "
          f"original rel err {abs(old - ex) / ex:.2e}")
    report(f"repaired H2 = exact V1 (x_bulk,0 = {xb}), rel", abs(new - ex) / ex, 1e-12)
# random multi-direction case with label noise, multiplicities and several off-optimum bulks
rng = np.random.default_rng(7)
worst = 0
for trial in range(5):
    n = 6
    hs = 10 ** rng.uniform(-2.5, -.3, n)
    Ds = np.r_[rng.standard_normal(3), 0., 0., 0.]
    ks = np.r_[1, 1, 2, 5, 30, 200].astype(float)
    sp = H.Spec(hs, Ds, ks)
    x0 = np.r_[Ds[:3] * rng.uniform(.5, 1.5, 3), rng.standard_normal(3)]
    l = rng.uniform(0, 1, R)
    ex = V1_series_x0(sp, l, eta, x0, s_o=.07, s_n=.02)
    worst = max(worst, abs(V1_raw(sp, l, eta, x0, s_o=.07, s_n=.02) - ex) / ex)
report("repaired H2 = exact V1, 5 random cases (bulks off optimum, multiplicity, label noise), rel", worst, 1e-12)

# ================================================================== (R2)
print("(R2) Cor H3: full lam(1-lam) constant; label part ramp vs reversed")
for setting, S in [("MNIST", H.MNIST), ("CIFAR R=1000", H.CIFAR)]:
    R, hi, lo = S["R"], S["hi"], S["lo"]
    eta = m1.cosine(R, hi, lo)
    spec = H.kappa_spec(list(np.geomspace(20, 400, 9)), [1.] * 9, R, hi).plus(H.bulk_spec(100., 50, R, hi))
    ramp, const, rev = m1.ramp(R), np.full(R, .5), m1.ramp(R)[::-1].copy()
    so, sn = 1.0, 0.0
    P = {nm: H.V1_kernel(spec, l, eta, s_o=so, s_n=sn, parts=True)[1] for nm, l in [("ramp", ramp), ("const", const), ("rev", rev)]}
    G = H.kernels(spec, eta)
    W = (spec.k * spec.c * G.T ** 2).sum(1)
    Gam = (spec.k * G.T ** 2).sum(1)
    C = np.sum(spec.k * spec.c)
    pred = .5 * np.sum((2 * W + Gam * C) * (ramp - .5) ** 2)
    got = (P["const"]["mix"] + P["const"]["cross"]) - (P["ramp"]["mix"] + P["ramp"]["cross"])
    report(f"{setting}: (mix+cross)(const) - (mix+cross)(ramp) = 1/2 sum (2W + Gamma C)(lam-1/2)^2, rel",
           abs(got - pred) / pred, 1e-12)
    lab = P["rev"]["label"] - P["ramp"]["label"]
    lab_pred = .5 * np.sum(Gam * (rev - ramp)) * (so - sn)
    report(f"{setting}: label(rev) - label(ramp) = 1/2 (s_o - s_n) sum Gamma (rev - ramp), rel",
           abs(lab - lab_pred) / abs(lab_pred), 1e-12)
    print(f"   {setting}: label(rev) - label(ramp) = {lab:+.4e} with s_o = 1, s_n = 0 (0 when s_o = s_n)")
# the reviewer's one-direction instance: R = 300, h = 1, s_o = 1, s_n = 0
R = 300
eta = m1.cosine(R, .05, 1e-4)
sp = H.Spec([1.0], [1.0])
ramp, rev = m1.ramp(R), m1.ramp(R)[::-1].copy()
Pr = H.V1_kernel(sp, ramp, eta, s_o=1., s_n=0., parts=True)[1]
Pv = H.V1_kernel(sp, rev, eta, s_o=1., s_n=0., parts=True)[1]
print(f"   R = 300, cosine .05 -> 1e-4 (t/(R-1)), h = 1: label(ramp) - label(rev) = {Pr['label'] - Pv['label']:+.4e}")

# ================================================================== (R3)
print("(R3) Prop H4, one direction with label noise: lam = 1 noisier iff y < 3/8 + (s_o - s_n)/(4c)")
worst_sign = 0
rng = np.random.default_rng(11)
for trial in range(2000):
    h, D = 10 ** rng.uniform(-2, 0.5), rng.uniform(.2, 3) * rng.choice([-1, 1])
    so, sn = rng.uniform(0, 3, 2)
    y = rng.uniform(-1, 2)
    sp = H.Spec([h], [D])
    x = np.array([y * D])
    diff = H._noise_diag(sp, 1., x, np.zeros(1), so, sn, 1)[0] - H._noise_diag(sp, .5, x, np.zeros(1), so, sn, 1)[0]
    closed = h ** 2 * D ** 2 * (.75 - 2 * y) + .5 * h * (so - sn)
    worst_sign = max(worst_sign, abs(diff - closed) / (abs(closed) + h ** 2 * D ** 2))
report("b[N(1) - N(1/2)] = c h (3/4 - 2y) + h (s_o - s_n)/2, 2000 random cases, rel", worst_sign, 1e-12)
sp = H.Spec([1.], [1.])
d = H._noise_diag(sp, 1., np.array([.9]), np.zeros(1), 3., 0., 1)[0] - H._noise_diag(sp, .5, np.array([.9]), np.zeros(1), 3., 0., 1)[0]
print(f"   reviewer's case y = 0.9, h = Delta = 1, s_o = 3, s_n = 0: b[N(1) - N(1/2)] = {d:+.4f} "
      f"(threshold 3/8 + 3/4 = 1.125 > 0.9, so lam = 1 noisier: consistent)")

# ================================================================== (R4)
print("(R4) Prop H7 has no sign: new-specific block only")
R = 200
eta = m1.cosine(R, .1, 1e-3)
ramp, rev, const = m1.ramp(R), m1.ramp(R)[::-1].copy(), np.full(R, .5)
a_ = np.array([1., 0., 0.]); b_ = np.zeros(3)
cases = {"old-specific block only": (np.diag([.5, .8, 0.]), np.diag([.5, 0., 0.])),
         "new-specific block only": (np.diag([.5, 1e-3, 1e-3]), np.diag([.5, 1e-3, .8]))}
signs = {}
for nm, (Ho, Hn) in cases.items():
    v = {}
    for ln, l in [("ramp", ramp), ("rev", rev), ("const", const)]:
        ph, ob = m2.two_task(Ho, a_, Hn, b_, l, eta, .6, .9)
        bb = 1e7
        mu, cv = m2.moments(ph, a_, bb)
        v[ln] = bb * (ob.expected(mu, cv) - ob(m2.simulate(ph, a_)[0]))
    signs[nm] = (v["rev"] - v["ramp"]) / v["const"]
    print(f"   {nm:26s} (V1(rev) - V1(ramp)) / V1(const) = {signs[nm]:+.4f}")
report("the two block families give opposite signs (product < 0)", -signs["old-specific block only"] * signs["new-specific block only"], 0., le=False)

# ================================================================== (R5)
print("(R5) Reading 4 counterexample: rho > 1 inside model M + noise (no label noise)")
R = 1200
eta = m1.cosine(R, .01, 1e-4)
ramp, const = m1.ramp(R), np.full(R, .5)


def rho_cell(kappa, kb, Nb, sampling="iid"):
    sp = H.kappa_spec([kappa], [1.], R, .01).plus(H.bulk_spec(kb, Nb, R, .01))
    nd = H._noise_diag
    if sampling == "strat":
        H._noise_diag = _strat
    try:
        out = {}
        for b in [200., 1600.]:
            Er, Fr, _ = H.moments(sp, ramp, eta, b, .5)
            Ec, Fc, _ = H.moments(sp, const, eta, b, .5)
            out[b] = (Ec - Fc) - (Er - Fr)
        A = Fc - Fr
    finally:
        H._noise_diag = nd
    return A, out[200.], out[1600.], (A + out[1600.]) / (A + out[200.]), (Er - Fr) / Fr


def _strat(spec, lam_t, x, P, s_o, s_n, b):
    """Stratified sampling (old count fixed at lam b, treated as exact): no mixture covariance term."""
    h, D, k = spec.h, spec.D, spec.k
    e2 = (x - lam_t * D) ** 2 + P
    mix = lam_t * (1 - lam_t)
    S = np.sum(k * h * (e2 + mix * D ** 2)) + lam_t * s_o + (1 - lam_t) * s_n
    return (h ** 2 * (e2 + mix * D ** 2) + h * S) / b


for kappa, kb, Nb in [(1., 2., 1e5), (.5, 5., 3e4), (3., 1., 1e5), (1., 2., 0.)]:
    for smp in ["iid", "strat"]:
        A, B2, B16, rho, ex = rho_cell(kappa, kb, Nb, smp)
        print(f"   kappa {kappa:4.1f}, kappa_b {kb:3.0f}, N_b {Nb:7.0e}, {smp:5s}: A {A:+.3e}, B(200) {B2:+.3e}, "
              f"B(1600) {B16:+.3e}, rho {rho:.4f}, noise/F_det (ramp, 200) {ex:.2f}")
A, B2, B16, rho, _ = rho_cell(1., 2., 1e5)
report("rho > 1.1 attained inside model M + noise (kappa 1, bulk 1e5 at kappa_b 2)", rho, 1.1, le=False)

# ================================================================== (R6)
print("(R6) E2-3 table (i), iid vs stratified sampling (no bulk), MNIST and CIFAR settings")
import h_e2 as E  # noqa: E402
for setting, S in [("MNIST", H.MNIST), ("CIFAR R=1000", H.CIFAR)]:
    R, hi, lo = S["R"], S["hi"], S["lo"]
    eta = m1.cosine(R, hi, lo)
    for name, (ks, cs) in E.SPECTRA.items():
        spec = H.kappa_spec(ks, cs, R, hi, E.BETA)
        row = []
        for smp in ["iid", "strat"]:
            nd = H._noise_diag
            if smp == "strat":
                H._noise_diag = _strat
            try:
                s = E.summarize(spec, eta, R)
            finally:
                H._noise_diag = nd
            row.append(s)
        print(f"   {setting:12s} {name:30s} iid: f {row[0]['f']:.2e} rho {row[0]['rho']:.5f} rho_B {row[0]['rhoB']:.4f} | "
              f"strat: f {row[1]['f']:.2e} rho {row[1]['rho']:.5f} rho_B {row[1]['rhoB']:.4f}")

# ================================================================== (R7)
print("(R7) E2-4: the tabulated N_b* (h_e2.py table (ii)) is the POLE of rho (A + B(200) = 0), not a crossing")
R, hi, lo = H.MNIST["R"], H.MNIST["hi"], H.MNIST["lo"]
eta = m1.cosine(R, hi, lo)
npole = 0
for name, kb, Nst in [("single k=100", 100., 7299.), ("single k=146", 100., 7482.), ("single k=50", 1000., 729.3),
                      ("log-unif [2,2000] c~k^-1/2", 10., 4.457e4)]:
    base = H.kappa_spec(*E.SPECTRA[name], R, hi, E.BETA)
    rr = []
    with np.errstate(all="ignore"):
        for fac in [.97, 1., 1.03]:
            s_ = E.summarize(base.plus(H.bulk_spec(kb, Nst * fac, R, hi)), eta, R)
            rr.append((s_["rho"], s_["A"] + s_["B200"], s_["excess"]))
    print(f"   {name:28s} kappa_b {kb:5.0f}: rho at 0.97/1/1.03 N_b* = " + ", ".join(f"{r:.3g}" for r, _, _ in rr)
          + "; A + B(200) = " + ", ".join(f"{a:+.2e}" for _, a, _ in rr))
    npole += int(rr[0][1] > 0 and rr[2][1] < 0 and rr[0][0] > .5)
report("cells where A + B(200) changes sign across N_b* with rho > 0.5 just below it (pole, of 4)", npole, 4, le=False)

# ================================================================== (R8)
print("(R8) E2-4 repaired: rho over bulk sizes BEFORE the pole (A + B(200) > 0), all 18 cells per setting;")
print("     where rho reaches 0.5 before the pole, the genuine crossing N_x (log bisection) and the state there")
cross_excess = []
for setting, S in [("MNIST", H.MNIST), ("CIFAR R=1000", H.CIFAR)]:
    R, hi, lo = S["R"], S["hi"], S["lo"]
    eta = m1.cosine(R, hi, lo)
    ramp = m1.ramp(R)
    print(f"   {setting}: {'spectrum':28s} {'kappa_b':>7s} {'min rho':>8s} {'pole N_b':>9s} | {'N_x':>9s} {'rho_B':>7s} {'noise/F_det':>11s} {'amplif.':>8s} {'loss cut':>8s}")
    for name, (ks, cs) in E.SPECTRA.items():
        base = H.kappa_spec(ks, cs, R, hi, E.BETA)
        for kb in [10., 100., 1000.]:
            f = lambda N: E.summarize(base.plus(H.bulk_spec(kb, N, R, hi)), eta, R)  # noqa: E731
            mn, pole, lo_N, hi_N = np.inf, None, None, None
            with np.errstate(all="ignore"):
                prev = 1.0
                for N in np.geomspace(1, 2e5, 121):
                    s_ = f(N)
                    if not (np.isfinite(s_["rho"]) and s_["A"] + s_["B200"] > 0):
                        pole = N
                        break
                    mn = min(mn, s_["rho"])
                    if s_["rho"] <= .5 and lo_N is None:
                        lo_N, hi_N = prev, N
                    prev = N
                tail = ""
                if lo_N is not None:
                    a_, b_ = lo_N, hi_N
                    for _ in range(40):
                        mid = np.sqrt(a_ * b_)
                        if f(mid)["rho"] > .5:
                            a_ = mid
                        else:
                            b_ = mid
                    s_ = f(b_)
                    spec = base.plus(H.bulk_spec(kb, b_, R, hi))
                    E200, _ = E.agg(spec, ramp, eta, 200.)
                    E1600, _ = E.agg(spec, ramp, eta, 1600.)
                    cross_excess.append(s_["excess"])
                    tail = f"{b_:9.3g} {s_['rhoB']:7.4f} {s_['excess']:11.3g} {s_['amp']:8.1f} {(E200 - E1600) / E200:8.3f}"
            ps = "none" if pole is None else f"{pole:.3g}"
            print(f"   {setting}: {name:28s} {kb:7.0f} {mn:8.4f} {ps:>9s} | {tail}")
print(f"   genuine pre-pole crossings: {len(cross_excess)}; noise/F_det there in [{min(cross_excess):.3g}, {max(cross_excess):.3g}]")
report("every genuine rho = 0.5 crossing needs b = 200 noise >= 0.5 x F_det (min noise/F_det at crossings)", min(cross_excess), .5, le=False)

print("ALL PASS" if ok else "SOME CHECKS FAILED")
