"""Pillar H checks. Run from theory/:
    python3 pillars/H/checks/h_check.py
Each block prints PASS/FAIL against a stated tolerance. Seed 20261118.
(0) Lemma H0: diagonal noise formula vs model2.grad_noise_cov (rotated, shared H).
(1) h_lib exact moments (eigenbasis, diagonal blocks only) vs model2.moments (full matrices) -> Lemma H1.
(2) Thm H1(a,b) in the general model M2 (non-commuting H_o != H_n, stream with reset): exact
    E[F] = F_det + 1/2 sum_s tr(Pbar_{s+1} B_s N_s B_s^T).
(3) Thm H1(c): E[F] is a polynomial in 1/b with zero constant term and coefficients V_k >= 0;
    Thm H2: V_1 in kernel form equals the series coefficient; b (E[F] - F_det) -> V_1 at rate 1/b.
(4) Literal-minibatch Monte Carlo vs exact (z-scores with SEs).
(5) Cor H3: decomposition of the ramp-minus-constant noise advantage; reversal symmetry of the
    lam(1-lam) parts; tracking part breaks it.
(6) Prop H5: per-coordinate curvature bound and joint non-convexity (explicit example).
(7) Thm H6: large-b limit of constrained optima selects argmin V_1 on the deterministic optimal set.
(8) Prop H4: lam = 1 vs lam = 1/2 noise comparison (exact condition), and boundary attempts."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import h_lib as H  # noqa: E402
import model as m1  # noqa: E402
import model2 as m2  # noqa: E402

rng = np.random.default_rng(20261118)
ok = True


def report(name, err, tol, le=True):
    global ok
    good = (err <= tol) if le else (err >= tol)
    ok &= bool(good)
    print(f"[{'PASS' if good else 'FAIL'}] {name}: {err:.3e} ({'tol' if le else 'need >='} {tol:.3g})")


def rel(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-300)


# ============================================================ (0) Lemma H0
print("(0) Lemma H0: diagonal noise covariance in the eigenbasis")
worst = 0
for trial in range(6):
    n = 5
    spec = H.Spec(np.exp(rng.uniform(-3, 0, n)), rng.standard_normal(n))
    Hm, a, bvec, V = H.to_full(spec, rng)
    lam = rng.uniform(0, 1)
    so, sn = rng.uniform(0, .5, 2)
    phases, _ = m2.two_task(Hm, a, Hm, bvec, np.array([lam]), np.array([.1]), .5, sigma2_o=so, sigma2_n=sn)
    th = bvec + rng.standard_normal(n)
    Pc = m2.rand_spd(rng, n, .01, .3)        # covariance of theta (any PSD)
    S = Pc + np.outer(th, th)
    b = int(rng.integers(1, 50))
    Nfull = m2.grad_noise_cov(phases[0], 0, th, S, b)
    Ne = V.T @ Nfull @ V                      # eigenbasis
    x = V.T @ (th - bvec)
    Pd = np.diag(V.T @ Pc @ V)
    # h_lib formula uses only diagonal variances: valid because S enters via tr(H S) and diag(H S H)
    Nd = H._noise_diag(spec, lam, x, Pd, so, sn, b)
    worst = max(worst, rel(np.diag(Ne), Nd))
report("diag of model2.grad_noise_cov (eigenbasis) vs Lemma H0 formula, 6 random cases, rel", worst, 1e-12)

# ============================================================ (1) moments vs model2
print("(1) exact moments: h_lib (diagonal 2x2 blocks) vs model2.moments (full d x d)")
worst = 0
for trial, (beta, R, hi, b) in enumerate([(.9, 120, .1, 4), (.5, 80, .3, 1), (0., 60, .5, 2), (.9, 200, .05, 32)]):
    n = 5
    spec = H.Spec(np.exp(rng.uniform(-2, .5, n)), rng.standard_normal(n))
    Hm, a, bvec, V = H.to_full(spec, rng)
    eta = m1.cosine(R, hi, 1e-3)
    lam = rng.uniform(0, 1, R)
    w = rng.uniform(.3, .8)
    so, sn = rng.uniform(0, .3, 2)
    phases, obj = m2.two_task(Hm, a, Hm, bvec, lam, eta, w, beta, sigma2_o=so, sigma2_n=sn)
    mu, cov = m2.moments(phases, a, b)
    EF2 = obj.expected(mu, cov)
    EF1, Fd1, P1 = H.moments(spec, lam, eta, b, w, beta, 1.0, so, sn)
    worst = max(worst, abs(EF1 - EF2) / abs(EF2), rel(P1, np.diag(V.T @ cov @ V)))
report("E[F] and Var(theta_R) per eigendirection, 4 cases (beta .9/.5/0, b 1..32), rel", worst, 1e-11)

# ============================================================ (2) Thm H1(a,b) in M2
print("(2) Thm H1(a,b): E[F] = F_det + 1/2 sum_s tr(Pbar_{s+1} B N_s B^T), general M2")


def h1_identity(phases, obj, theta0, b):
    """Return (exact E[F] from model2.moments, F_det + transported-noise sum)."""
    d = len(theta0)
    mu, cov, hist = m2.moments(phases, theta0, b, path=True)
    EF = obj.expected(mu, cov)
    thT, _ = m2.simulate(phases, theta0)
    Fd = obj(thT)
    # states before each step: (mean, cov) of theta
    pre = [(np.asarray(theta0, float), np.zeros((d, d)))] + hist[:-1]
    # build step list
    steps = []
    for ph in phases:
        Ho, fo, Hn, fn = ph.mats()
        for t in range(len(ph.lam)):
            steps.append((ph, t, ph.reset_v and t == 0))
    I = np.eye(d)
    Pbar = np.zeros((2 * d, 2 * d))
    Pbar[:d, :d] = obj.Q
    tot = 0.0
    for j in range(len(steps) - 1, -1, -1):
        ph, t, reset = steps[j]
        Ho, fo, Hn, fn = ph.mats()
        K = Hn + ph.lam[t] * (Ho - Hn)
        e = ph.eta[t]
        A = np.block([[I - e * K, -e * ph.beta * I], [K, ph.beta * I]])
        B = np.concatenate([-e * I, I])
        mu_t, cov_t = pre[j]
        N = m2.grad_noise_cov(ph, t, mu_t, cov_t + np.outer(mu_t, mu_t), b)
        tot += .5 * np.trace(Pbar @ B @ N @ B.T)
        Pbar = A.T @ Pbar @ A
        if reset:                              # z <- J z at the phase start (velocity zeroed)
            Pbar[d:, :] = 0
            Pbar[:, d:] = 0
    return EF, Fd + tot


worst = 0
for trial in range(3):
    d = 4
    Ho, Hn = m2.rand_spd(rng, d, .05, 2.), m2.rand_spd(rng, d, .05, 2.)
    a, bv = rng.standard_normal(d), rng.standard_normal(d)
    R = 60
    eta = m1.cosine(R, .1, 1e-3)
    lam = rng.uniform(0, 1, R)
    phases, obj = m2.two_task(Ho, a, Hn, bv, lam, eta, .6, .9, sigma2_o=.1, sigma2_n=.2)
    EF, idn = h1_identity(phases, obj, a, b=3)
    worst = max(worst, abs(EF - idn) / abs(EF))
    print(f"   two-task, ||[Ho,Hn]||_F = {m2.commutator_norm(Ho, Hn):.2f}: E[F] = {EF:.6f}, identity = {idn:.6f}")
# 3-task stream with velocity reset
d = 3
tasks = [m2.Task(m2.rand_spd(rng, d, .1, 2.), rng.standard_normal(d), .1) for _ in range(3)]
lams = [rng.uniform(0, 1, 40) for _ in range(2)]
etas = [m1.cosine(40, .1, 1e-3)] * 2
phases, obj = m2.stream(tasks, lams, etas, reset_v=True)
EF, idn = h1_identity(phases, obj, tasks[0].opt, b=2)
worst = max(worst, abs(EF - idn) / abs(EF))
print(f"   3-task stream with reset: E[F] = {EF:.6f}, identity = {idn:.6f}")
report("Thm H1(a,b) identity, non-commuting + stream, rel", worst, 1e-11)

# ============================================================ (3) series in 1/b, V1 kernel form
print("(3) Thm H1(c) polynomial in 1/b; Thm H2 kernel form of V_1")
spec = H.kappa_spec([5., 40., 300.], [1., 2., .5], 300, .05).plus(H.bulk_spec(60., 20, 300, .05))
eta = m1.cosine(300, .05, 1e-4)
lam = m1.ramp(300)
w = .6
K = 40
Vk = H.series(spec, lam, eta, w, K=K, s_o=.05, s_n=.02)
worst = 0
for b in [2., 10., 200.]:
    EF, Fd, _ = H.moments(spec, lam, eta, b, w, s_o=.05, s_n=.02)
    approx = Fd + np.sum(Vk / b ** np.arange(1, K + 1))
    worst = max(worst, abs(EF - approx) / abs(EF))
report("E[F] = F_det + sum_{k<=40} V_k b^-k at b = 2, 10, 200, rel", worst, 1e-12)
report("min_k V_k (all coefficients >= 0)", Vk.min(), 0.0, le=False)
V1k = H.V1_kernel(spec, lam, eta, s_o=.05, s_n=.02)
report("V_1 kernel form (model.G) vs series coefficient, rel", abs(V1k - Vk[0]) / Vk[0], 1e-12)
EFinf = H.moments(spec, lam, eta, np.inf, w)[0]
Fd = H.F_det(spec, lam, eta, w)
report("b = inf: E[F] = F_det (deterministic part b-independent), rel", abs(EFinf - Fd) / Fd, 1e-15)
rates = []
for b in [1e2, 1e3, 1e4]:
    EF, Fd, _ = H.moments(spec, lam, eta, b, w, s_o=.05, s_n=.02)
    rates.append(abs(b * (EF - Fd) - V1k) * b / Vk[1])
print("   b * |b (E[F]-F_det) - V_1| / V_2 at b = 1e2, 1e3, 1e4:", np.round(rates, 4), "(-> 1)")
report("O(1/b^2) remainder: b^2 |(E[F]-F_det) - V1/b| / V2 at b = 1e4, distance from 1", abs(rates[-1] - 1), 1e-3)
# M2 leading order (non-commuting): b (E[F] - F_det) -> V1 with N0 on the deterministic path
d = 4
Ho, Hn = m2.rand_spd(rng, d, .05, 2.), m2.rand_spd(rng, d, .05, 2.)
a, bv = rng.standard_normal(d), rng.standard_normal(d)
R = 60
eta2 = m1.cosine(R, .1, 1e-3)
lam2 = rng.uniform(0, 1, R)
phases, obj = m2.two_task(Ho, a, Hn, bv, lam2, eta2, .6, .9)
thT, _, paths = m2.simulate(phases, a, path=True)
Pbar = np.zeros((2 * d, 2 * d)); Pbar[:d, :d] = obj.Q
I = np.eye(d); V1g = 0.0
for t in range(R - 1, -1, -1):
    ph = phases[0]
    K_ = Hn + lam2[t] * (Ho - Hn)
    A = np.block([[I - eta2[t] * K_, -eta2[t] * .9 * I], [K_, .9 * I]])
    B = np.concatenate([-eta2[t] * I, I])
    V1g += .5 * np.trace(Pbar @ B @ m2.grad_noise_cov(ph, t, paths[0][t], None, 1) @ B.T)
    Pbar = A.T @ Pbar @ A
errs = []
for b in [1e3, 1e4, 1e5]:
    mu, cov = m2.moments(phases, a, b)
    errs.append(abs(b * (obj.expected(mu, cov) - obj(thT)) - V1g) / V1g)
print("   M2 non-commuting: |b (E[F]-F_det) - V1| / V1 at b = 1e3, 1e4, 1e5:", ["%.2e" % e for e in errs])
report("M2 leading order: error shrinks 10x per decade of b (ratio of last two)", errs[2] / errs[1], .11)

# ============================================================ (4) Monte Carlo
print("(4) literal-minibatch Monte Carlo vs exact (shared H, rotated)")
spec = H.Spec([.8, .3, .05], [1.0, -.7, 1.5])
Hm, a, bvec, V = H.to_full(spec, rng)
R = 50
eta = m1.cosine(R, .1, 1e-3)
for lamv, b, name in [(m1.ramp(R), 4, "ramp b=4"), (np.full(R, .5), 2, "constant b=2"), (rng.uniform(0, 1, R), 8, "random b=8")]:
    phases, obj = m2.two_task(Hm, a, Hm, bvec, lamv, eta, .6, .9, sigma2_o=.05, sigma2_n=.05)
    EF, Fd, P = H.moments(spec, lamv, eta, b, .6, .9, 1.0, .05, .05)
    th = m2.simulate_sampled(phases, a, b, 40000, rng)
    Fs = obj(th)
    z_F = (Fs.mean() - EF) / (Fs.std() / np.sqrt(len(Fs)))
    xe = (th - bvec) @ V
    varhat = xe.var(0)
    se_var = np.sqrt(((xe - xe.mean(0)) ** 4).mean(0) - varhat ** 2) / np.sqrt(len(xe))
    z_v = (varhat - P) / se_var
    kurt = (((xe - xe.mean(0)) ** 4).mean(0) / varhat ** 2).max()
    print(f"   {name}: E[F] exact {EF:.6f}, MC {Fs.mean():.6f} (z {z_F:+.2f}); Var z {np.round(z_v, 2)}; max kurtosis {kurt:.1f}")
    report(f"MC {name}: max |z| over E[F] and 3 variances", max(abs(z_F), np.abs(z_v).max()), 3.5)

# ============================================================ (5) ramp vs constant decomposition
print("(5) Cor H3: ramp vs constant vs reversed ramp, leading noise coefficient parts")
for setting, S in [("MNIST", H.MNIST), ("CIFAR R=1000", H.CIFAR)]:
    R, hi, lo = S["R"], S["hi"], S["lo"]
    eta = m1.cosine(R, hi, lo)
    spec = H.kappa_spec(list(np.geomspace(20, 400, 9)), [1.] * 9, R, hi).plus(H.bulk_spec(100., 50, R, hi))
    ramp, const, rev = m1.ramp(R), np.full(R, .5), m1.ramp(R)[::-1].copy()
    parts = {n_: H.V1_kernel(spec, l_, eta, parts=True)[1] for n_, l_ in [("ramp", ramp), ("const", const), ("rev", rev)]}
    G = H.kernels(spec, eta)
    W = (spec.k * spec.c * G.T ** 2).sum(1)
    Gam = (spec.k * G.T ** 2).sum(1)
    pred_mix = .5 * np.sum(W * (ramp - .5) ** 2)
    pred_cross = .5 * np.sum((W + Gam * np.sum(spec.k * spec.c)) * (ramp - .5) ** 2)
    report(f"{setting}: mix(const) - mix(ramp) = 1/2 sum W (lam-1/2)^2, rel",
           abs(parts["const"]["mix"] - parts["ramp"]["mix"] - pred_mix) / pred_mix, 1e-12)
    report(f"{setting}: cross(const) - cross(ramp) closed form, rel",
           abs(parts["const"]["cross"] - parts["ramp"]["cross"] - pred_cross) / pred_cross, 1e-12)
    report(f"{setting}: reversal symmetry of mix+cross (ramp vs reversed), rel",
           abs(parts["ramp"]["mix"] + parts["ramp"]["cross"] - parts["rev"]["mix"] - parts["rev"]["cross"]) / pred_cross, 1e-12)
    print(f"   {setting}: track ramp {parts['ramp']['track']:.4e}, const {parts['const']['track']:.4e}, "
          f"rev {parts['rev']['track']:.4e}  (tracking breaks the symmetry)")

# ============================================================ (6) curvature in a single lam_s, joint non-convexity
print("(6) Prop H5: curvature of E[F] in a single lam_s is (1 - 1/b) x nonneg; affine at b = 1; joint Hessian indefinite")
R = 60
eta = m1.cosine(R, .3, 1e-3)
spec = H.Spec([.4, .05, .9], [1., .5, -.8])
w = .6
lam0 = rng.uniform(.2, .8, R)
G = H.kernels(spec, eta)


def E1(l, b):
    return H.F_det(spec, l, eta, w) + H.V1_kernel(spec, l, eta) / b


worst_slack = np.inf
for b in [1., 2., 10.]:
    for s in [0, 17, 40, 59]:
        hstep = .3
        e_ = np.zeros(R); e_[s] = hstep
        d2 = (E1(lam0 + e_, b) - 2 * E1(lam0, b) + E1(lam0 - e_, b)) / hstep ** 2   # exact: quadratic in lam_s
        bound = (1 - 1 / b) * np.sum(spec.c * G[:, s] ** 2)
        worst_slack = min(worst_slack, (d2 - bound) / np.sum(spec.c * G[:, s] ** 2))
report("min over (b, s) of [d2 - bound] / sum c G(s)^2 (>= 0 up to roundoff)", worst_slack, -1e-9, le=False)
# exact (all orders), Prop H5(a): E[F] is a quadratic in each single lam_s, with second derivative
# 2 (1 - 1/b) Gam_s, Gam_s >= 1/2 sum_i c_i G_i(s)^2; affine in lam_s at b = 1.
cub, slack, b1 = 0.0, np.inf, 0.0
for b in [1., 2., 5., 50.]:
    f = lambda l: H.moments(spec, l, eta, b, w)[0]  # noqa: E731
    for s in [0, 17, 40, 55, 59]:
        e_ = np.zeros(R); e_[s] = .3
        fm, f0_, fp_, fpp = f(lam0 - e_), f(lam0), f(lam0 + e_), f(lam0 + 2 * e_)
        cub = max(cub, abs(fpp - 3 * fp_ + 3 * f0_ - fm) / abs(f0_))        # third difference
        d2 = (fp_ - 2 * f0_ + fm) / .09
        cs = np.sum(spec.c * G[:, s] ** 2)
        if b == 1.:
            b1 = max(b1, abs(d2) / abs(f0_))
        else:
            slack = min(slack, (d2 - (1 - 1 / b) * cs) / cs)
report("exact E[F], model M: third difference in lam_s / E[F] (quadratic in lam_s)", cub, 1e-12)
report("exact E[F], model M, b = 1: |d2/dlam_s^2| / E[F] (affine)", b1, 1e-11)
report("exact E[F], model M, b > 1: min [d2 - (1-1/b) sum c G^2] / sum c G^2", slack, -1e-9, le=False)
# same in the general model M2 (non-commuting, D != 0): quadratic, d2 >= 0, affine at b = 1
d = 3
Ho, Hn = m2.rand_spd(rng, d, .1, 1.5), m2.rand_spd(rng, d, .1, 1.5)
a_, b_ = rng.standard_normal(d), rng.standard_normal(d)
R2 = 30
eta2 = m1.cosine(R2, .2, 1e-3)
lamb = rng.uniform(.2, .8, R2)
cub2, neg2, b12 = 0.0, np.inf, 0.0
for b in [1, 2, 7]:
    for s in [0, 12, 29]:
        def f(l):
            ph, ob = m2.two_task(Ho, a_, Hn, b_, l, eta2, .6, .9, sigma2_o=.1, sigma2_n=.05)
            mu, cv = m2.moments(ph, a_, b)
            return ob.expected(mu, cv)
        e_ = np.zeros(R2); e_[s] = .05    # stay inside [0, 1]: model2 drops components with p <= 0
        fm, f0_, fp_, fpp = f(lamb - e_), f(lamb), f(lamb + e_), f(lamb + 2 * e_)
        cub2 = max(cub2, abs(fpp - 3 * fp_ + 3 * f0_ - fm) / abs(f0_))
        d2 = (fp_ - 2 * f0_ + fm) / .05 ** 2
        if b == 1:
            b12 = max(b12, abs(d2) / abs(f0_))
        else:
            neg2 = min(neg2, d2 / abs(f0_))
report("exact E[F], M2 non-commuting: third difference in lam_s / E[F]", cub2, 1e-12)
report("exact E[F], M2, b = 1: |d2| / E[F] (affine in lam_s)", b12, 1e-9)
report("exact E[F], M2, b > 1: min d2 / E[F] (>= 0)", neg2, -1e-12, le=False)
# joint Hessian of F_det + V1/b at harness settings
Rm = 120
etaM = m1.cosine(Rm, .1, 1e-3)                     # 120-step cosine; kappa defined with hi = .1, R = 120
spec = H.kappa_spec([100.], [1.], Rm, .1)
eps = .1                                           # F_det + V1/b is a quadratic polynomial in lam: FD exact
f = lambda l: H.F_det(spec, l, etaM, .5) + H.V1_kernel(spec, l, etaM) / 200.  # noqa: E731
l0 = m1.ramp(Rm)
Hs = np.zeros((Rm, Rm))
f0 = f(l0)
E = np.eye(Rm) * eps
fp = np.array([f(l0 + E[i]) for i in range(Rm)])
for i in range(Rm):
    for j in range(i, Rm):
        Hs[i, j] = Hs[j, i] = (f(l0 + E[i] + E[j]) - fp[i] - fp[j] + f0) / eps ** 2
ev = np.linalg.eigvalsh(Hs)
print(f"   coarse MNIST-like schedule (R = 120, kappa = 100, b = 200): Hessian eigenvalues min {ev[0]:.3e}, max {ev[-1]:.3e}")
report("joint Hessian has a negative eigenvalue (non-convex), -min eig / max eig", -ev[0] / ev[-1], 1e-9, le=False)

# ============================================================ (7) large-b limit of constrained optima
print("(7) Thm H6: as b -> inf, constrained optima -> argmin of V_1 over the deterministic optimal set")
from scipy.optimize import minimize  # noqa: E402

R = 12
eta = m1.cosine(R, .5, 1e-2)
spec = H.Spec([.6], [1.0])           # one conflict direction: rank-1 deterministic Hessian, large optimal set
w = .55
G = H.kernels(spec, eta)[0]
budget = .5 * R
cons_b = {"type": "eq", "fun": lambda l: l.sum() - budget}
bounds = [(0, 1)] * R


def solve(fun, extra=(), starts=40):
    best = None
    for _ in range(starts):
        x0 = np.clip(rng.uniform(0, 1, R), 0, 1)
        x0 *= budget / x0.sum()
        x0 = np.clip(x0, 0, 1)
        r = minimize(fun, x0, method="SLSQP", bounds=bounds, constraints=[cons_b, *extra],
                     options=dict(ftol=1e-14, maxiter=500))
        if r.success and (best is None or r.fun < best.fun):
            best = r
    return best


Fstar = solve(lambda l: H.F_det(spec, l, eta, w)).fun
y_free = H.F_det  # noqa: F841
# deterministic optimal set: F_det(l) = F* (for one direction: <G, l> fixed) -> argmin V1 on it
mom = None
r0 = solve(lambda l: H.F_det(spec, l, eta, w))
mom = G @ r0.x
sel = solve(lambda l: H.V1_kernel(spec, l, eta), extra=({"type": "eq", "fun": lambda l: G @ l - mom},))
print(f"   F* = {Fstar:.6e}; min V1 on optimal set = {sel.fun:.6e}; selected schedule {np.round(sel.x, 3)}")
dist = []
for b in [1e2, 1e3, 1e4, 1e5]:
    r = solve(lambda l, b=b: b * (H.moments(spec, l, eta, b, w)[0] - Fstar), starts=30)
    dist.append((b, H.V1_kernel(spec, r.x, eta) - sel.fun, H.F_det(spec, r.x, eta, w) - Fstar, np.abs(r.x - sel.x).max()))
for b, dv, dfd, dx in dist:
    print(f"   b = {b:.0e}: V1(lam_b) - min = {dv:+.2e}, F_det(lam_b) - F* = {dfd:.2e}, max |lam_b - selected| = {dx:.2e}")
report("b = 1e5: |V1(lam_b) - min V1 on S*| / min", abs(dist[-1][1]) / sel.fun, 2e-3)

# ============================================================ (8) lam = 1 vs lam = 1/2 noise, boundary attempts
print("(8) Prop H4: N(1) - N(1/2) = (Sigma_o - Sigma_n)/2 - (g_o - g_n)(g_o - g_n)^T / 4")
worst = 0
for trial in range(5):
    d = 4
    Ho, Hn = m2.rand_spd(rng, d, .05, 2.), m2.rand_spd(rng, d, .05, 2.)
    a, bv = rng.standard_normal(d), rng.standard_normal(d)
    th = rng.standard_normal(d)
    ph, _ = m2.two_task(Ho, a, Hn, bv, np.array([1., .5]), np.array([.1, .1]), .5, sigma2_o=.1, sigma2_n=.3)
    ph = ph[0]
    N1, Nh = m2.grad_noise_cov(ph, 0, th), m2.grad_noise_cov(ph, 1, th)
    So = ph.old.g2(th, np.outer(th, th)) - np.outer(Ho @ th - ph.old.f, Ho @ th - ph.old.f)
    Sn = ph.new.g2(th, np.outer(th, th)) - np.outer(Hn @ th - ph.new.f, Hn @ th - ph.new.f)
    dl = (Ho @ th - ph.old.f) - (Hn @ th - ph.new.f)
    worst = max(worst, rel(N1 - Nh, (So - Sn) / 2 - np.outer(dl, dl) / 4))
report("Prop H4 identity, 5 random non-commuting states, rel", worst, 1e-12)
# model M at the mixed optimum y = lam*: is lam = 1 noisier than lam = 1/2 there? scan y
spec = H.Spec([.5], [1.0])
for y in [0., .25, .5, .75, 1.]:
    x = np.array([y])
    n1 = H._noise_diag(spec, 1.0, x, np.zeros(1), 0, 0, 1)[0]
    nh = H._noise_diag(spec, .5, x, np.zeros(1), 0, 0, 1)[0]
    print(f"   one direction, state y = {y:.2f}: N(lam=1) = {n1:.4f}, N(lam=1/2) = {nh:.4f}  -> {'lam=1 noisier' if n1 > nh else 'lam=1/2 noisier'}")

# ============================================================ (9) transport channel (Wen-type), M2
print("(9) transport channel: noise part of ramp vs reversed ramp, D = H_o - H_n != 0 vs D = 0")
R = 200
eta = m1.cosine(R, .1, 1e-3)
ramp, rev, const = m1.ramp(R), m1.ramp(R)[::-1].copy(), np.full(R, .5)
a_ = np.array([1., 0., 0.]); b_ = np.zeros(3)
cases = {"D = 0 (model M; all blocks shared)": (np.diag([.5, .8, .8]), np.diag([.5, .8, .8])),
         "old-specific block (H_o adds curvature)": (np.diag([.5, .8, 0.]), np.diag([.5, 0., 0.])),
         "Wen-like: old- and new-specific blocks": (np.diag([.5, .8, 0.]), np.diag([.5, 0., .8]))}
asym = {}
for nm, (Ho, Hn) in cases.items():
    v = {}
    for ln, l in [("ramp", ramp), ("rev", rev), ("const", const)]:
        ph, ob = m2.two_task(Ho, a_, Hn, b_, l, eta, .6, .9)
        bb = 1e7
        mu, cv = m2.moments(ph, a_, bb)
        v[ln] = bb * (ob.expected(mu, cv) - ob(m2.simulate(ph, a_)[0]))      # = V1 + O(1/b)
    asym[nm] = (v["rev"] - v["ramp"]) / v["const"]
    print(f"   {nm:42s} V1: ramp {v['ramp']:.4e}, reversed {v['rev']:.4e}, const {v['const']:.4e}; "
          f"(rev - ramp)/const = {asym[nm]:+.3e}")
k0 = list(asym)[0]
report("reversal asymmetry of the noise part with an old-specific block / with D = 0 (> 10)",
       abs(asym[list(asym)[1]]) / max(abs(asym[k0]), 1e-300), 10., le=False)

print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
