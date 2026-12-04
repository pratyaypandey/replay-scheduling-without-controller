"""Checks for model2.py (MODEL2.md). Run from theory/:  python3 checks/model2_check.py
(1) exact reduction to model.py when H_o = H_n; (2) costate dF/dlam vs complex-step and central finite
differences in random non-commuting cases (single boundary, buffer, multi-task stream with and without
velocity reset); (3) noise: mean = deterministic run, per-sample covariance formula and mixture
decomposition, exact moment recursion vs literal-minibatch Monte Carlo (z-scores with standard errors);
(4) cross-check against T4 Lemma 2 (buffer, flat lam, closed form per buffer eigendirection)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import model as m1
import model2 as m2

rng = np.random.default_rng(20261118)
ok = True


def report(name, err, tol):
    global ok
    flag = "PASS" if err <= tol else "FAIL"
    ok &= bool(err <= tol)
    print(f"[{flag}] {name}: {err:.3e} (tol {tol:.2g})")


def rel(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return np.max(np.abs(x - y)) / max(np.max(np.abs(y)), 1e-300)


# ===================================================== (1) reduction to model.py
print("(1) reduction to model.py, H_o = H_n")
worst = dict(theta=0, F=0, grad=0)
for trial, (sched, beta, R, hi) in enumerate([("cosine", .9, 1200, .01), ("cosine", .9, 500, .1), ("step", .5, 300, .05),
                                               ("warmup_cosine", 0., 400, .05), ("reversed_cosine", .9, 200, .02),
                                               ("constant", .99, 300, .005)]):
    d = 6
    H = m2.rand_spd(rng, d, .01, 3.)
    a, b = rng.standard_normal(d), rng.standard_normal(d)
    th0 = a + .3 * rng.standard_normal(d)
    v0 = .1 * rng.standard_normal(d)
    eta = m1.SCHEDULES[sched](R, hi, 1e-4)
    lam = rng.uniform(0, 1, R)
    w = rng.uniform(.2, .9)
    phases, obj = m2.two_task(H, a, H, b, lam, eta, w, beta)
    thR, _ = m2.simulate(phases, th0, v0)
    F2, (g2,), _, _ = m2.grad_lam(phases, obj, th0, v0)
    hs, c, y0, u0, V, Dl = m2.to_model1(H, a, b, th0, v0)
    yR = np.array([m1.simulate(lam, eta, h, y, u, beta) for h, y, u in zip(hs, y0, u0)])
    F1 = m1.F(yR, c, w)
    g1 = sum(ci * (yi - w) * m1.G(eta, h, beta) for ci, yi, h in zip(c, yR, hs))
    worst['theta'] = max(worst['theta'], rel((V.T @ (thR - b)) / Dl, yR))
    worst['F'] = max(worst['F'], abs(F2 - F1) / abs(F1))
    worst['grad'] = max(worst['grad'], rel(g2, g1))
report("theta_R (eigen-normalized) vs model.simulate, 6 schedule/beta cases, rel", worst['theta'], 1e-11)
report("F vs model.F, rel", worst['F'], 1e-11)
report("dF/dlam (costate) vs sum_i c_i (y_i - w) model.G_i, rel", worst['grad'], 1e-10)


# ===================================================== (2) costate vs complex step and finite differences
print("(2) costate gradient, non-commuting Hessians")


def check_grad(name, phases, obj, th0, v0=None, n_fd=12):
    F, grads, gth, gv = m2.grad_lam(phases, obj, th0, v0)
    cs_err, fd_err = 0., 0.
    for k, ph in enumerate(phases):
        lam0 = ph.lam.copy()
        idx = rng.choice(len(lam0), size=min(n_fd, len(lam0)), replace=False)
        cs, fd = [], []
        for s in idx:
            l = lam0.astype(complex)
            l[s] += 1e-30j
            ph.lam = l
            cs.append(obj(m2.simulate(phases, th0, v0)[0]).imag / 1e-30)
            hstep = 1e-2   # F is exactly quadratic in a single lam_s, so central FD has no truncation error
            ph.lam = lam0.copy(); ph.lam[s] += hstep
            Fp = obj(m2.simulate(phases, th0, v0)[0])
            ph.lam = lam0.copy(); ph.lam[s] -= hstep
            Fm = obj(m2.simulate(phases, th0, v0)[0])
            fd.append((Fp - Fm) / (2 * hstep))
        ph.lam = lam0
        scale = np.max(np.abs(grads[k]))
        cs_err = max(cs_err, np.max(np.abs(grads[k][idx] - cs)) / scale)
        fd_err = max(fd_err, np.max(np.abs(grads[k][idx] - fd)) / scale)
    # initial-state gradient by complex step (theta0 direction)
    dth = rng.standard_normal(len(th0))
    cs0 = obj(m2.simulate(phases, th0 + 1e-30j * dth, v0)[0]).imag / 1e-30
    report(f"{name}: costate vs complex step (rel)", cs_err, 1e-11)
    report(f"{name}: costate vs central FD h=1e-2 (rel, roundoff only)", fd_err, 1e-7)
    report(f"{name}: dF/dtheta0 vs complex step (rel)", abs(gth @ dth - cs0) / abs(cs0), 1e-11)


d, R = 5, 80
eta = m1.cosine(R, .4, 1e-3)
for trial in range(3):
    Ho, Hn = m2.rand_spd(rng, d, .05, 2.), m2.rand_spd(rng, d, .05, 2.)
    a, b = rng.standard_normal(d), rng.standard_normal(d)
    beta = [.9, .5, .0][trial]
    phases, obj = m2.two_task(Ho, a, Hn, b, rng.uniform(0, 1, R), eta, rng.uniform(.3, .9), beta)
    print(f"  trial {trial}: ||[Ho,Hn]||_F = {m2.commutator_norm(Ho, Hn):.2f}, beta = {beta}")
    check_grad(f"two-task #{trial}", phases, obj, a + .2 * rng.standard_normal(d), .1 * rng.standard_normal(d))

Ho, Hn = m2.rand_spd(rng, d), m2.rand_spd(rng, d)
a, b = rng.standard_normal(d), rng.standard_normal(d)
buf = m2.sample_buffer(rng, m2.Task(Ho, a, .3), 3)            # m < d: rank-deficient Hhat
phases, obj = m2.two_task(Ho, a, Hn, b, rng.uniform(0, 1, R), eta, .7, buffer=buf)
report("buffer: Hhat a_hat == f (opt = X^+ Y)", rel(buf.H @ buf.opt, buf.f), 1e-12)
check_grad("buffer m=3<d", phases, obj, a)

K = 4
tasks = [m2.Task(m2.rand_spd(rng, d), rng.standard_normal(d), .1) for _ in range(K)]
lams = [rng.uniform(0, 1, R) for _ in range(K - 1)]
etas = [m1.cosine(R, .4, 1e-3), m1.step(R, .3), m1.warmup_cosine(R, .4, 1e-3)]
for reset in (False, True):
    phases, obj = m2.stream(tasks, lams, etas, weights=rng.dirichlet(np.ones(K)), reset_v=reset,
                            pis=[None, [.3, .7], [.5, .2, .3]])
    check_grad(f"stream K=4 reset_v={reset}", phases, obj, tasks[0].opt, .05 * rng.standard_normal(d), n_fd=8)
bufs = [m2.sample_buffer(rng, t, 7) for t in tasks]
phases, obj = m2.stream(tasks, lams, etas, buffers=bufs)
check_grad("stream K=4 with buffers m=7", phases, obj, tasks[0].opt, n_fd=8)


# ===================================================== (3) noise
print("(3) minibatch noise")
d = 3
Ho, Hn = m2.rand_spd(rng, d, .2, 1.5), m2.rand_spd(rng, d, .2, 1.5)
a, b = rng.standard_normal(d), rng.standard_normal(d)
# (3a) per-sample covariance formula and mixture decomposition at a fixed theta
told, tnew = m2.Task(Ho, a, .5), m2.Task(Hn, b, .2)
ph = m2.Phase(new=tnew, old=told, lam=np.array([.35]), eta=np.array([.1]))
th = rng.standard_normal(d)
N = m2.grad_noise_cov(ph, 0, th, b=1)
go, gn = Ho @ th - told.f, Hn @ th - tnew.f
Sig = lambda c, g: c.g2(th, np.outer(th, th)) - np.outer(g, g)
dec = .35 * Sig(told, go) + .65 * Sig(tnew, gn) + .35 * .65 * np.outer(go - gn, go - gn)
report("noise cov = lam Sig_o + (1-lam) Sig_n + lam(1-lam)(g_o-g_n)(g_o-g_n)^T (rel)", rel(N, dec), 1e-13)
n = 4_000_000
pick = rng.random(n) < .35
x, y = np.empty((n, d)), np.empty(n)
x[pick], y[pick] = told.sample(rng, (pick.sum(),))
x[~pick], y[~pick] = tnew.sample(rng, ((~pick).sum(),))
g = x * (x @ th - y)[:, None]
gc = g - g.mean(0)
P = np.einsum('ni,nj->nij', gc, gc)
z = (P.mean(0) - N) / (P.std(0) / np.sqrt(n))
report(f"per-sample covariance vs MC (n=4e6), max |z| over {d*d} entries", np.max(np.abs(z)), 4.5)

# (3b) moment recursion vs literal-minibatch Monte Carlo
R = 60
eta = m1.cosine(R, .1, 1e-3)


def mc_check(name, phases, obj, th0, bsz, npaths=40000):
    mu, C = m2.moments(phases, th0, bsz)
    det = m2.simulate(phases, th0)[0]
    report(f"{name}: moments mean == deterministic run (rel)", rel(mu, det), 1e-12)
    T = m2.simulate_sampled(phases, th0, bsz, npaths, rng)
    zm = (T.mean(0) - mu) / (T.std(0) / np.sqrt(npaths))
    U = T - T.mean(0)
    P = np.einsum('ni,nj->nij', U, U)
    iu = np.triu_indices(d)
    zc = ((P.mean(0) - C) / (P.std(0) / np.sqrt(npaths)))[iu]
    Fs = obj(T)
    EF = obj.expected(mu, C)
    zF = (Fs.mean() - EF) / (Fs.std() / np.sqrt(npaths))
    zall = np.concatenate([zm, zc, [zF]])
    kurt = np.max((U ** 4).mean(0) / U.var(0) ** 2)
    print(f"    max marginal kurtosis {kurt:.1f} (z-scores are meaningful only for light tails)")
    print(f"    E[F] exact {EF:.5f}  MC {Fs.mean():.5f} +- {Fs.std()/np.sqrt(npaths):.5f};  "
          f"F(mean) {obj(mu):.5f};  tr Cov {np.trace(C):.4e}")
    report(f"{name}: MC vs exact mean/cov/E[F], max |z| over {zall.size}", np.max(np.abs(zall)), 4.5)


phases, obj = m2.two_task(Ho, a, Hn, b, m1.ramp(R), eta, .6, sigma2_o=.5, sigma2_n=.2)
mc_check("two-task ramp b=4", phases, obj, a, 4)
phases, obj = m2.two_task(Ho, a, Hn, b, rng.uniform(0, 1, R), m1.cosine(R, .1, 1e-3), .6, beta=.5, sigma2_o=.5)
mc_check("two-task random lam b=1 beta=.5 lr .1", phases, obj, a, 1)
buf = m2.sample_buffer(rng, m2.Task(Ho, a, .5), 5)
phases, obj = m2.two_task(Ho, a, Hn, b, m1.ramp(R), eta, .6, buffer=buf)
mc_check("buffer m=5 b=2", phases, obj, a, 2)
tasks = [m2.Task(m2.rand_spd(rng, d, .2, 1.5), rng.standard_normal(d), .3) for _ in range(3)]
phases, obj = m2.stream(tasks, [m1.ramp(40), rng.uniform(0, 1, 40)], [m1.cosine(40, .1, 1e-3)] * 2, reset_v=True)
mc_check("stream K=3 reset_v b=3", phases, obj, tasks[0].opt, 3)


# (3c) exact enumeration: both tasks finite buffers, so theta_R takes finitely many values
def enumerate_moments(ph, th0, bsz):
    TH, V, W = th0[None, :].copy(), np.zeros((1, th0.size)), np.ones(1)
    for t in range(len(ph.lam)):
        outs = [(p / c.m, c.X[j], c.Y[j]) for p, c in ph.components(t) for j in range(c.m)]
        pr = np.array([o[0] for o in outs]); X = np.array([o[1] for o in outs]); Y = np.array([o[2] for o in outs])
        idx = np.array(np.meshgrid(*[np.arange(len(outs))] * bsz, indexing='ij')).reshape(bsz, -1).T   # (n^b, b)
        pw = np.prod(pr[idx], axis=1)
        r = np.einsum('pd,obd->pob', TH, X[idx]) - Y[idx][None]
        g = np.einsum('pob,obd->pod', r, X[idx]) / bsz
        Vn = ph.beta * V[:, None, :] + g
        TH = (TH[:, None, :] - ph.eta[t] * Vn).reshape(-1, th0.size)
        V = Vn.reshape(-1, th0.size)
        W = (W[:, None] * pw[None, :]).ravel()
    mu = W @ TH
    return mu, (TH - mu).T @ ((TH - mu) * W[:, None])


Ho, Hn = m2.rand_spd(rng, d, .2, 1.5), m2.rand_spd(rng, d, .2, 1.5)
a, b = rng.standard_normal(d), rng.standard_normal(d)
bo, bn = m2.sample_buffer(rng, m2.Task(Ho, a, .4), 3), m2.sample_buffer(rng, m2.Task(Hn, b, .4), 2)
for bsz, Rr in ((1, 6), (2, 3)):
    ph = m2.Phase(new=bn, old=bo, lam=rng.uniform(0, 1, Rr), eta=m1.cosine(Rr, .4, .05), beta=.9)
    mu_e, C_e = enumerate_moments(ph, a, bsz)
    mu, C = m2.moments([ph], a, bsz)
    report(f"moments vs exact enumeration ({5**(bsz*Rr)} paths, b={bsz}, R={Rr}): mean (rel)", rel(mu, mu_e), 1e-12)
    report(f"moments vs exact enumeration ({5**(bsz*Rr)} paths, b={bsz}, R={Rr}): cov (rel)", rel(C, C_e), 1e-12)


# ===================================================== (4) T4 Lemma 2 cross-check
print("(4) T4 Lemma 2 (isotropic population, buffer, flat lam)")
p, mb, h0, sig = 6, 4, 1.3, .7
R = 300
eta = m1.cosine(R, .05, 1e-4)
a, b = rng.standard_normal(p), rng.standard_normal(p)
told = m2.Task(h0 * np.eye(p), a, sig ** 2)
buf = m2.sample_buffer(rng, told, mb)
err = 0
for lam in (.0, .3, .8, 1.):
    phases, _ = m2.two_task(h0 * np.eye(p), a, h0 * np.eye(p), b, np.full(R, lam), eta, .5, buffer=buf)
    e = m2.simulate(phases, a)[0] - a
    mu_k, Vk = np.linalg.eigh(buf.H / h0)
    nvec = np.linalg.pinv(buf.X) @ (buf.Y - buf.X @ a)          # X^+ eps_B
    gk = 1 - lam + lam * mu_k
    q = np.array([0. if gi < 1e-14 else (1 - m1.free_response(eta, h0 * gi)) / gi for gi in gk])
    pred = q * (lam * mu_k * (Vk.T @ nvec) - (1 - lam) * (Vk.T @ (a - b)))
    err = max(err, rel(Vk.T @ e, pred))
report("theta_R - a vs T4 Lemma 2 e_k = q_k (lam mu_k n_k - (1-lam) delta_k), rel", err, 1e-9)

print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
