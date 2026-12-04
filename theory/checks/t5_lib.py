"""Helpers for the T5 checks (theory/T5.md): model M with minibatch noise, causal
replay controllers, and the computable bounds of T5.  Builds only on model.py and t3_lib.py.

Coordinates (MODEL.md): per direction i, normalized position y_i (0 new optimum, 1 old optimum),
weight c_i = h_i Delta_i^2.  x_t in R^k is the *predicted terminal residual*
    x_t = y_R(continuation with zero future replay and zero future noise) - w,
a deterministic linear function of the observed state z_t.  With noise (T5, eq. (2)):
    x_{t+1} = x_t + G(:,t) * (lam_t + xi_t),     F - const = 1/2 sum_i c_i x_{R,i}^2.
xi_{t,i} = eps_t + omega_{t,i}:  eps_t = (realized replay fraction - lam_t) (mixture noise,
common to all i), omega_{t,i} ~ N(0, s2_i) within-task gradient noise in target units.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from t3_lib import Problem, solve, proj_K, lin_min, fw_gap  # noqa: F401  (re-exported)
import numpy as np
import model as m


# ------------------------------------------------------------------ projectors and N
def projectors(P, mode="pathwise", rtol=1e-10, mask=None):
    """Pi[t] = orthogonal projector (k x k, weighted coordinates C^{1/2} x) onto
    V_{t+1} = range(C^{1/2} Gamma_{t+1} Q), Gamma_{t+1} = columns s > t of the kernel matrix,
    Q = centering (pathwise budget) or identity (budget only in expectation).
    mask (bool, length R): use only the columns s with mask[s] (free-set projector N_F, T5-5c)."""
    A, c = P.A, P.c
    k, R = A.shape
    sc = np.sqrt(c)
    Pi = np.zeros((R, k, k))
    S2 = np.zeros((k, k)); s1 = np.zeros(k); n = 0
    for t in range(R - 1, -1, -1):
        # suffix s > t is what we have *before* adding column t
        if n >= 1:
            M = S2 - (np.outer(s1, s1) / n if mode == "pathwise" else 0.)
            M = sc[:, None] * M * sc[None, :]
            ev, U = np.linalg.eigh(.5 * (M + M.T))
            keep = ev > rtol * max(ev.max(), 1e-300)
            Pi[t] = U[:, keep] @ U[:, keep].T
        if mask is None or mask[t]:
            g = A[:, t]
            S2 += np.outer(g, g); s1 += g; n += 1
    return Pi


def noise_cov(P, t, s2, lam_t=None, b=200):
    """Weighted covariance (C^{1/2} D_t Sigma_t D_t C^{1/2}) of the step-t noise contribution."""
    v = np.sqrt(P.c) * P.A[:, t]
    S = np.diag(P.c * P.A[:, t] ** 2 * s2)
    if lam_t is not None:
        S = S + lam_t * (1 - lam_t) / b * np.outer(v, v)
    return S


def T_U_N(P, Pi, s2, lam=None, b=200):
    """T = total noise variance term, U = uncorrectable part, N = T - U (correctable part).
    lam given -> include mixture noise at that open-loop schedule (U then uses the per-step
    minimum over l in [0,1], which removes the mixture term: Thm T5-2(b))."""
    T = U = 0.
    for t in range(P.R):
        Sw = noise_cov(P, t, s2)
        S = noise_cov(P, t, s2, lam[t], b) if lam is not None else Sw
        T += .5 * np.trace(S)
        U += .5 * np.trace((np.eye(len(P.c)) - Pi[t]) @ Sw)
    return T, U, T - U


# ------------------------------------------------------------------ vectorized projection
def proj_K_rows(X, B, iters=60):
    """Row-wise Euclidean projection onto {[0,1]^n, sum = B_row}."""
    lo = X.min(1) - 1.0
    hi = X.max(1)
    for _ in range(iters):
        nu = .5 * (lo + hi)
        s = np.clip(X - nu[:, None], 0, 1).sum(1)
        big = s > B
        lo = np.where(big, nu, lo)
        hi = np.where(big, hi, nu)
    Y = np.clip(X - .5 * (lo + hi)[:, None], 0, 1)
    free = (Y > 1e-12) & (Y < 1 - 1e-12)
    nf = free.sum(1)
    corr = np.where(nf > 0, (B - Y.sum(1)) / np.maximum(nf, 1), 0.)
    return Y + free * corr[:, None]


def box_qp_rows(x, Gr, c, B, iters=300, lam0=None):
    """For each row p: min_{lam in [0,1]^n, sum lam = B_p} 1/2 sum_i c_i (x_pi + <Gr_i, lam>)^2.
    FISTA with restart; returns lam (P x n), value, and Frank-Wolfe gap (value - gap <= min)."""
    Pn = x.shape[0]
    n = Gr.shape[1]
    sc = np.sqrt(c)
    L = max(np.linalg.eigvalsh((sc[:, None] * Gr) @ (sc[:, None] * Gr).T).max(), 1e-300)
    lam = proj_K_rows(np.tile(B[:, None] / n, (1, n)) if lam0 is None else lam0, B)
    f = lambda Lm: .5 * np.sum(c * (x + Lm @ Gr.T) ** 2, 1)
    grad = lambda Lm: (c * (x + Lm @ Gr.T)) @ Gr
    yv, fx = lam.copy(), f(lam)
    tk = np.ones(Pn)
    for _ in range(iters):
        xn = proj_K_rows(yv - grad(yv) / L, B)
        fn = f(xn)
        worse = fn > fx
        tn = .5 * (1 + np.sqrt(1 + 4 * tk * tk))
        ynew = xn + ((tk - 1) / tn)[:, None] * (xn - lam)
        yv = np.where(worse[:, None], lam, ynew)
        lam = np.where(worse[:, None], lam, xn)
        fx = np.where(worse, fx, fn)
        tk = np.where(worse, 1.0, tn)   # per-row adaptive restart
    # Frank-Wolfe gap per row: g.(lam - mu), mu = fractional knapsack minimizer
    g = grad(lam)
    order = np.argsort(g, 1)
    gs = np.take_along_axis(g, order, 1)
    nfull = np.floor(B + 1e-12).astype(int)
    idx = np.arange(n)[None, :]
    w = np.where(idx < nfull[:, None], 1., np.where(idx == nfull[:, None], (B - nfull)[:, None], 0.))
    gap = np.sum(g * lam, 1) - np.sum(gs * w, 1)
    return lam, fx, gap


# ------------------------------------------------------------------ simulation engine
class Sim:
    """Runs model M with noise for Pn paths under a causal policy. Simulates the actual
    heavy-ball state (y, u) per direction and, independently, the kernel bookkeeping x_t;
    `check` holds max |y_R - w - x_R| (must be ~1e-12: confirms eq. (2))."""

    def __init__(self, P, s2, B, Pn, seed, mixture=False, b=200, beta=.9):
        self.P, self.s2, self.B, self.Pn = P, np.asarray(s2, float), float(B), Pn
        self.seed, self.mixture, self.b, self.beta = seed, mixture, b, beta

    def run(self, policy):
        P, Pn, R = self.P, self.Pn, self.P.R
        rng = np.random.default_rng(self.seed)
        k = len(P.c)
        y = np.tile(P.y0, (Pn, 1)); u = np.zeros((Pn, k))
        x = np.tile(P.free - P.w, (Pn, 1))
        Bt = np.full(Pn, self.B)
        policy.reset(self, Pn)
        lams = np.zeros((Pn, R))
        for t in range(R):
            lam = policy.act(t, x, Bt)
            n_left = R - t
            lo = np.maximum(0., Bt - (n_left - 1)); hi = np.minimum(1., Bt)
            if policy.boxed:
                assert np.all(lam >= lo - 1e-9) and np.all(lam <= hi + 1e-9), "policy left the box"
            if n_left == 1:
                lam = Bt.copy()  # pathwise budget forces the last step
            omega = rng.standard_normal((Pn, k)) * np.sqrt(self.s2)
            if self.mixture:
                zb = rng.binomial(self.b, np.clip(lam, 0, 1)) / self.b
                eps = zb - lam
            else:
                eps = np.zeros(Pn)
            xi = eps[:, None] + omega
            # actual heavy-ball dynamics: u = beta u + h (y - realized target)
            u = self.beta * u + P.hs * (y - (lam[:, None] + xi))
            y = y - P.eta[t] * u
            x = x + P.A[:, t] * (lam[:, None] + xi)
            Bt = Bt - lam
            lams[:, t] = lam
            policy.observe(t, xi)
        self.check = float(np.max(np.abs(y - P.w - x)))
        F = .5 * np.sum(P.c * x ** 2, 1)   # = F - 1/2 sum c w(1-w)
        return F, lams


class OpenLoop:
    def __init__(self, lam, boxed=True):
        self.lam = np.asarray(lam, float)
        self.boxed = boxed

    def reset(self, sim, Pn):
        pass

    def act(self, t, x, Bt):
        return np.full(len(Bt), self.lam[t])

    def observe(self, t, xi):
        pass


class LQ:
    """Certainty-equivalent re-planning with the box-free LQ correction (T5-1).
    At every step: plan p (remaining steps) is corrected by the minimum-norm zero-sum (plus budget
    repair) change that minimizes the predicted terminal loss, using only coordinates that are
    'free' (strictly inside (0,1)) when boxed=True. boxed=False: exact LQ-optimal policy of the
    box-free relaxation. resolve: steps at which the full box-constrained deterministic problem
    is re-solved from the current state (CE-box)."""

    def __init__(self, lam0, boxed=True, rcond=1e-10, resolve=(), qp_iters=200, free_tol=1e-6):
        self.lam0 = np.asarray(lam0, float); self.boxed = boxed; self.rcond = rcond
        self.resolve = set(resolve); self.qp_iters = qp_iters; self.free_tol = free_tol

    def reset(self, sim, Pn):
        self.sim = sim
        self.p = np.tile(self.lam0, (Pn, 1))

    def act(self, t, x, Bt):
        P = self.sim.P
        Gr = P.A[:, t:]                      # k x n
        n = Gr.shape[1]
        c = P.c; sc = np.sqrt(c)
        if self.boxed and t in self.resolve and n > 1:
            self.p, _, _ = box_qp_rows(x, Gr, c, Bt, iters=self.qp_iters, lam0=np.clip(self.p, 0, 1))
        p = self.p
        if self.boxed:
            Fm = ((p > self.free_tol) & (p < 1 - self.free_tol)).astype(float)
        else:
            Fm = np.ones_like(p)
        nF = Fm.sum(1)
        r = x + p @ Gr.T                     # predicted terminal residual if plan followed
        beta_b = Bt - p.sum(1)               # budget mismatch
        safe = np.maximum(nF, 1)
        s1 = Fm @ Gr.T                       # P x k
        S2 = (Gr[None, :, :] * Fm[:, None, :]) @ Gr.T
        M = S2 - s1[:, :, None] * s1[:, None, :] / safe[:, None, None]
        Mw = sc[None, :, None] * M * sc[None, None, :]
        rp = r + s1 * (beta_b / safe)[:, None]
        yv = -np.einsum("pkl,pl->pk", np.linalg.pinv(Mw, rcond=self.rcond, hermitian=True), sc * rp)
        wv = sc * yv                         # P x k
        # delta = F * (beta/nF + (Gr^T - s1/nF) w)
        delta = Fm * ((beta_b / safe)[:, None] + wv @ Gr - (np.sum(s1 * wv, 1) / safe)[:, None])
        delta = np.where((nF > 0)[:, None], delta, 0.)
        p = p + delta
        lam = p[:, 0].copy()
        if self.boxed:
            lo = np.maximum(0., Bt - (n - 1)); hi = np.minimum(1., Bt)
            lam = np.clip(lam, lo, hi)
        self.p = p[:, 1:]
        return lam

    def observe(self, t, xi):
        pass


def paired(a, b):
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
