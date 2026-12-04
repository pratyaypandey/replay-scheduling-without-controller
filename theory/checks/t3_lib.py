"""Shared helpers for the T3 checks (theory/T3.md). Builds only on model.py.

Problem (model M, MODEL.md): minimise over K = {lam in [0,1]^R : sum lam = B}
    E(lam) = 1/2 sum_i c_i e_i(lam)^2,   e_i(lam) = yfree_i + <G_i, lam> - w,
which equals F(lam) minus the constant 1/2 sum c_i w(1-w).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import model as m


class Problem:
    def __init__(self, eta, kappas, c, y0, w, beta=.9):
        hi = float(np.max(eta))
        self.R = len(eta)
        self.eta = eta
        self.kappas = np.atleast_1d(np.asarray(kappas, float))
        self.hs = m.kappa_to_h(self.kappas, hi, self.R, beta)
        self.c = np.broadcast_to(np.asarray(c, float), self.hs.shape).copy()
        self.y0 = np.broadcast_to(np.asarray(y0, float), self.hs.shape).copy()
        self.w = float(w)
        self.A = np.array([m.G(eta, h, beta) for h in self.hs])          # k x R
        self.free = m.simulate_vec(np.zeros(self.R), eta, self.hs, self.y0, beta)
        self.t = self.w - self.free                                       # target moments

    def resid(self, lam):
        return self.free + self.A @ lam - self.w

    def E(self, lam):
        e = self.resid(lam)
        return .5 * np.sum(self.c * e * e)

    def grad(self, lam):
        return (self.c * self.resid(lam)) @ self.A


def lin_min(g, B):
    """argmin_{mu in K} g.mu (fractional knapsack): mass 1 on the smallest entries of g."""
    R = len(g)
    order = np.argsort(g, kind="stable")
    mu = np.zeros(R)
    nfull = int(np.floor(B + 1e-15))
    mu[order[:nfull]] = 1.0
    if nfull < R:
        mu[order[nfull]] = B - nfull
    return mu


def lin_max(g, B):
    return lin_min(-g, B)


def proj_K(x, B):
    """Euclidean projection onto K: clip(x - nu, 0, 1) with nu found by bisection."""
    lo, hi = np.min(x) - 1.0, np.max(x)
    for _ in range(70):
        nu = .5 * (lo + hi)
        if np.clip(x - nu, 0, 1).sum() > B:
            lo = nu
        else:
            hi = nu
    p = np.clip(x - .5 * (lo + hi), 0, 1)
    # remove the last ~1e-16 of budget error on a free coordinate
    free = np.where((p > 1e-12) & (p < 1 - 1e-12))[0]
    if free.size:
        p[free] += (B - p.sum()) / free.size
    return p


def fw_gap(P, lam, B):
    g = P.grad(lam)
    mu = lin_min(g, B)
    return float(g @ (lam - mu)), mu


def solve(P, B, iters=40000, tol=1e-14, x0=None):
    """Accelerated projected gradient (FISTA with restart). Returns (lam, E, FW gap).
    E(lam) - gap <= E* <= E(lam) is a rigorous bracket (convexity)."""
    CA = np.sqrt(P.c)[:, None] * P.A
    L = np.linalg.eigvalsh(CA @ CA.T).max()
    x = proj_K(np.full(P.R, B / P.R) if x0 is None else x0, B)
    yv, tk, fx = x.copy(), 1.0, P.E(x)
    scale = max(P.E(proj_K(np.full(P.R, B / P.R), B)), 1e-300)
    for it in range(iters):
        xn = proj_K(yv - P.grad(yv) / L, B)
        fn = P.E(xn)
        if fn > fx:  # adaptive restart
            yv, tk = x.copy(), 1.0
            continue
        tn = .5 * (1 + np.sqrt(1 + 4 * tk * tk))
        yv = xn + (tk - 1) / tn * (xn - x)
        x, fx, tk = xn, fn, tn
        if it % 200 == 0:
            gap, _ = fw_gap(P, x, B)
            if gap <= tol * scale:
                break
    gap, _ = fw_gap(P, x, B)
    return x, fx, gap


def abel_rho(G, p, q):
    """rho_G(p,q) = sum_s |G(s) - G(s+1)| |P(s) - Q(s)| (needs sum p = sum q)."""
    D = np.cumsum(p - q)[:-1]
    return float(np.sum(np.abs(G[:-1] - G[1:]) * np.abs(D)))


def ramp_B(R, B, span=.6):
    """Linear ramp of width `span`, mean B/R (no clipping needed for the cases used)."""
    u = np.arange(R) / (R - 1)
    return B / R + span * (u - .5)
