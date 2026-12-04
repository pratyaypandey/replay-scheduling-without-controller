"""Exact replay response kernel of the quadratic model, Section 4 of the paper.

Model (1), per eigen-direction with curvature h, after rescaling u' = u/h:
    u'_{t+1} = beta u'_t + (y_t - lam_t),   y_{t+1} = y_t - x_t u'_{t+1},   x_t = h eta_t.
The kernel G(s) = dy_R / dlam_s = e1^T A'_{R-1} ... A'_{s+1} (x_s, -1)^T (Theorem 4.2(a)),
with A'_t = [[1 - x_t, -x_t beta], [1, beta]]. It depends on (x, beta) only.
All functions are batched over a leading axis.
"""
import numpy as np


def lr_shape(kind, R, eps=0.0, warm=0.1, steps=(0.5, 0.75), gamma=0.1):
    """eta_t / eta_0 for t = 0..R-1."""
    t = np.arange(R)
    u = t / (R - 1)
    if kind == 'cosine':                                    # cosine to eps (eps = 0: to zero)
        return eps + (1 - eps) * (1 + np.cos(np.pi * u)) / 2
    if kind == 'constant':
        return np.ones(R)
    if kind == 'increasing':                                # linear 0.5 -> 1
        return 0.5 + 0.5 * u
    if kind == 'step':                                      # x gamma at each step point
        return gamma ** np.sum(u[:, None] >= np.asarray(steps)[None, :], axis=1).astype(float)
    if kind == 'warmup':                                    # linear warmup, then cosine to eps
        W = max(1, int(round(warm * R)))
        out = np.empty(R)
        out[:W] = (t[:W] + 1) / W
        v = (t[W:] - W) / max(1, R - 1 - W)
        out[W:] = eps + (1 - eps) * (1 + np.cos(np.pi * v)) / 2
        return out
    raise ValueError(kind)


def kernel(x, beta):
    """x: (n, R) per-step h*eta_t; beta: scalar or (n,). Returns G: (n, R)."""
    x = np.atleast_2d(np.asarray(x, float))
    n, R = x.shape
    beta = np.broadcast_to(np.asarray(beta, float), (n,))
    G = np.empty((n, R))
    w1, w2 = np.ones(n), np.zeros(n)
    for s in range(R - 1, -1, -1):
        xs = x[:, s]
        G[:, s] = w1 * xs - w2
        w1, w2 = w1 * (1 - xs) + w2, (w2 - w1 * xs) * beta
    return G


def kernel_beta0(x):
    """Theorem 4.2(d): G(s) = x_s prod_{t>s} (1 - x_t)."""
    x = np.atleast_2d(np.asarray(x, float))
    tail = np.concatenate([np.cumprod((1 - x)[:, ::-1], axis=1)[:, ::-1][:, 1:], np.ones((x.shape[0], 1))], axis=1)
    return x * tail


def simulate(x, beta, lam, y0=0.0, u0=0.0, noise=None):
    """Forward simulation of (1) in rescaled units. x: (R,), lam: (m, R). Returns y_R: (m,).
    noise: optional (m, R) added to lam inside the gradient (model (5))."""
    lam = np.atleast_2d(lam)
    m, R = lam.shape
    y = np.full(m, y0, float)
    u = np.full(m, u0, float)
    for t in range(R):
        tgt = lam[:, t] if noise is None else lam[:, t] + noise[:, t]
        u = beta * u + (y - tgt)
        y = y - x[t] * u
    return y


def stable(x, beta):
    """Heavy-ball stability on a quadratic: 0 <= x_t < 2(1 + beta) for every t."""
    return np.all((x >= 0) & (x < 2 * (1 + np.asarray(beta)[..., None])), axis=-1)


def underdamped(x0, beta):
    """Complex eigenvalues of A'_0: (1 + beta - x0)^2 < 4 beta."""
    return (1 + beta - x0) ** 2 < 4 * beta


def sign_changes(G, rtol=1e-9):
    """Sign changes along the last axis, ignoring entries below rtol * max|G|."""
    G = np.atleast_2d(G)
    thr = rtol * np.max(np.abs(G), axis=1, keepdims=True)
    s = np.where(np.abs(G) <= thr, 0, np.sign(G))
    out = np.zeros(G.shape[0], int)
    for i in range(G.shape[0]):
        nz = s[i][s[i] != 0]
        out[i] = int(np.sum(nz[1:] != nz[:-1]))
    return out


def ustar(kappa_eff, eps):
    """Smallest root t > 0 of (1-eps) t (1+t^2) / (1+eps t^2)^2 = kappa_eff / pi; u* = (2/pi) arctan t.
    If there is no root (floor large relative to kappa), returns u* = 1 and no_root = True."""
    k = np.atleast_1d(np.asarray(kappa_eff, float))
    e = np.broadcast_to(np.asarray(eps, float), k.shape)
    f = lambda t: (1 - e[:, None]) * t * (1 + t ** 2) / (1 + e[:, None] * t ** 2) ** 2
    grid = np.logspace(-8, 8, 6001)[None, :]
    above = f(grid) >= (k / np.pi)[:, None]
    has = above.any(axis=1)
    j = np.argmax(above, axis=1)
    lo = np.where(j > 0, grid[0, np.maximum(j - 1, 0)], 0.0)
    hi = grid[0, j]
    target = k / np.pi
    fs = lambda t: (1 - e) * t * (1 + t ** 2) / (1 + e * t ** 2) ** 2
    for _ in range(200):
        mid = (lo + hi) / 2
        go = fs(mid) < target
        lo, hi = np.where(go, mid, lo), np.where(go, hi, mid)
    u = np.where(has, 2 / np.pi * np.arctan((lo + hi) / 2), 1.0)
    return u, ~has
