"""Pillar C (momentum) library. Every formula here is stated and proved in pillars/C/THM.md.

Notation (THM.md section 1). One eigendirection with curvature h, heavy ball (PyTorch convention):
    u_{t+1} = beta u_t + h (y_t - lam_t),   y_{t+1} = y_t - eta_t u_{t+1},   t = 0..R-1.
Kernel G(s) = d y_R / d lam_s.  x_t = h eta_t.  Reversed index n = R-1-s, xr[n] = x_{R-1-n}.
Persistence P_t (C0): P_R = P_{R-1} = 1, P_{t-1} = (1 + beta - x_t) P_t - beta P_{t+1};
G(s) = P_s - P_{s-1}.  Q_n = P_{R-1-n} (reversed Polyak heavy ball started at rest at 1).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))  # theory
import model as m  # noqa: E402

# ------------------------------------------------------------------ kernels, three independent ways


def G_impulse(eta, h, beta):
    """Kernel by literal forward simulation of the PyTorch heavy ball with a unit impulse in
    lam at each step s (all R impulses at once, vectorized). Independent of any costate."""
    R = len(eta)
    y = np.zeros(R)  # y[s] = perturbation of y caused by the impulse at step s
    u = np.zeros(R)
    for t in range(R):
        imp = np.zeros(R)
        imp[t] = 1.0
        u = beta * u + h * (y - imp)
        y = y - eta[t] * u
    return y


def persistence(eta, h, beta):
    """P_t for t = -1..R (returned as array p with p[t+1] = P_t), by the reversed recursion (C0)."""
    R = len(eta)
    p = np.empty(R + 2)
    p[R + 1] = 1.0  # P_R
    p[R] = 1.0      # P_{R-1}
    for t in range(R - 1, -1, -1):  # compute P_{t-1}
        p[t] = (1 + beta - h * eta[t]) * p[t + 1] - beta * p[t + 2]
    return p


def G_rev(eta, h, beta):
    """Kernel from the reversed Polyak heavy-ball identity G(s) = P_s - P_{s-1} (C0)."""
    p = persistence(eta, h, beta)
    return p[1:-1] - p[:-2]


def G_volterra(eta, h, beta):
    """Kernel from the Volterra form (C0(c)): V_n = beta V_{n-1} + x_n Q_n, Q_{n+1} = Q_n - V_n,
    G(R-1-n) = V_n (no cancellation)."""
    R = len(eta)
    xr = h * eta[::-1]
    V = np.empty(R)
    Q, v = 1.0, 0.0
    for n in range(R):
        v = beta * v + xr[n] * Q
        V[n] = v
        Q = Q - v
    return V[::-1].copy()


def G_eff(eta, h, beta):
    """beta = 0 kernel at the effective lr eta/(1 - beta) (T1 Thm 1(e))."""
    return m.G(eta / (1 - beta), h, 0.0)


def delivered_lr(eta, beta):
    """eta_tilde_s = sum_{t >= s} beta^{t-s} eta_t (C2)."""
    R = len(eta)
    out = np.zeros(R)
    acc = 0.0
    for s in range(R - 1, -1, -1):
        acc = eta[s] + beta * acc
        out[s] = acc
    return out


# ------------------------------------------------------------------ frozen-coefficient quantities

def x_minus(beta):
    return (1 - np.sqrt(beta)) ** 2


def x_plus(beta):
    return (1 + np.sqrt(beta)) ** 2


def v_minus(x, beta):
    """Slow-mode rate v_-(x) = 1 - mu_1(x) (C3), rationalized form, x <= x_-."""
    x = np.asarray(x, float)
    D = np.clip((1 - beta + x) ** 2 - 4 * x, 0, None)
    return 2 * x / ((1 - beta + x) + np.sqrt(D))


def r_minus(x, beta):
    v = v_minus(x, beta)
    return v / (1 - v)


def mu1(x, beta):
    return 1 - v_minus(x, beta)


def theta(x, beta):
    """theta(x) = beta / mu_1(x)^2 = mu_2/mu_1 (C3)."""
    return beta / mu1(x, beta) ** 2


def e_plus(x, beta):
    """e^+(x) = (1 - beta) v_-(x)/x - 1, closed form (C3)."""
    x = np.asarray(x, float)
    D = np.clip((1 - beta + x) ** 2 - 4 * x, 0, None)
    return 4 * beta * x / (((1 - beta - x) + np.sqrt(D)) * ((1 - beta + x) + np.sqrt(D)))


# ------------------------------------------------------------------ C3 envelope (effective-lr comparison)

def c3_envelope(eta, h, beta, mmax=400):
    """Two-sided bound L^- <= log(G/G_eff) <= L^+ of Theorem C3, at every s in the overdamped
    tail with non-increasing lr there.  Returns (s_index array, Lminus, Lplus) for s in the tail.
    Uses only the schedule (no kernel values)."""
    R = len(eta)
    xr = h * eta[::-1]          # reversed: xr[n] = x_{R-1-n}
    a = xr / (1 - beta)
    xm = x_minus(beta)
    # tail in reversed index: n = 0..N-1 with xr[k] <= x_- for all k <= n and xr non-decreasing
    N = 0
    while N < R and xr[N] <= xm and (N == 0 or xr[N] >= xr[N - 1] - 1e-18):
        N += 1
    ep = e_plus(xr[:N], beta)
    em = np.full(N, -beta)
    rm = r_minus(xr[:N], beta)
    th = theta(xr[:N], beta)
    for n in range(1, N):
        ms = np.arange(1, min(n, mmax) + 1)
        k = n - ms
        cand = beta * ((1 - beta) * rm[k] * (1 - th[k] ** ms) / xr[n] - 1)
        em[n] = max(-beta, cand.max())
    # log(G/G_eff)(n) = log(1 + e_n) + sum_{k<n} log(1 - a_k e_k/(1 - a_k))
    lo_terms = np.log1p(-a[:N] * ep / (1 - a[:N]))   # most negative per-step term
    hi_terms = np.log1p(-a[:N] * em / (1 - a[:N]))   # most positive per-step term
    cum_lo = np.concatenate([[0], np.cumsum(lo_terms)[:-1]])
    cum_hi = np.concatenate([[0], np.cumsum(hi_terms)[:-1]])
    Lm = np.log1p(em) + cum_lo
    Lp = np.log1p(ep) + cum_hi
    s = R - 1 - np.arange(N)
    return s, Lm, Lp


# ------------------------------------------------------------------ C5 head bound (underdamped head)

def tail_split(eta, h, beta):
    """n1 = first reversed index with x > x_- (the overdamped tail is n < n1); R if none."""
    xr = h * eta[::-1]
    bad = np.nonzero(xr > x_minus(beta))[0]
    return int(bad[0]) if bad.size else len(eta)


def sign_persistence(eta, h, beta):
    """K* of Lemma C5.2: Q_n > 0 for all n <= n1 + K* + 1.  Returns (n1, Kstar)."""
    R = len(eta)
    xr = h * eta[::-1]
    n1 = tail_split(eta, h, beta)
    if n1 >= R:
        return n1, np.inf
    sb = np.sqrt(beta)
    K = -1
    xbar = -np.inf
    while n1 + K + 1 < R:
        xbar = max(xbar, xr[n1 + K + 1])
        T = 1 + beta - xbar
        c = np.clip(T / (2 * sb), -1, 1)
        phi = np.arccos(c)
        lim = np.inf if phi == 0 else np.pi / (2 * phi) - 1.5
        if K + 1 < lim:
            K += 1
        else:
            break
    return n1, K


def r_low(xr, beta, N, mmax=400):
    """Lower bounds r^low_k <= r_k (Lemma C3.2(b)) for k < N, valid when xr is non-decreasing
    and <= x_- on 0..N-1."""
    rm = r_minus(xr[:N], beta)
    th = theta(xr[:N], beta)
    out = np.zeros(N)
    for k in range(1, N):
        ms = np.arange(1, min(k, mmax) + 1)
        j = k - ms
        out[k] = max(0.0, np.max(rm[j] * (1 - th[j] ** ms)))
    return out


def head_bound(eta, h, beta, gamma):
    """Explicit bound of Theorem C5 for the underdamped head (non-increasing lr), gamma in
    (0, x_+ - x_-).  Reversed index n; the overdamped tail is n < n1.  Returns a dict with
    n1, Kstar, PiQ (bound on Q_{n1-1} = P_{sigma-1}), Qbound (bound on |Q_n|, n = n1-1..R),
    neg_bound (bound on negative kernel mass), pos_lower (lower bound on positive mass),
    head_mass_bound (bound on sum of |G| over the head), P_m1_bound (bound on |P_{-1}|)."""
    R = len(eta)
    xr = np.concatenate([h * eta[::-1], [h * eta[0]]])   # xr[R] only used for the last step
    xm, xp = x_minus(beta), x_plus(beta)
    sb = np.sqrt(beta)
    n1, K = sign_persistence(eta, h, beta)
    if n1 >= 1:
        rl = r_low(xr, beta, n1)
        rho_low = xr[:n1] + beta * rl
        PiQ = float(np.prod(1 - rho_low[:n1 - 1]))     # Q_{n1-1} = prod_{k < n1-1} (1 - rho_k)
    else:
        PiQ = 1.0
    out = dict(n1=n1, Kstar=K, PiQ=PiQ)
    if n1 >= R:
        out.update(neg_bound=0.0, head_mass_bound=0.0, pos_lower=1 - PiQ, P_m1_bound=PiQ,
                   Qbound=np.array([]))
        return out
    # positive mass >= 1 - P_{sigma-1}, and P_{sigma-1} = Q_{n1-1} <= PiQ
    out["pos_lower"] = 1 - PiQ
    if np.any(xr[n1:] >= xp - gamma) or np.any(xr[n1:R] < xm):
        raise ValueError("head leaves (x_-, x_+ - gamma); bound not applicable")
    # positive segment n = n1-1 .. n1+K+1: Q_n <= PiQ * prod of critical-map ratios (upper comparison)
    nK = n1 + K + 1                       # last index with Q guaranteed > 0
    J = nK - (n1 - 1)
    up = np.empty(J + 1)                  # up[j] bounds R_{n1-1+j} = Q_{n1+j}/Q_{n1-1+j}, j = 0..J
    lo = np.empty(J + 1)
    prev_up, prev_lo = 1.0, sb            # bounds on R_{n1-1} (Lemma C5.1)
    up[0], lo[0] = prev_up, prev_lo
    xbar = xr[n1:nK + 1].max()
    Tbar = 1 + beta - xbar
    for j in range(1, J + 1):
        prev_up = 2 * sb - beta / prev_up
        prev_lo = Tbar - beta / prev_lo if prev_lo > 0 else -np.inf
        up[j], lo[j] = prev_up, prev_lo
    Qpos = PiQ * np.concatenate([[1.0], np.cumprod(up[:J])])   # bounds on Q_n, n = n1-1..nK
    # norm phase: enter at pair w_{n0} = (Q_{n0}, Q_{n0-1}) with n0 = n1 + je, je in 0..J, whose
    # ratio R_{n0-1} lies in [lo[je], up[je]] with lo[je] > 0; propagate the frozen-form norm.
    xi = np.maximum(xr, xm + gamma)
    T = 1 + beta - xi
    D = (xi - xm) * (xp - xi)
    d = np.minimum(xi - xm, xp - xi)
    nn = np.arange(n1, R)
    qall = sb * (1 + 2 * np.abs(xr[nn] - xi[nn]) / np.sqrt(D[nn]))
    qall = qall * np.sqrt(1 + np.abs(xi[nn + 1] - xi[nn]) / d[nn])   # q_n, n = n1..R-1
    best = None
    for je in range(0, J + 1):
        if not lo[je] > 0:
            break
        n0 = n1 + je
        if n0 > R:
            break
        quad = lambda r: 2 * r * r - 2 * T[n0] * r + 2 * beta
        nrm0 = Qpos[je] * np.sqrt(max(quad(lo[je]), quad(up[je]), 0.0))
        nrm = nrm0 * np.concatenate([[1.0], np.cumprod(qall[n0 - n1:])])   # ||w_n||, n = n0..R
        Qn = np.sqrt(2 * beta / D[n0:R + 1]) * nrm
        Qb = np.empty(R + 2 - n1)          # bounds for n = n1-1 .. R
        Qb[:] = np.inf
        Qb[:je + 1] = Qpos[:je + 1]
        Qb[je + 1:] = Qn
        npos = min(J, R + 1 - n1)          # Qpos covers n up to nK
        Qb[:npos + 1] = np.minimum(Qb[:npos + 1], Qpos[:npos + 1])
        ns = np.arange(n1 - 1, R + 1)
        sel = (ns >= nK + 1) & (ns <= R - 1)
        neg = float(np.sum(xr[ns[sel]] * Qb[sel]) / (1 - beta))
        if best is None or neg < best[0]:
            best = (neg, Qb, ns, je)
    neg, Qb, ns, je = best
    n0 = nK + 1
    # head mass (Theorem C5(e)): sum_{n >= n1} |V_n| <= [beta (1 - sqrt(beta)) PiQ + sum_{n >= n1} x_n |Q_n|]/(1 - beta)
    hsel = (ns >= n1) & (ns <= R - 1)
    V0 = (1 - sb) * PiQ if n1 >= 1 else 0.0
    hm = float((beta * V0 + np.sum(xr[ns[hsel]] * Qb[hsel])) / (1 - beta))
    out.update(neg_bound=neg, head_mass_bound=hm, P_m1_bound=float(Qb[-1]), Qbound=Qb,
               first_neg=n0, Qidx=ns, entry=je)
    return out


def best_head_bound(eta, h, beta, gammas=None):
    xm, xp = x_minus(beta), x_plus(beta)
    if gammas is None:
        gammas = xm * np.geomspace(1e-3, 3, 40)
    best = None
    for g in gammas:
        try:
            b = head_bound(eta, h, beta, g)
        except ValueError:
            continue
        if best is None or b["neg_bound"] < best["neg_bound"]:
            best = dict(b, gamma=g)
    return best


def neg_pos_mass(G):
    return float(-G[G < 0].sum()), float(G[G > 0].sum())


def kappa_h(kappa, eta0, R, beta=.9):
    return m.kappa_to_h(kappa, eta0, R, beta)
