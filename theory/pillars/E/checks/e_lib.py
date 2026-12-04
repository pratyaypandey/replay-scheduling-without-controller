"""Helpers for pillar E (single crossing). See pillars/E/THM.md for the statements.

Run the checks from theory/ so that `import model` and `import model2` work:
    python3 pillars/E/checks/e_check.py

Notation (shared-Hessian reduction, MODEL.md): direction i has curvature h_i, weight c_i = h_i Delta_i^2,
normalized position y (0 = new optimum, 1 = old optimum), x_t = eta_t h.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import model as m1  # noqa: E402


# ------------------------------------------------------------------ kernels
def kernels(eta, hs, beta=0.0):
    """G_h(s) for every h in hs (shape (n, R)), by the backward costate of MODEL.md, vectorized over h.
    Same recursion as model.G (cross-checked in e_check.py)."""
    eta = np.asarray(eta, float)
    hs = np.atleast_1d(np.asarray(hs, float))
    R = len(eta)
    out = np.empty((hs.size, R))
    px = np.ones_like(hs)
    pu = np.zeros_like(hs)
    for t in range(R - 1, -1, -1):
        out[:, t] = hs * (eta[t] * px - pu)
        px, pu = px * (1 - eta[t] * hs) + pu * hs, -px * eta[t] * beta + pu * beta
    return out


def persist(eta, hs):
    """Pi_s(h) = prod_{t=s+1}^{R-1} (1 - eta_t h) for s = -1, 0, ..., R-1 (beta = 0). Shape (n, R+1);
    column 0 is s = -1 (that is, P(h) = prod over all t), the last column is s = R-1 (empty product = 1)."""
    eta = np.asarray(eta, float)
    hs = np.atleast_1d(np.asarray(hs, float))
    f = 1 - np.outer(hs, eta)                       # (n, R), factor of step t
    rc = np.cumprod(f[:, ::-1], axis=1)[:, ::-1]    # rc[:, t] = prod_{u >= t} f_u
    return np.concatenate([rc, np.ones((hs.size, 1))], axis=1)  # column j <-> s = j - 1


def yR_sim(eta, hs, lam, y0, beta=0.0, u0=0.0):
    """Forward simulation of y_R for every direction (vectorized), PyTorch heavy ball (MODEL.md)."""
    hs = np.atleast_1d(np.asarray(hs, float))
    y = np.ones_like(hs) * np.asarray(y0, float)
    u = np.ones_like(hs) * np.asarray(u0, float)
    for t in range(len(eta)):
        u = beta * u + hs * (y - lam[t])
        y = y - eta[t] * u
    return y


def yR_formula(eta, hs, lam, y0):
    """Lemma E2 (beta = 0): y_R = lam_{R-1} + (y0 - lam_0) P(h) - sum_{s=0}^{R-2} (lam_{s+1} - lam_s) Pi_s(h)."""
    Pi = persist(eta, hs)
    lam = np.asarray(lam, float)
    dl = np.diff(lam)                               # lam_{s+1} - lam_s, s = 0..R-2
    return lam[-1] + (np.asarray(y0, float) - lam[0]) * Pi[:, 0] - Pi[:, 1:len(lam)] @ dl


# ------------------------------------------------------------------ thresholds and single crossing
def omega(K, c, y):
    """Threshold form (Thm E0(b)): S(k) = sum_i c_i K_i(k) (y_i - w) = B(k) (omega(k) - w)."""
    K = np.asarray(K, float)
    c = np.asarray(c, float)
    y = np.asarray(y, float)
    B = c @ K
    return B, (c * y) @ K / B


def window_omega(g, c, y, delta):
    """Thm E1: window responses dF_k = delta B_k (omega_k - w), omega_k = omega0_k + tau_k,
    tau_k = (delta/2) sum_i c_i g_ik^2 / sum_i c_i g_ik. g has shape (n, W) (window masses)."""
    B, om0 = omega(g, c, y)
    tau = 0.5 * delta * (np.asarray(c) @ (g ** 2)) / B
    return B, om0, tau, om0 + tau


def helps_terminal(x):
    """True iff {k : x_k < 0} is a terminal segment (possibly empty or everything):
    once replay helps (x < 0, x = change in loss), it helps at every later index."""
    neg = np.asarray(x) < 0
    if not neg.any():
        return True
    return bool(neg[np.argmax(neg):].all())


def hurts_terminal(x):
    """True iff {k : x_k > 0} is a terminal segment (the reversed, help -> hurt, single crossing)."""
    return helps_terminal(-np.asarray(x))


def bad_intervals(om):
    """W_bad = union over k < k' of (om_k, om_k'] (Thm E0(c)), returned as merged half-open intervals (lo, hi].
    Computed directly from the definition: w is bad iff some k' has min_{k<k'} om_k < w <= om_k'.
    (THM.md shows it also equals the union of (om_j, om_{j+1}] over the up-steps j.)"""
    om = np.asarray(om, float)
    runmin = np.minimum.accumulate(om)
    iv = [(runmin[k - 1], om[k]) for k in range(1, len(om)) if om[k] > runmin[k - 1]]
    iv.sort()
    merged = []
    for lo, hi in iv:
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def measure(iv):
    return float(sum(hi - lo for lo, hi in iv))


def up_variation(x):
    return float(np.clip(np.diff(np.asarray(x, float)), 0, None).sum())


def signs(x, plus="+", minus="-"):
    return "".join(plus if v > 0 else (minus if v < 0 else "0") for v in x)


def windows(K, W):
    """Window masses for each row of K (shape (n, R)) over W equal consecutive blocks (model.windows)."""
    K = np.atleast_2d(K)
    return np.array([m1.windows(k, W) for k in K])
