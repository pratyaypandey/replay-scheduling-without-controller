"""Shared model definition for the ramp theory track (see MODEL.md).

Everything here is the model M of MODEL.md, coordinate by coordinate:
  per eigen-direction i (curvature h_i, gap Delta_i = a_i - b_i), normalized
  position y = (theta - b)_i / Delta_i  (y = 0 new optimum, y = 1 old optimum),
  normalized velocity u = v_i / Delta_i, heavy ball in the PyTorch convention:
      u_{t+1} = beta u_t + h (y_t - lam_t)
      y_{t+1} = y_t - eta_t u_{t+1}
  final objective  F = 1/2 sum_i c_i [ (y_{R,i} - w)^2 + w (1 - w) ],  c_i = h_i Delta_i^2.
"""
import numpy as np

HI, LO = .01, 1e-4  # MNIST harness defaults (src/mlp/f4_base.py lr)


# ---- learning-rate schedules: same formulas as src/schedulers/lr_schedules.py ----
def cosine(R, hi=HI, lo=LO):
    r = np.arange(R)
    return lo + .5 * (hi - lo) * (1 + np.cos(np.pi * r / (R - 1)))


def constant(R, hi=HI, lo=LO):
    return np.full(R, hi)


def step(R, hi=HI, lo=LO):
    r = np.arange(R)
    return np.where(r < R // 2, hi, np.where(r < 3 * R // 4, hi / 10, hi / 100))


def warmup_cosine(R, hi=HI, lo=LO):
    r = np.arange(R)
    warm = R // 10
    up = lo + (hi - lo) * r / warm
    down = lo + .5 * (hi - lo) * (1 + np.cos(np.pi * (r - warm) / (R - 1 - warm)))
    return np.where(r < warm, up, down)


def reversed_cosine(R, hi=HI, lo=LO):
    return cosine(R, hi, lo)[::-1].copy()


SCHEDULES = dict(cosine=cosine, constant=constant, step=step,
                 warmup_cosine=warmup_cosine, reversed_cosine=reversed_cosine)


# ---- replay schedules ----
def ramp(R, lo=.2, hi=.8):
    """Linear replay ramp lo -> hi over the task (the published 0.2-to-0.8 ramp)."""
    return lo + (hi - lo) * np.arange(R) / (R - 1)


def window(R, W, k, base, add=.3):
    """base schedule plus `add` in window k (0-based) of W equal windows."""
    lam = np.array(base, dtype=float).copy()
    idx = np.array_split(np.arange(R), W)[k]
    lam[idx] += add
    return lam


# ---- dynamics ----
def simulate(lam, eta, h, y0=1.0, u0=0.0, beta=.9):
    """Run model M in one direction; returns y_R (scalar)."""
    y, u = float(y0), float(u0)
    for t in range(len(eta)):
        u = beta * u + h * (y - lam[t])
        y = y - eta[t] * u
    return y


def simulate_vec(lam, eta, hs, y0, beta=.9):
    """Vectorized over directions: hs, y0 arrays of shape (d,). Returns y_R (d,)."""
    hs = np.asarray(hs, float)
    y = np.array(y0, float) * np.ones_like(hs)
    u = np.zeros_like(hs)
    for t in range(len(eta)):
        u = beta * u + hs * (y - lam[t])
        y = y - eta[t] * u
    return y


def G(eta, h, beta=.9):
    """Exact response kernel G_h(s) = d y_R / d lam_s (T1), by the backward costate.

    G_h(s) = h * e1^T A_{R-1} ... A_{s+1} (eta_s, -1)^T,  A_t = [[1 - eta_t h, -eta_t beta], [h, beta]].
    """
    R = len(eta)
    out = np.zeros(R)
    px, pu = 1.0, 0.0  # e1^T A_{R-1} ... A_{t+1}
    for t in range(R - 1, -1, -1):
        out[t] = h * (eta[t] * px - pu)
        px, pu = px * (1 - eta[t] * h) + pu * h, -px * eta[t] * beta + pu * beta
    return out


def free_response(eta, h, y0=1.0, beta=.9):
    """y_R with lam = 0 (the affine offset in T1)."""
    return simulate(np.zeros(len(eta)), eta, h, y0, 0.0, beta)


def F(yR, c, w):
    yR, c = np.asarray(yR, float), np.asarray(c, float)
    return .5 * np.sum(c * ((yR - w) ** 2 + w * (1 - w)))


def windows(x, W):
    return np.array([s.sum() for s in np.array_split(np.asarray(x), W)])


def kappa_to_h(kappa, hi, R, beta=.9):
    """kappa = h * eta_0 * R / (1 - beta)."""
    return kappa * (1 - beta) / (hi * R)
