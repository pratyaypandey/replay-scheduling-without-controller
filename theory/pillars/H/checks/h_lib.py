"""Pillar H library: model M (shared Hessian) + minibatch noise (N2), exact moments in the eigenbasis.

Run scripts from theory/ (so `import model`, `import model2` work); this file adds the paths itself.

Setting (THM.md sec. 1). Eigen-direction i of the shared Hessian H: curvature h_i, gap Delta_i = (a - b)_i,
multiplicity k_i (k_i identical directions; used for the noise "bulk"). Coordinates x_i = (theta - b)_i,
velocity v_i. Heavy ball, PyTorch convention. Each of the b samples is iid from the mixture (old w.p. lam_t);
x ~ N(0, H), labels y = <x, opt_c> + eps, eps ~ N(0, sigma2_c).

Exact conditional noise covariance, diagonal entry i (Lemma H0):
  b N_ii = h_i^2 [ (x_i - lam Delta_i)^2 + 2 lam (1 - lam) Delta_i^2 ] + h_i S(theta),
  S(theta) = sum_j k_j h_j [ (x_j - lam Delta_j)^2 + lam (1 - lam) Delta_j^2 ] + lam s_o + (1 - lam) s_n
          (= 2 L_mix(theta) + label noise).
Off-diagonal noise entries never enter E[F] under a shared Hessian (THM.md Lemma H1).
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_here, "..", "..", "..")))
import numpy as np  # noqa: E402
import model as m1  # noqa: E402


class Spec:
    """Directions: h (curvatures), Delta (old-minus-new gaps), k (multiplicities)."""

    def __init__(self, h, Delta, k=None):
        self.h = np.asarray(h, float)
        self.D = np.asarray(Delta, float)
        self.k = np.ones_like(self.h) if k is None else np.asarray(k, float)

    @property
    def c(self):
        return self.h * self.D ** 2

    def plus(self, other):
        return Spec(np.r_[self.h, other.h], np.r_[self.D, other.D], np.r_[self.k, other.k])


def _lams(lam):
    return np.asarray(lam, float)


def det_path(spec, lam, eta, beta=.9, y0=1.0, u0=0.0):
    """Deterministic mean path. Returns X (R+1, n) of x_t (x_0 = y0 * Delta), and V (R+1, n)."""
    lam = _lams(lam)
    R, n = len(eta), len(spec.h)
    X, Vv = np.empty((R + 1, n)), np.empty((R + 1, n))
    x, v = y0 * spec.D.copy(), u0 * spec.D.copy()
    X[0], Vv[0] = x, v
    for t in range(R):
        v = beta * v + spec.h * (x - lam[t] * spec.D)
        x = x - eta[t] * v
        X[t + 1], Vv[t + 1] = x, v
    return X, Vv


def F_det(spec, lam, eta, w, beta=.9, y0=1.0):
    X, _ = det_path(spec, lam, eta, beta, y0)
    x = X[-1]
    return .5 * np.sum(spec.k * spec.h * (w * (x - spec.D) ** 2 + (1 - w) * x ** 2))


def _noise_diag(spec, lam_t, x, P, s_o, s_n, b):
    """b-scaled diagonal noise N_ii (divided by b at the end), exact, given mean x and variance P."""
    h, D, k = spec.h, spec.D, spec.k
    e2 = (x - lam_t * D) ** 2 + P
    mix = lam_t * (1 - lam_t)
    S = np.sum(k * h * (e2 + mix * D ** 2)) + lam_t * s_o + (1 - lam_t) * s_n
    return (h ** 2 * (e2 + 2 * mix * D ** 2) + h * S) / b


def moments(spec, lam, eta, b, w, beta=.9, y0=1.0, s_o=0.0, s_n=0.0, path=False):
    """Exact E[F] under (N2). Returns (E[F], F_det, P_R) [and per-step P if path]. b may be np.inf."""
    lam = _lams(lam)
    h, D, k = spec.h, spec.D, spec.k
    n, R = len(h), len(eta)
    x, v = y0 * D.copy(), np.zeros(n)
    sxx, sxv, svv = np.zeros(n), np.zeros(n), np.zeros(n)   # per-direction 2x2 covariance of (x, v)
    hist = []
    for t in range(R):
        Nd = np.zeros(n) if np.isinf(b) else _noise_diag(spec, lam[t], x, sxx, s_o, s_n, b)
        e = eta[t]
        # A = [[1 - e h, -e beta], [h, beta]], B = (-e, 1)
        a11, a12, a21, a22 = 1 - e * h, -e * beta, h, beta * np.ones(n)
        nxx = a11 * a11 * sxx + 2 * a11 * a12 * sxv + a12 * a12 * svv + e * e * Nd
        nxv = a11 * a21 * sxx + (a11 * a22 + a12 * a21) * sxv + a12 * a22 * svv - e * Nd
        nvv = a21 * a21 * sxx + 2 * a21 * a22 * sxv + a22 * a22 * svv + Nd
        sxx, sxv, svv = nxx, nxv, nvv
        v = beta * v + h * (x - lam[t] * D)
        x = x - e * v
        if path:
            hist.append(sxx.copy())
    Fd = .5 * np.sum(k * h * (w * (x - D) ** 2 + (1 - w) * x ** 2))
    EF = Fd + .5 * np.sum(k * h * sxx)
    return (EF, Fd, sxx, hist) if path else (EF, Fd, sxx)


def series(spec, lam, eta, w, K=4, beta=.9, y0=1.0, s_o=0.0, s_n=0.0):
    """Coefficients V_1..V_K of E[F] = F_det + sum_k V_k b^{-k} (Thm H1(c)). Exact recursion:
    order-1 covariance is driven by the mean-path noise; order k+1 by the state-dependent part of the
    noise evaluated on the order-k variance."""
    lam = _lams(lam)
    h, D, k = spec.h, spec.D, spec.k
    n, R = len(h), len(eta)
    X, _ = det_path(spec, lam, eta, beta, y0)
    S = [[np.zeros(n), np.zeros(n), np.zeros(n)] for _ in range(K)]
    for t in range(R):
        e = eta[t]
        a11, a12, a21, a22 = 1 - e * h, -e * beta, h, beta * np.ones(n)
        srcs = []
        for j in range(K):
            if j == 0:
                Nd = _noise_diag(spec, lam[t], X[t], 0 * h, s_o, s_n, 1.0)
            else:
                P = S[j - 1][0]
                Nd = h ** 2 * P + h * np.sum(k * h * P)     # linear (state-variance) part, b = 1
            srcs.append(Nd)
        for j in range(K):
            sxx, sxv, svv = S[j]
            Nd = srcs[j]
            S[j] = [a11 * a11 * sxx + 2 * a11 * a12 * sxv + a12 * a12 * svv + e * e * Nd,
                    a11 * a21 * sxx + (a11 * a22 + a12 * a21) * sxv + a12 * a22 * svv - e * Nd,
                    a21 * a21 * sxx + 2 * a21 * a22 * sxv + a22 * a22 * svv + Nd]
    return np.array([.5 * np.sum(k * h * S[j][0]) for j in range(K)])


def kernels(spec, eta, beta=.9):
    """G_i(s) from model.G (T1 Thm 1), shape (n, R)."""
    return np.array([m1.G(eta, hi, beta) for hi in spec.h])


def V1_kernel(spec, lam, eta, beta=.9, y0=1.0, s_o=0.0, s_n=0.0, parts=False):
    """Leading noise coefficient in kernel form (Thm H2):
    V1 = 1/2 sum_s [ sum_i k_i c_i G_i(s)^2 ((y_is - lam_s)^2 + 2 lam_s(1-lam_s))
                     + Gamma(s) (sum_j k_j c_j ((y_js - lam_s)^2 + lam_s(1-lam_s)) + s_lam) ],
    Gamma(s) = sum_i k_i G_i(s)^2. parts=True splits it into
      mix   : 1/2 sum_s lam(1-lam) sum_i k_i c_i G_i^2           (the mixture term alone)
      cross : 1/2 sum_s lam(1-lam) [sum_i k_i c_i G_i^2 + Gamma C] (within-task noise at the mixed optimum)
      track : 1/2 sum_s (sum_i k_i c_i G_i^2 (y-lam)^2 + Gamma sum_j k_j c_j (y_j-lam)^2)
      label : 1/2 sum_s Gamma(s) (lam s_o + (1-lam) s_n)."""
    lam = _lams(lam)
    G = kernels(spec, eta, beta)                     # (n, R)
    X, _ = det_path(spec, lam, eta, beta, y0)
    k, c, D = spec.k, spec.c, spec.D
    R = len(eta)
    with np.errstate(invalid='ignore', divide='ignore'):
        e2 = (X[:R] - lam[:, None] * D) ** 2                       # (R, n) tracking error squared (raw units)
    hE2 = spec.h * e2                                              # c_i (y - lam)^2
    W = (k * c * G.T ** 2)                                          # (R, n) k_i c_i G_i(s)^2
    Gam = (k * G.T ** 2).sum(1)                                     # (R,)
    C = np.sum(k * c)
    ml = lam * (1 - lam)
    mix = .5 * np.sum(ml * W.sum(1))
    cross = .5 * np.sum(ml * (W.sum(1) + Gam * C))
    track = .5 * np.sum((spec.h * k * G.T ** 2 * e2).sum(1) + Gam * (k * hE2).sum(1))
    label = .5 * np.sum(Gam * (lam * s_o + (1 - lam) * s_n))
    tot = mix + cross + track + label
    return (tot, dict(mix=mix, cross=cross, track=track, label=label)) if parts else tot


def to_full(spec, rng):
    """Random-rotation full-matrix realization (multiplicities must be 1): (H, a, b)."""
    assert np.all(spec.k == 1)
    n = len(spec.h)
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    H = (V * spec.h) @ V.T
    bvec = rng.standard_normal(n)
    a = bvec + V @ spec.D
    return H, a, bvec, V


# ---------------------------------------------------------------- harness settings
MNIST = dict(R=1200, hi=.01, lo=1e-4)
CIFAR = dict(R=1000, hi=.1, lo=1e-4)   # E2 optional cell (sr_train R = 1000); CIFAR runner R = 500 also used


def kappa_spec(kappas, c, R, hi, beta=.9, Delta_scale=1.0):
    """Conflict directions at given kappa with weights c (c_i = h_i Delta_i^2)."""
    hs = m1.kappa_to_h(np.asarray(kappas, float), hi, R, beta)
    D = np.sqrt(np.asarray(c, float) / hs) * Delta_scale
    return Spec(hs, D)


def bulk_spec(kappa_b, N_b, R, hi, beta=.9):
    """N_b identical directions with Delta = 0 (no conflict) at kappa_b: they only carry noise."""
    return Spec([m1.kappa_to_h(kappa_b, hi, R, beta)], [0.0], [float(N_b)])


def moments_ws(spec, lam, eta, b, ws, beta=.9, y0=1.0, s_o=0.0, s_n=0.0):
    """Same recursion as `moments`, evaluated for several objective weights w at once (the dynamics do
    not depend on w). Returns arrays (E[F](w), F_det(w))."""
    _, _, P = moments(spec, lam, eta, b, .5, beta, y0, s_o, s_n)
    X, _ = det_path(spec, lam, eta, beta, y0)
    x = X[-1]
    h, D, k = spec.h, spec.D, spec.k
    Fd = np.array([.5 * np.sum(k * h * (w * (x - D) ** 2 + (1 - w) * x ** 2)) for w in ws])
    return Fd + .5 * np.sum(k * h * P), Fd
