"""Shared formulas for pillar D (peak law). Continuum kernels and their closed forms.

Notation (THM.md section 1): normalized lr e(u) = eta(u)/eta_0 on u in [0, 1], remaining integrated lr
E(u) = int_u^1 e, kappa = h eta_0 R / (1 - beta), continuum kernel K(u) = kappa e(u) exp(-kappa E(u)).
Discrete kernels come from model.py (model M) and model2.py (general model), imported here.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RAMP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, RAMP)
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.special import exp1, gammainc, gammaincc, gamma as Gfun  # noqa: E402

import model as m  # noqa: E402,F401
import model2 as m2  # noqa: E402,F401

EULER = 0.5772156649015329


# ------------------------------------------------------------------ cosine with floor eps
def e_cos(u, eps=0.0):
    return eps + (1 - eps) * .5 * (1 + np.cos(np.pi * u))


def th_minus_sin(th):
    """theta - sin(theta), without cancellation for small theta."""
    th = np.asarray(th, float)
    small = th < 2e-2
    ser = th ** 3 / 6 - th ** 5 / 120 + th ** 7 / 5040
    return np.where(small, ser, th - np.sin(th))


def E_cos(u, eps=0.0):
    """int_u^1 e_cos = eps (1-u) + (1-eps) (theta - sin theta)/(2 pi), theta = pi (1 - u)."""
    th = np.pi * (1 - np.asarray(u, float))
    return eps * (1 - u) + (1 - eps) * th_minus_sin(th) / (2 * np.pi)


def p_cos(u, eps=0.0):
    """(1/e)'(u) for cosine with floor."""
    return (1 - eps) * (np.pi / 2) * np.sin(np.pi * u) / e_cos(u, eps) ** 2


def g_eps(t, eps):
    """critical-point function in t = tan(pi u / 2): p = pi * g_eps(t)."""
    return (1 - eps) * t * (1 + t * t) / (1 + eps * t * t) ** 2


def K_cos(u, kappa, eps=0.0):
    return kappa * e_cos(u, eps) * np.exp(-kappa * E_cos(u, eps))


def t0(k):
    """root of t(1+t^2) = k/pi (T1 Cor 1(b)); Cardano."""
    q = k / np.pi
    d = np.sqrt(q * q / 4 + 1 / 27)
    t = np.cbrt(q / 2 + d) + np.cbrt(q / 2 - d)
    for _ in range(2):  # Newton polish (Cardano cancels badly for small q)
        t = t - (t * (1 + t * t) - q) / (1 + 3 * t * t)
    return t


def ustar(k):
    return 2 / np.pi * np.arctan(t0(k))


def crit_floor(eps):
    """(u_c, P): maximizer and maximum of p_cos(., eps) (Theorem D1(i))."""
    a, b = (1 - eps) / 2, (1 + eps) / 2
    c = (b - np.sqrt(b * b + 8 * a * a)) / (2 * a)
    u_c = np.arccos(c) / np.pi
    P = a * np.pi * np.sqrt(1 - c * c) / (b + a * c) ** 2
    return u_c, P


def roots_floor(kappa, eps):
    """(u1, u2) of p_cos = kappa for kappa < P(eps) (u1 main peak, u2 trough), via t-equation."""
    u_c, P = crit_floor(eps)
    tc = np.tan(np.pi * u_c / 2)
    f = lambda t: np.pi * g_eps(t, eps) - kappa
    t1 = brentq(f, 0, tc, xtol=1e-15, rtol=1e-15)
    hi = tc * 2
    while f(hi) > 0:
        hi *= 2
    t2 = brentq(f, tc, hi, xtol=1e-14, rtol=1e-15)
    return 2 / np.pi * np.arctan(t1), 2 / np.pi * np.arctan(t2)


# ------------------------------------------------------------------ general schedules (continuum, normalized)
def sched(name, u, eps=0.0, u_d=0.8, warm=0.1):
    u = np.asarray(u, float)
    if name == "cosine":
        return e_cos(u, eps)
    if name == "linear":
        return eps + (1 - eps) * (1 - u)
    if name == "constant":
        return np.ones_like(u)
    if name == "wsd_linear":
        return np.where(u < u_d, 1.0, eps + (1 - eps) * (1 - (u - u_d) / (1 - u_d)))
    if name == "step":
        return np.where(u < .5, 1.0, np.where(u < .75, .1, .01))
    if name == "warmup_cosine":
        v = (u - warm) / (1 - warm)
        return np.where(u < warm, eps + (1 - eps) * u / warm, e_cos(np.clip(v, 0, 1), eps))
    if name == "reversed_cosine":
        return e_cos(1 - u, eps)
    raise KeyError(name)


def disc_sched(name, R, eps=0.0, u_d=0.8):
    """Discrete normalized lr (eta_0 = 1). Uses model.py where it has the schedule."""
    if name in ("cosine", "constant", "step", "warmup_cosine", "reversed_cosine"):
        return m.SCHEDULES[name](R, 1.0, eps)
    s = np.arange(R) / (R - 1)
    return sched(name, s, eps, u_d)


# ------------------------------------------------------------------ discrete helpers
def peak_interp(G):
    """argmax with parabolic interpolation (in steps)."""
    s = int(np.argmax(G))
    if 0 < s < len(G) - 1:
        a, b, c = G[s - 1], G[s], G[s + 1]
        den = a - 2 * b + c
        return s + (.5 * (a - c) / den if den != 0 else 0.0)
    return float(s)


def kernel(eta, kappa, beta=0.0):
    """discrete model-M kernel for curvature given by kappa = h eta_0 R / (1 - beta) (eta_0 = eta[0] max)."""
    R = len(eta)
    h = kappa * (1 - beta) / (np.max(eta) * R)
    return m.G(eta, h, beta), h


# ------------------------------------------------------------------ spectra
def dP(a, lo, hi):
    """P(a, hi) - P(a, lo) for the regularized lower incomplete gamma, without cancellation."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return np.where(lo > a, gammaincc(a, lo) - gammaincc(a, hi), gammainc(a, hi) - gammainc(a, lo))


def chi_powerlaw(z, k1, k2, alpha):
    """chi(z) = z psi(z) = mean of s ~ s^{1-alpha} e^{-s} on [z k1, z k2] (alpha < 2)."""
    a = 2 - alpha
    lo, hi = z * k1, z * k2
    num = Gfun(a + 1) * dP(a + 1, lo, hi)
    den = Gfun(a) * dP(a, lo, hi)
    return num / den


def phi_powerlaw(z, k1, k2, alpha):
    """phi(z) = int kappa e^{-kappa z} kappa^{-alpha} dkappa / int kappa^{-alpha} dkappa over [k1, k2] (alpha < 2)."""
    a = 2 - alpha
    if abs(alpha - 1) < 1e-12:
        norm = np.log(k2 / k1)
    else:
        norm = (k2 ** (1 - alpha) - k1 ** (1 - alpha)) / (1 - alpha)
    z = np.asarray(z, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = Gfun(a) * dP(a, z * k1, z * k2) / z ** a
        lim = (k2 ** a - k1 ** a) / a  # z -> 0
    return np.where(z > 0, val, lim) / norm


def Kbar(u, sched_e, sched_E, k1, k2, alpha):
    """mixture kernel e(u) phi(E(u))."""
    return sched_e(u) * phi_powerlaw(sched_E(u), k1, k2, alpha)


def tailmass_loguniform(z, k1, k2):
    """int_{k1}^{k2} (1 - e^{-kappa z}) dkappa/(kappa L): mass of the log-uniform mixture with E(u) <= z."""
    L = np.log(k2 / k1)
    return 1 - (exp1(k1 * z) - exp1(k2 * z)) / L


def kepler_inv(Mv):
    """theta in [0, pi] with theta - sin theta = Mv (Kepler's equation, eccentricity 1)."""
    return brentq(lambda th: th - np.sin(th) - Mv, 0, np.pi, xtol=1e-15)


class Check:
    def __init__(self, name):
        self.name, self.n, self.fail = name, 0, 0

    def __call__(self, label, ok, detail=""):
        self.n += 1
        self.fail += (not ok)
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))

    def done(self):
        print(f"{self.name}: {self.n - self.fail}/{self.n} checks pass")
        return self.fail
