"""Pillar D, result D3 (curvature spectrum: closed-form mixture kernel, peak law, width law).
Run from theory/:  python3 pillars/D/checks/d3_spectrum.py
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from dlib import (e_cos, E_cos, K_cos, t0, ustar, phi_powerlaw, chi_powerlaw, tailmass_loguniform, kepler_inv,
                  crit_floor, kernel, m, EULER, Check, th_minus_sin)

C = Check("D3")
SPECTRA = [(12., 257., 1.), (50., 146., 1.), (1., 1000., 1.), (12., 257., 0.), (5., 500., 1.5), (20., 300., -1.)]


def Lam(u):
    """Lambda(u) = (1/e)'(u) E(u), cosine without floor; theta = pi (1-u)."""
    th = np.pi * (1 - np.asarray(u, float))
    return np.sin(th) * th_minus_sin(th) / (2 * np.sin(th / 2) ** 2) ** 2


def mix_K(u, k1, k2, alpha, eps=0.0):
    return e_cos(u, eps) * phi_powerlaw(E_cos(u, eps), k1, k2, alpha)


def peak_mix(k1, k2, alpha):
    f = lambda u: chi_powerlaw(E_cos(u), k1, k2, alpha) - Lam(u)
    return brentq(f, 1e-9, 1 - 1e-9, xtol=1e-14)


print("D3(a): closed-form mixture kernel e(u) phi(E(u)) vs quadrature over kappa")
err = 0
for k1, k2, al in SPECTRA:
    norm = quad(lambda k: k ** -al, k1, k2)[0]
    for eps in (0.0, .01):
        for u in (.1, .5, .8, .95, .999):
            q = quad(lambda k: K_cos(u, k, eps) * k ** -al, k1, k2, epsabs=0, epsrel=1e-11, limit=200)[0] / norm
            err = max(err, abs(q - mix_K(u, k1, k2, al, eps)) / q)
C("mixture closed form (incomplete gamma; log-uniform = alpha 1)", err < 1e-6, f"max rel {err:.1e}")

print("D3(b): (log Kbar)'(u) = (e/E) [chi(E(u)) - Lambda(u)]  and  Lambda = sin th (th - sin th)/(1 - cos th)^2")
err = 0
du = 1e-6
for k1, k2, al in SPECTRA:
    u = np.linspace(.02, .98, 97)
    fd = (np.log(mix_K(u + du, k1, k2, al)) - np.log(mix_K(u - du, k1, k2, al))) / (2 * du)
    an = e_cos(u) / E_cos(u) * (chi_powerlaw(E_cos(u), k1, k2, al) - Lam(u))
    err = max(err, np.max(np.abs(fd - an) / (1 + np.abs(an))))
p_fd = (1 / e_cos(u + du) - 1 / e_cos(u - du)) / (2 * du)
errL = np.max(np.abs(p_fd * E_cos(u) - Lam(u)) / (1 + Lam(u)))
C("log-derivative identity (finite differences)", err < 1e-6, f"max rel {err:.1e}")
C("Lambda closed form", errL < 1e-7, f"max rel {errL:.1e}")

th = np.linspace(1e-2, np.pi, 200001)
Mth = th * (2 + np.cos(th)) - 3 * np.sin(th)
Lu = Lam(1 - th / np.pi)
C("Cusa-type inequality M(th) = th(2+cos th) - 3 sin th > 0 on (0, pi]", np.all(Mth > 0), f"min on [0.01, pi] {Mth.min():.2e}; M ~ th^5/60 below (proof in THM.md)")
C("Lambda strictly increasing in u from 0 to 2/3", np.all(np.diff(Lu[::-1]) > 0) and abs(Lam(1 - 1e-4) - 2 / 3) < 1e-7,
  f"Lambda(1 - 1e-4) = {Lam(1 - 1e-4):.10f}")

print("D3(c): chi strictly increasing in z (sliding truncation), unique root, = argmax of Kbar; single-kappa limit")
fails = 0
for k1, k2, al in SPECTRA:
    z = np.geomspace(1e-6, .5, 4000)
    ch = chi_powerlaw(z, k1, k2, al)
    fails += not np.all(np.diff(ch) > 0)
    up = peak_mix(k1, k2, al)
    uu = np.linspace(0, 1, 2000001)[1:-1]
    ug = uu[np.argmax(mix_K(uu, k1, k2, al))]
    ok = abs(up - ug) < 2e-6
    fails += not ok
    single = [ustar(k) for k in (k1, k2)]
    print(f"  spectrum kappa in [{k1:g},{k2:g}], alpha={al:g}: peak u = {up:.5f} (grid {ug:.5f}); "
          f"single-kappa peaks at the ends: {single[0]:.4f}, {single[1]:.4f}")
for k in (3., 30., 300.):
    up = peak_mix(k * (1 - 1e-7), k * (1 + 1e-7), 1.)
    fails += not abs(up - ustar(k)) < 1e-6
C("chi monotone, root = grid argmax, and kappa1 -> kappa2 limit gives t(1+t^2) = kappa/pi", fails == 0, f"{fails} failures")

fails = 0
print("D3(d): scale-free limit: power law alpha on (0, inf) has chi = 2 - alpha (const): peak iff Lambda = 2 - alpha")
print("  Lambda < 2/3 everywhere, so for alpha <= 4/3 there is no interior peak in the scale-free limit: the cutoffs set it.")
for al in (1., 1.2, 1.5, 1.8):
    u_sf = brentq(lambda u: Lam(u) - (2 - al), 1e-9, 1 - 1e-9) if 2 - al < 2 / 3 else None
    ups = [peak_mix(10. ** -c, 10. ** (c + 2), al) for c in (6, 10, 14)]
    print(f"  alpha={al}: peak with cutoffs [1e-c, 1e(c+2)], c = 6, 10, 14: u = {np.round(ups, 5)}; scale-free prediction "
          f"{'none (pushed to the upper cutoff)' if u_sf is None else f'{u_sf:.5f}'}")
    if u_sf is not None:
        d = np.abs(np.array(ups) - u_sf)
        fails += not (d[2] < d[0] and d[2] < 3e-3)
    else:
        fails += not (ups[2] > ups[0] > .99)
C("scale-free predictions (alpha in (4/3,2): converges to the root; alpha <= 4/3: peak moves to u -> 1)", fails == 0)

print("D3(e): width law. Mass of Kbar on [u, 1] = int (1 - e^{-kappa E(u)}) dmu; Z = E(U) is X/kappa, X ~ Exp(1),")
print("       conditioned on X/kappa <= E(0); log Z = log X - log kappa: Var(log Z) = pi^2/6 + Var(log kappa) untruncated")
fails = 0
for k1, k2 in ((12., 257.), (50., 146.), (1., 1000.), (86., 86. * (1 + 1e-9))):
    L = np.log(k2 / k1)
    tot = tailmass_loguniform(.5, k1, k2)
    # density of v = log z: d/dv P(Z <= e^v) = z * phi(z) (log-uniform), on z in (0, 1/2]
    dens = lambda v: np.exp(v) * phi_powerlaw(np.exp(v), k1, k2, 1.) / tot
    lo = np.log(1e-9 / k2)
    m0 = quad(dens, lo, np.log(.5), limit=400, epsabs=1e-13)[0]
    m1 = quad(lambda v: v * dens(v), lo, np.log(.5), limit=400, epsabs=1e-13)[0]
    m2_ = quad(lambda v: v * v * dens(v), lo, np.log(.5), limit=400, epsabs=1e-13)[0]
    var = m2_ - m1 ** 2
    var_th = np.pi ** 2 / 6 + L ** 2 / 12
    mean_th = -EULER - .5 * np.log(k1 * k2)
    trunc = 1 - tot  # mass lost to truncation (relative scale)
    ok = abs(m0 - 1) < 1e-6 and abs(var - var_th) < 50 * max(trunc, 1e-12) * (1 + var_th) + 1e-5
    fails += not ok
    # quantiles in u via Kepler inversion, and check against the u-CDF of Kbar on a grid
    qs = {}
    for q in (.25, .5, .75):
        z = brentq(lambda z: tailmass_loguniform(z, k1, k2) / tot - q, 1e-14, .5)
        qs[q] = 1 - kepler_inv(2 * np.pi * z) / np.pi
    uu = np.linspace(0, 1, 400001)
    Kq = mix_K(uu[1:-1], k1, k2, 1.) if k2 > k1 * 1.0001 else K_cos(uu[1:-1], k1)
    Kq = np.concatenate([[Kq[0]], Kq, [Kq[-1]]])
    cdf_from_end = np.concatenate([[0], np.cumsum(((Kq[1:] + Kq[:-1]) / 2 * np.diff(uu))[::-1])])[::-1]
    cdf_from_end /= cdf_from_end[0]
    for q, uq in qs.items():
        ug = np.interp(-q, -cdf_from_end, uu)
        if not abs(ug - uq) < 2e-4:
            fails += 1
            print("    quartile mismatch", q, ug, uq)
    if not ok:
        print("    moment mismatch", m0, var, var_th)
    sd_th = np.sqrt(var_th) / 3
    print(f"  log-uniform [{k1:g},{k2:.4g}]: Var(log Z) = {var:.4f} vs pi^2/6 + L^2/12 = {var_th:.4f} (truncated mass {trunc:.1e}); "
          f"E log Z = {m1:.4f} vs -gamma - mean log kappa = {mean_th:.4f}")
    print(f"     u-quartiles of mass from the end (75%, 50%, 25% of mass after u) {qs[.75]:.4f} {qs[.5]:.4f} {qs[.25]:.4f}; IQR = {qs[.25] - qs[.75]:.4f}; "
          f"cube-root approx sd(log(1-u)) ~ sqrt(Var)/3 = {sd_th:.3f}")
C("width law: moments of log Z, and Kepler-inverted quartiles match the kernel's u-CDF", fails == 0, f"{fails} failures")

print("D3(f): with the MNIST floor (eps = 0.01) the mixture has the same two-crossing structure; main peak and trough")
for k1, k2, al in ((12., 257., 1.), (50., 146., 1.)):
    uu = np.linspace(.3, 1, 700001)
    dl = np.gradient(np.log(mix_K(uu, k1, k2, al, .01)), uu)
    ch = np.where(np.diff(np.sign(dl)) != 0)[0]
    print(f"  [{k1:g},{k2:g}] eps=.01: critical points u = {np.round(uu[ch], 4)}; Kbar(1)/Kbar(main peak) = "
          f"{mix_K(1 - 1e-12, k1, k2, al, .01) / mix_K(uu[ch[0]], k1, k2, al, .01):.3f}")

print("D3(g): discrete heavy-ball mixture (MNIST R=1200, eps=.01, beta=.9) vs continuum closed form (12 windows)")
fails = 0
R = 1200
eta = m.cosine(R, 1.0, .01)
edges = np.linspace(0, 1, 13)
for k1, k2 in ((12., 257.), (50., 146.)):
    ks = np.geomspace(k1, k2, 301)
    wts = np.ones_like(ks) / len(ks)  # log-uniform on a log grid
    Gm9 = sum(w * kernel(eta, k, .9)[0] for k, w in zip(ks, wts))
    Gm0 = sum(w * kernel(eta, k, 0.)[0] for k, w in zip(ks, wts))
    from scipy.special import exp1
    L = np.log(k2 / k1)
    cum = lambda z: np.array([(L - exp1(k1 * x) + exp1(k2 * x)) / L if x > 0 else 0.0 for x in z])  # int (1-e^{-kz}) dmu
    Mc = -np.diff(cum(E_cos(edges, .01)))
    w9, w0 = m.windows(Gm9, 12), m.windows(Gm0, 12)
    print(f"  [{k1:g},{k2:g}] continuum: {np.round(Mc / Mc.max(), 3)}")
    print(f"  {'':>11s} beta=0  : {np.round(w0 / w0.max(), 3)}")
    print(f"  {'':>11s} beta=.9 : {np.round(w9 / w9.max(), 3)}")
    fails += not (np.argmax(Mc) == np.argmax(w0))
C("continuum and discrete beta=0 mixtures have the same peak window", fails == 0)
raise SystemExit(C.done())
