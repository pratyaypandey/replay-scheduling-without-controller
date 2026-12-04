"""Pillar D, data comparison (existing rows of records/results.tsv only).
Run from theory/:  python3 pillars/D/checks/d5_data.py

Model (as checks/spread_check.py): model M, beta = 0.9, MNIST cosine 0.01 -> 1e-4, R = 1200, every direction starts
at the old optimum (y0 = 1), loss summed over the four boundaries of a five-task stream (w = 1/2, 2/3, 3/4, 4/5),
accuracy change = -scale * (loss change). Finite +0.3 windows, exact (not linearized).
Calibration: base 0.3, 2% buffer, 12 windows (12 points). Out of sample: base 0.3 10% (12 windows); base 0.1 and
base 0.5 (2%, 6 windows). Spectra: single kappa (1 shape constant), log-uniform [k1, k2] (2), power law (3); + scale.
"""
import csv
import itertools
import os
import numpy as np
from dlib import m, RAMP, Check, phi_powerlaw, chi_powerlaw, E_cos, e_cos, tailmass_loguniform, kepler_inv
from scipy.optimize import brentq

C = Check("D5")
TSV = os.path.join(RAMP, "..", "records", "results.tsv")
rows = list(csv.DictReader(open(TSV), delimiter="\t"))


def curve(exp, prefix, mem, n):
    out = []
    for k in range(1, n + 1):
        r = [x for x in rows if x["experiment"] == exp and x["arm"] == f"{prefix}window_{k:02d}" and x["memory"] == mem
             and x["metric"] == "average" and x["paired_delta"] != ""]
        assert len(r) == 1
        out.append((float(r[0]["value"]), float(r[0]["ci_low"]), float(r[0]["ci_high"]), r[0]["row_id"]))
    return out


CURVES = {
    "cal: b0.3 2% 12w": (curve("response_curve/main", "", "0.02", 12), .3, 12),
    "oos: b0.3 10% 12w": (curve("response_curve/main", "", "0.1", 12), .3, 12),
    "oos: b0.1 2% 6w": (curve("response_curve/followup/part1", "p1_b0.1_", "0.02", 6), .1, 6),
    "oos: b0.5 2% 6w": (curve("response_curve/followup/part1", "p1_b0.5_", "0.02", 6), .5, 6),
}
for k, (c, b, W) in CURVES.items():
    print(f"{k}: " + " ".join(f"{v:+.3f}" for v, *_ in c))
    print("   rows: " + " ".join(r for *_, r in c))

R = 1200
eta = m.cosine(R)
WS = (1 / 2, 2 / 3, 3 / 4, 4 / 5)
KGRID = np.geomspace(.3, 3000, 121)
H = m.kappa_to_h(KGRID, .01, R)
GM = np.array([m.G(eta, h) for h in H])
FREE = np.array([m.free_response(eta, h, 1.0) for h in H])


def dF_windows(cw, base, W):
    """loss change of each +0.3 window for direction weights cw (on KGRID)."""
    lam0 = np.full(R, base)
    def loss(lam):
        y = FREE + GM @ lam
        return sum(.5 * np.sum(cw * (y - w) ** 2) for w in WS)
    F0 = loss(lam0)
    return np.array([loss(m.window(R, W, k, lam0)) - F0 for k in range(W)])


def fit_scale(dF, obs):
    x = -dF
    s = (x @ obs) / (x @ x)
    return s, np.sqrt(np.mean((s * x - obs) ** 2))


def w_single(i):
    c = np.zeros(len(KGRID)); c[i] = 1; return c


def w_pl(alpha, i1, i2):
    """density kappa^{-alpha} d kappa on [KGRID[i1], KGRID[i2]] (as in D3): on the log grid the weight of a point
    is proportional to kappa * kappa^{-alpha}; alpha = 1 is log-uniform."""
    c = KGRID ** (1 - alpha) * ((np.arange(len(KGRID)) >= i1) & (np.arange(len(KGRID)) <= i2))
    return c / c.sum()


obs_cal = np.array([v for v, *_ in CURVES["cal: b0.3 2% 12w"][0]])
models = {}
best = None
for i in range(len(KGRID)):
    s, r = fit_scale(dF_windows(w_single(i), .3, 12), obs_cal)
    if s > 0 and (best is None or r < best[0]):
        best = (r, i, s)
models["single kappa"] = (w_single(best[1]), best[2], best[0], f"kappa={KGRID[best[1]]:.1f}", 2)
best = None
for i1, i2 in itertools.combinations(range(0, 121, 2), 2):
    s, r = fit_scale(dF_windows(w_pl(1., i1, i2), .3, 12), obs_cal)
    if s > 0 and (best is None or r < best[0]):
        best = (r, i1, i2, s)
models["log-uniform"] = (w_pl(1., best[1], best[2]), best[3], best[0], f"kappa in [{KGRID[best[1]]:.1f}, {KGRID[best[2]]:.1f}]", 3)
LU = (KGRID[best[1]], KGRID[best[2]])
best = None
for al, i1, i2 in itertools.product(np.linspace(0, 3, 13), range(0, 121, 4), range(0, 121, 4)):
    if i2 <= i1:
        continue
    s, r = fit_scale(dF_windows(w_pl(al, i1, i2), .3, 12), obs_cal)
    if s > 0 and (best is None or r < best[0]):
        best = (r, al, i1, i2, s)
models["power law"] = (w_pl(best[1], best[2], best[3]), best[4], best[0],
                       f"alpha={best[1]:.2f}, kappa in [{KGRID[best[2]]:.1f}, {KGRID[best[3]]:.1f}]", 4)

print("\nCalibration on the 2% base-0.3 curve (12 points). Fitted constants listed per model.")
for name, (cw, s, r, desc, npar) in models.items():
    pred = -s * dF_windows(cw, .3, 12)
    print(f"  {name:13s} ({npar} constants: {desc}, scale={s:.3g}): RMSE {r:.3f} pp; peak window {np.argmax(pred) + 1}")
    print(f"     fit: {np.round(pred, 3)}")

print("\nOut of sample (nothing refitted unless stated). RMSE in pp; peak window model/measured")
res = {}
for name, (cw, s, r, desc, npar) in models.items():
    for key in ("oos: b0.3 10% 12w", "oos: b0.1 2% 6w", "oos: b0.5 2% 6w"):
        c, base, W = CURVES[key]
        obs = np.array([v for v, *_ in c])
        dF = dF_windows(cw, base, W)
        pred = -s * dF
        r0 = np.sqrt(np.mean((pred - obs) ** 2))
        s1, r1 = fit_scale(dF, obs)
        res[(name, key)] = (r0, r1, np.argmax(pred) + 1, np.argmax(obs) + 1)
        print(f"  {name:13s} {key:18s}: no refit RMSE {r0:.3f}; scale refit (+1 constant) RMSE {r1:.3f} "
              f"(scale {s1:.3g}); peak {np.argmax(pred) + 1}/{np.argmax(obs) + 1}; pred {np.round(pred, 3)}")
for key in ("oos: b0.3 10% 12w", "oos: b0.1 2% 6w", "oos: b0.5 2% 6w"):
    c = CURVES[key][0]
    print(f"  measured {key}: {np.round([v for v, *_ in c], 3)}; mean half-CI width "
          f"{np.mean([(hi - lo) / 2 for v, lo, hi, _ in c]):.3f} pp")

print("\nResolution (repair after review): which measured values and differences the CIs resolve")
c = CURVES["oos: b0.1 2% 6w"][0]
for k, (v, lo, hi, rid) in enumerate(c[:3], 1):
    print(f"  base 0.1 window {k}: {v:+.3f} CI [{lo:+.3f}, {hi:+.3f}] ({rid}): {'resolved > 0' if lo > 0 else 'CI spans 0'}")
C("base-0.1 window 1 is NOT CI-resolved; windows 2 and 3 are", c[0][1] <= 0 and c[1][1] > 0 and c[2][1] > 0)
for key in CURVES:
    cc, _, W = CURVES[key]
    j = int(np.argmax([v for v, *_ in cc]))
    nb = [i for i in (j - 1, j + 1) if 0 <= i < W]
    ov = [i + 1 for i in nb if cc[i][2] >= cc[j][1]]
    print(f"  {key}: point-estimate peak window {j + 1} CI [{cc[j][1]:+.3f}, {cc[j][2]:+.3f}]; "
          f"CI overlaps neighbour window(s) {ov if ov else 'none'}")
for key in CURVES:
    cc = CURVES[key][0]
    hci = np.mean([(hi - lo) / 2 for v, lo, hi, _ in cc])
    r_sk = models["single kappa"][2] if key.startswith("cal") else res[("single kappa", key)][0]
    r_lu = models["log-uniform"][2] if key.startswith("cal") else res[("log-uniform", key)][0]
    print(f"  {key}: RMSE single kappa {r_sk:.3f} vs log-uniform {r_lu:.3f}; mean half-CI {hci:.3f} -> "
          f"{'difference below the CI scale' if abs(r_sk - r_lu) < hci else 'difference at CI scale'}")
print("  residual-constancy factor (Spec): relative perturbation of w - y_R at kappa = 12 is 0.7 e^-6/(w - 0.3) = "
      + ", ".join(f"{.7 * np.exp(-6) / (w - .3):.4f} (w={w:.3g})" for w in WS))

print("\nClosed-form (continuum, beta = 0 effective lr, D1/D3) summary for the fitted log-uniform spectrum, eps = 0.01,")
print("with the D2 momentum lag 9/R:")
k1, k2 = LU
from scipy.special import exp1
L = np.log(k2 / k1)
cum = lambda z: np.array([(L - exp1(k1 * x) + exp1(k2 * x)) / L if x > 0 else 0.0 for x in z])
for W in (12, 6):
    edges = np.clip(np.linspace(0, 1, W + 1) + 9 / R, 0, 1)  # lag: discrete window [a, b) ~ continuum [a + 9/R, b + 9/R)
    Mc = -np.diff(cum(E_cos(edges, .01)))
    exact = -dF_windows(models["log-uniform"][0], .3, W)
    print(f"  {W} windows, closed-form linear response (normalized): {np.round(Mc / Mc.max(), 3)}")
    print(f"  {W} windows, exact discrete model, base 0.3 (normalized): {np.round(exact / exact.max(), 3)}")
uu = np.linspace(.3, 1, 700001)
Kb = e_cos(uu, .01) * phi_powerlaw(E_cos(uu, .01), k1, k2, 1.)
dl = np.diff(np.log(Kb))
ip = np.argmax(dl < 0)
tot = tailmass_loguniform(E_cos(0, .01), k1, k2)
print(f"  main peak u = {uu[ip]:.4f} -> with lag {uu[ip] - 9 / R:.4f} (window {int((uu[ip] - 9 / R) * 12) + 1} of 12, "
      f"window {int((uu[ip] - 9 / R) * 6) + 1} of 6)")
print(f"  Var(log Z) = pi^2/6 + L^2/12 = {np.pi ** 2 / 6 + np.log(k2 / k1) ** 2 / 12:.3f} (single kappa: {np.pi ** 2 / 6:.3f})")

C("log-uniform (3 constants) fits the calibration curve better than single kappa (2)",
  models["log-uniform"][2] < models["single kappa"][2])
raise SystemExit(C.done())
