"""Spread-curvature check: does a spectrum of curvatures, calibrated ONLY on the MNIST response
curve (base 0.3, 2%, 12 windows), fix the single-kappa misses on the span/centre arms?

Run from theory/: python3 checks/spread_check.py
Reads only records/results.tsv (response_curve/main windows for calibration; span post hoc rows
for the out-of-sample test). Model M, beta = 0.9, MNIST cosine 0.01 -> 1e-4, R = 1200, every
direction starts at the old optimum (y0 = 1, assumption Start), loss summed over the four
boundaries of a five-task stream (w = 1/2, 2/3, 3/4, 4/5), accuracy change = -scale * loss change.
Spectrum: weights c(kappa) proportional to kappa^-alpha on a log grid kappa in [kmin, kmax].
Fitted on the 12 calibration points: alpha, kmin, kmax (grid search) and scale (least squares).

Consistency fix (integration, 2026-11-18) -- alpha convention and the single-kappa number:
* Here the weight of each GRID POINT is kappa^-alpha on the log-spaced grid, so alpha = 0 is uniform
  weight per log-grid point = log-uniform (density kappa^-1 dkappa in kappa). Pillar D
  (pillars/D/THM.md, D3; pillars/D/checks/d5_data.py) states alpha for the density in kappa
  (dmu ~ kappa^-alpha dkappa), where alpha = 1 is log-uniform. So alpha_pillarD = alpha_here + 1;
  "alpha=0.00" printed here and "alpha = 1.00 (log-uniform)" in pillar D are the same fit.
* Single kappa: this script uses the grid point nearest 100 on a 61-point grid (not fitted; only the
  scale is), RMSE 0.074 pp. Pillar D (d5_data.py) uses a 121-point grid and fits kappa over it,
  giving kappa = 69.8, RMSE 0.067 pp. The difference (100 vs 69.8) is due to grid and fit
  differences, not to a different model; the spread fit's RMSE here is 0.051 pp (pillar D: 0.051).
"""
import csv, os, sys, itertools
from fractions import Fraction
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "schedulers"))
import numpy as np
import model as m
import ramp as rs

R = 1200
eta = m.cosine(R)
WS = (1 / 2, 2 / 3, 3 / 4, 4 / 5)
TSV = os.path.join(os.path.dirname(__file__), "..", "..", "records", "results.tsv")
rows = list(csv.DictReader(open(TSV), delimiter="\t"))

KGRID = np.geomspace(.3, 3000, 61)
H = m.kappa_to_h(KGRID, .01, R)
GM = np.array([m.G(eta, h) for h in H])                       # (K, R)
FREE = np.array([m.free_response(eta, h, 1.0) for h in H])    # y_R at lam = 0, y0 = 1


def loss(lam, c):
    y = FREE + GM @ lam
    return sum(.5 * np.sum(c * (y - w) ** 2) for w in WS)


def weights(alpha, kmin, kmax):
    c = KGRID ** (-alpha) * ((KGRID >= kmin) & (KGRID <= kmax))
    return c / c.sum()


# ---------------- calibration data ----------------
def window_rows(mem):
    out = []
    for k in range(1, 13):
        r = [x for x in rows if x["experiment"] == "response_curve/main" and x["arm"] == f"window_{k:02d}"
             and x["memory"] == mem and x["metric"] == "average" and x["paired_delta"] != ""][0]
        out.append(float(r["value"]))
    return np.array(out)


cal2, cal10 = window_rows("0.02"), window_rows("0.1")
base = np.full(R, .3)
WIN = [m.window(R, 12, k, base) for k in range(12)]


def window_dF(c):
    F0 = loss(base, c)
    return np.array([loss(l, c) - F0 for l in WIN])


def fit_scale(dF, obs):
    x = -dF
    s = (x @ obs) / (x @ x)
    return s, np.sqrt(np.mean((s * x - obs) ** 2))


best = None
for alpha, kmin, kmax in itertools.product(np.linspace(-1, 2, 13), KGRID[:40:3], KGRID[20::3]):
    if kmax <= kmin:
        continue
    c = weights(alpha, kmin, kmax)
    s, rmse = fit_scale(window_dF(c), cal2)
    if s > 0 and (best is None or rmse < best[0]):
        best = (rmse, alpha, kmin, kmax, s)
rmse, alpha, kmin, kmax, scale = best
c = weights(alpha, kmin, kmax)
print(f"Calibration on base-0.3 2% curve (12 points; fitted: alpha, kmin, kmax, scale = 4 constants)")
print(f"  alpha={alpha:.2f} kappa in [{kmin:.1f}, {kmax:.1f}] scale={scale:.3g}  RMSE={rmse:.3f} pp")
pred = -scale * window_dF(c)
print("  obs 2% :", np.round(cal2, 3))
print("  fit    :", np.round(pred, 3))
s10, r10 = fit_scale(window_dF(c), cal10)
print(f"  10% curve with same spectrum (scale refit only): RMSE={r10:.3f} pp")

# single-kappa comparison (kappa = 100, scale fitted)
c1 = (np.abs(KGRID - 100) == np.abs(KGRID - 100).min()).astype(float)
s1, r1 = fit_scale(window_dF(c1), cal2)
print(f"  single kappa~100 (1 shape constant + scale): RMSE={r1:.3f} pp")


# ---------------- out-of-sample: span / centre arms ----------------
def span_ramp(E, a):
    return np.array([float(x) for x in rs.ramp_ratios(Fraction(str(E)), R, Fraction(str(a)))])


def late(E, s):
    split = int(R * s)
    return np.r_[np.zeros(split), np.full(R - split, E / (1 - s))]


def obs(arm_label_parts, mem):
    """paired contrast vs the span-0.6 ramp at same mean, as quoted in T3.md (looked up by row id)."""
    return None


ROW = {  # contrast -> (row 2%, row 10%), ids as quoted in T3.md, values re-read from results.tsv
    ("ramp", .4, .8): ("r_dfcf68b24e901f7b", "r_b597629de956e6bc"),
    ("ramp", .4, 1.): ("r_534b230560c9690b", "r_751f8a4d6042058d"),
    ("ramp", .5, .8): ("r_e83b5edaff3f7708", "r_54c027828757dece"),
    ("ramp", .5, 1.): ("r_8575aa14f419d0f2", "r_56ca466eb973f49c"),
    ("ramp", .6, .8): ("r_338a87b1d7aeb0e5", "r_db63008609f233b0"),
    ("ramp", .6, 1.): ("r_a34b2eba6902ff02", "r_52321e0e42914b39"),
    ("late", .4, .4): ("r_feb05c38959c4516", "r_753b74cfcc92cc53"),
    ("late", .4, .5): ("r_75e2699c1d12b000", "r_8cdfc2acbf7d2811"),
    ("late", .5, .4): ("r_834fad6ca8183a3d", "r_30d3842739ea2e37"),
    ("late", .5, .5): ("r_bb72c2258adf8207", "r_dcd57c05cfd844e2"),
}
byid = {r["row_id"]: r for r in rows}


def val(rid):
    r = byid[rid]
    return float(r["paired_delta"] or r["value"]), float(r["ci_low"]), float(r["ci_high"])


print("\nOut of sample: span/centre contrasts vs span-0.6 ramp at the same mean (accuracy pp)")
print(f"  {'contrast':16s} {'spread pred':>11s} {'single pred':>11s}   obs 2% [CI]            obs 10% [CI]")
tallies = {"spread": [0, 0, 0, 0], "single": [0, 0, 0, 0]}  # agree2, n2, agree10, n10 (CI-resolved)
for (kind, E, p), (r2, r10_) in ROW.items():
    lam = span_ramp(E, p) if kind == "ramp" else late(E, p)
    ref = span_ramp(E, .6)
    ps = -scale * (loss(lam, c) - loss(ref, c))
    p1 = -s1 * (loss(lam, c1) - loss(ref, c1))
    o2, o10 = val(r2), val(r10_)
    print(f"  {kind}_E{E}_{'a' if kind == 'ramp' else 's'}{p:<5g} {ps:+11.3f} {p1:+11.3f}   "
          f"{o2[0]:+.3f} [{o2[1]:+.3f},{o2[2]:+.3f}]   {o10[0]:+.3f} [{o10[1]:+.3f},{o10[2]:+.3f}]")
    for key, pr in (("spread", ps), ("single", p1)):
        for j, o in ((0, o2), (2, o10)):
            if o[1] > 0 or o[2] < 0:  # CI-resolved sign
                tallies[key][j + 1] += 1
                tallies[key][j] += np.sign(pr) == np.sign(o[0])
for key, t in tallies.items():
    print(f"  {key:6s}: sign agreement on CI-resolved contrasts: 2% {t[0]}/{t[1]}, 10% {t[2]}/{t[3]}")
