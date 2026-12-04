"""Pillar F helpers: commuting two-curvature model (M6 under (C)), schedules of the span rows, data loader.

Per direction (normalized, T6 notation): y = (theta - b)_i / Delta_i (0 = new optimum, 1 = old optimum),
h_n = new curvature, h_o = r h_n = old curvature, h_t = lam_t h_o + (1 - lam_t) h_n,
    u_{t+1} = beta u_t + lam_t h_o (y_t - 1) + (1 - lam_t) h_n y_t,     y_{t+1} = y_t - eta_t u_{t+1}.
Newest-task loss of the direction = 1/2 h_n Delta^2 y_R^2; old-task loss = 1/2 h_o Delta^2 (1 - y_R)^2.
r = 1 is model M exactly (checked in f_check.py against model.simulate).
"""
import csv, os, sys
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAMP = os.path.abspath(os.path.join(HERE, "..", "..", ".."))           # theory/
ROOT = os.path.abspath(os.path.join(RAMP, ".."))                         # repo root
sys.path.insert(0, RAMP)
sys.path.insert(0, os.path.join(ROOT, "src", "schedulers"))
import model as m          # noqa: E402
import ramp as rs          # noqa: E402  (src/schedulers/ramp.py: the harness ramp)

R, BETA, HI = 1200, .9, .01
ETA = m.cosine(R)


def kappa_to_h(k):
    return m.kappa_to_h(np.asarray(k, float), HI, R, BETA)


# ------------------------------------------------------------------ schedules (as in checks/spread_check.py)
def span_ramp(E, a):
    return np.array([float(x) for x in rs.ramp_ratios(Fraction(str(E)), R, Fraction(str(a)))])


def late(E, s):
    k = int(R * s)
    return np.r_[np.zeros(k), np.full(R - k, E / (1 - s))]


def two_level(p, q, mean=.5):
    """DIAGNOSIS-span section 5 arms: p for s R updates then q, s = (q - mean)/(q - p), rescaled to the mean."""
    s = (q - mean) / (q - p)
    k = int(round(s * R))
    lam = np.r_[np.full(k, p), np.full(R - k, q)]
    return lam * (mean * R / lam.sum())


ARMS = [("ramp", .4, .8), ("ramp", .4, 1.), ("late", .4, .4), ("late", .4, .5),
        ("ramp", .5, .8), ("ramp", .5, 1.), ("late", .5, .4), ("late", .5, .5),
        ("ramp", .6, .8), ("ramp", .6, 1.)]


def arm_name(kind, E, p):
    return f"{kind}_E{E}_{'a' if kind == 'ramp' else 's'}{p:g}"


def arm_sched(kind, E, p):
    return span_ramp(E, p) if kind == "ramp" else late(E, p)


def windows(base=.3, add=.3, W=12):
    return [m.window(R, W, k, np.full(R, base), add) for k in range(W)]


# ------------------------------------------------------------------ dynamics
def sim(lams, hn, ho, y0=1., u0=0., eta=ETA, beta=BETA, path=False):
    """lams (S, R) or (R,), hn/ho/y0 broadcastable (A,). Returns y_R of shape (S, A)."""
    lams = np.atleast_2d(np.asarray(lams, float))
    hn, ho = np.asarray(hn, float), np.asarray(ho, float)
    S, A = lams.shape[0], np.broadcast(hn, ho).shape[0] if np.ndim(hn) or np.ndim(ho) else 1
    y = np.zeros((S, A)) + y0
    u = np.zeros((S, A)) + u0
    P = [y.copy()] if path else None
    for t in range(lams.shape[1]):
        l = lams[:, t:t + 1]
        u = beta * u + l * ho * (y - 1) + (1 - l) * hn * y
        y = y - eta[t] * u
        if path:
            P.append(y.copy())
    return (y, np.array(P)) if path else y


def sim_gd(lams, hn, ho, y0=1., eta=ETA):
    return sim(lams, hn, ho, y0, 0., eta, 0.)


# ------------------------------------------------------------------ data (records/results.tsv only)
TSV = os.path.join(ROOT, "records", "results.tsv")
_rows = None


def rows():
    global _rows
    if _rows is None:
        _rows = list(csv.DictReader(open(TSV), delimiter="\t"))
    return _rows


def span_row(arm, mem, metric="newest"):
    r = [x for x in rows() if x["experiment"] == "span post hoc replay comparison" and x["phase"] == "eval"
         and x["benchmark"] == "five" and x["arm"] == arm and x["memory"] == mem and x["metric"] == metric]
    assert len(r) == 1, (arm, mem, metric, len(r))
    return float(r[0]["value"]), r[0]["row_id"]


def span_contrast(kind, E, p, mem, metric="newest"):
    """arm minus span-0.6 ramp at the same E (EVAL means); returns value and both row ids."""
    a, ida = span_row(arm_name(kind, E, p), mem, metric)
    b, idb = span_row(f"ramp_E{E}_a0.6", mem, metric)
    return a - b, ida, idb


def window_rows(mem, metric="newest"):
    out = []
    for k in range(1, 13):
        r = [x for x in rows() if x["experiment"] == "response_curve/main" and x["arm"] == f"window_{k:02d}"
             and x["memory"] == mem and x["metric"] == metric and x["paired_delta"] != ""]
        assert len(r) == 1
        r = r[0]
        out.append((float(r["paired_delta"]), float(r["ci_low"]), float(r["ci_high"]), r["row_id"]))
    return out


# Paired SDs of the span newest contrasts, as computed from per-seed records in DIAGNOSIS-span.md
# (diag_data.py section 4): 0.08-0.38 pp, and 0.9-1.8 pp for late_E0.5_s0.5. The rows themselves carry no
# interval, so the tolerance is the 95% t half-width with the LARGEST quoted SD (conservative, df 4):
T975_4 = 2.7764451051977987
TOL_SPAN = T975_4 * .38 / np.sqrt(5)       # 0.472 pp
TOL_LAM1 = T975_4 * 1.8 / np.sqrt(5)       # 2.235 pp (late_E0.5_s0.5)
