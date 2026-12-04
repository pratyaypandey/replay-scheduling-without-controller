"""Pillar F, data side: which quadratic model classes can reproduce the newest-task contrasts at all?

Run from theory/: python3 pillars/F/checks/f_lp.py      (about 1 min)

A model class = a dictionary of independent directions ("atoms"), each the commuting two-curvature model of
f_lib.sim with parameters (kappa_n, r = h_o/h_n, y0). Any nonnegative combination of atoms is a model of
the class (a quadratic with commuting Hessians, any spectrum, any gap profile, any accuracy-per-loss scale);
the newest change predicted for schedule lam vs reference lam' is   -sum_j c_j (y_Rj(lam)^2 - y_Rj(lam')^2),
c_j >= 0 (c_j absorbs 1/2 h_n Delta_j^2 and the pp-per-loss slope).  So "some model in the class fits the
data within tolerance" is a linear feasibility problem in c. We solve
    t* = min t   s.t.  |A c - obs| <= t tol  (elementwise),  c >= 0
with HiGHS. t* <= 1: the class fits every point inside its tolerance. t* > 1: NO member of the class fits;
the dual solution is a certificate (checked below: the dual bound equals t* to solver precision).
Data: records/results.tsv only (row ids printed). Tolerances: response-curve windows = recorded 95% half-CI;
span contrasts = 95% t half-width with the largest paired SD quoted in DIAGNOSIS-span.md (0.38 pp -> 0.47 pp;
1.8 pp -> 2.24 pp for late_E0.5_s0.5); this is generous to every class.
"""
import numpy as np
from scipy.optimize import linprog
import f_lib as F

KAP = np.geomspace(.1, 2e4, 81)
SCHED = {}
for a in F.ARMS:
    SCHED[F.arm_name(*a)] = F.arm_sched(*a)
for E in (.4, .5, .6):
    SCHED[f"ref{E}"] = F.span_ramp(E, .6)
WIN = F.windows()
for k, l in enumerate(WIN):
    SCHED[f"win{k+1:02d}"] = l
SCHED["base"] = np.full(F.R, .3)
for p, q in [(0., .65), (0., .8), (.2, .65), (.2, .8)]:
    SCHED[f"P{int(round(p*10))}Q{int(round(q*100))}"] = F.two_level(p, q)
SCHED["ramp28"] = F.m.ramp(F.R, .2, .8)
SCHED["T0Q80"] = np.r_[np.zeros(F.R // 2), np.full(F.R // 2, .8)]
SCHED["T2Q80"] = np.r_[np.full(F.R // 2, .2), np.full(F.R // 2, .8)]
NAMES = list(SCHED)
LAM = np.array([SCHED[n] for n in NAMES])


def atoms(rs, y0s, kap=KAP):
    K, Rr, Y = np.meshgrid(kap, rs, y0s, indexing="ij")
    K, Rr, Y = K.ravel(), Rr.ravel(), Y.ravel()
    ok = np.maximum(K, K * Rr) <= 3e4            # heavy-ball stability margin (eta_0 h <= 2.5)
    return K[ok], Rr[ok], Y[ok]


def responses(K, Rr, Y):
    hn = F.kappa_to_h(K)
    yR = F.sim(LAM, hn, Rr * hn, Y)
    return {n: yR[i] for i, n in enumerate(NAMES)}


def design(Ysq, mems):
    rows, obs, tol, ids = [], [], [], []
    for mem, wm in mems:
        for a in F.ARMS:
            n = F.arm_name(*a)
            o, ida, idb = F.span_contrast(*a, mem)
            rows.append(-(Ysq[n] - Ysq[f"ref{a[1]}"]))
            obs.append(o)
            tol.append(F.TOL_LAM1 if n == "late_E0.5_s0.5" else F.TOL_SPAN)
            ids.append(f"{n}@{mem}: {ida} - {idb}")
        for k, (v, lo, hi, rid) in enumerate(F.window_rows(wm)):
            rows.append(-(Ysq[f"win{k+1:02d}"] - Ysq["base"]))
            obs.append(v)
            tol.append((hi - lo) / 2)
            ids.append(f"window_{k+1:02d}@{wm}: {rid}")
    return np.array(rows), np.array(obs), np.array(tol), ids


def solve(A, o, tol):
    n = A.shape[1]
    # variables (c_1..c_n, t); minimize t
    cvec = np.r_[np.zeros(n), 1.]
    Aub = np.block([[A, -tol[:, None]], [-A, -tol[:, None]]])
    bub = np.r_[o, -o]
    res = linprog(cvec, A_ub=Aub, b_ub=bub, bounds=[(0, None)] * (n + 1), method="highs")
    assert res.status == 0, res.message
    c = res.x[:n]
    # dual certificate: y >= 0 (2N multipliers) with A^T(y1 - y2) <= 0, sum tol (y1 + y2) = 1, bound = o.(y1 - y2)
    y = -res.ineqlin.marginals               # HiGHS marginals of <= rows are <= 0
    N = len(o)
    return res.x[n], c, y[:N], y[N:]


def certificate(A, o, tol, y1, y2):
    """Weak duality, checked independently of the solver. For y1, y2 >= 0 and w = y1 - y2, every c >= 0 and every t
    with |A c - o| <= t tol satisfy  t tol.(y1 + y2) >= w.(A c - o) >= -w.o  PROVIDED A^T w >= 0.
    Returns the bound -w.o / tol.(y1+y2) and min(A^T w) (must be >= 0 up to roundoff for the bound to hold)."""
    w = y1 - y2
    s = tol @ (y1 + y2)
    return -(w @ o) / s, (A.T @ w).min() / max(np.abs(A).max() * np.abs(w).sum(), 1e-300)


def report(label, rs, y0s, mems, show=False):
    K, Rr, Y = atoms(rs, y0s)
    resp = responses(K, Rr, Y)
    Ysq = {n: v ** 2 for n, v in resp.items()}
    A, o, tol, ids = design(Ysq, mems)
    t, c, y1, y2 = solve(A, o, tol)
    lb, slack = certificate(A, o, tol, y1, y2)
    pred = A @ c
    worst = np.argsort(-np.abs(pred - o) / tol)[:4]
    print(f"  {label:44s} atoms {len(K):5d}  t* = {t:7.3f}   dual bound {lb:7.3f} (rel. min A^T w {slack:+.1e})  "
          f"support {np.sum(c > 1e-9 * max(c.max(), 1e-300))}")
    if show:
        sup = np.where(c > 1e-6 * c.max())[0]
        for j in sup:
            print(f"      atom kappa_n={K[j]:9.2f} r={Rr[j]:6.3g} y0={Y[j]:5.2f}  c={c[j]:.4g}")
        for i in range(len(o)):
            print(f"      {ids[i]:62s} obs {o[i]:+7.2f}  pred {pred[i]:+7.2f}  tol {tol[i]:.2f}")
    else:
        print("      worst points: " + "; ".join(f"{ids[i].split(':')[0]} obs {o[i]:+.2f} pred {pred[i]:+.2f}" for i in worst))
    return dict(K=K, Rr=Rr, Y=Y, c=c, t=t, resp=resp, A=A, o=o, tol=tol, ids=ids)


def pred_range(res, fvec, tmax=1.):
    """min / max of the linear prediction f.c over all c >= 0 with |A c - o| <= tmax tol (the class members that fit)."""
    A, o, tol = res["A"], res["o"], res["tol"]
    Aub, bub = np.r_[A, -A], np.r_[o + tmax * tol, -o + tmax * tol]
    out = []
    for sgn in (1, -1):
        r = linprog(sgn * fvec, A_ub=Aub, b_ub=bub, bounds=[(0, None)] * A.shape[1], method="highs")
        out.append(sgn * r.fun if r.status == 0 else (-np.inf if sgn == 1 else np.inf) if r.status == 3 else np.nan)
    return out


B2, B10, BJ = [("2%", "0.02")], [("10%", "0.1")], [("2%", "0.02"), ("10%", "0.1")]
RS_ALL = [0., .02, .05, .1, .15, .2, .3, .5, .7, 1., 1.5, 2., 5., 10., 30., 100.]
RS_LO = [r for r in RS_ALL if r <= 1]
RS_HI = [r for r in RS_ALL if r >= 1]
Y0S = [-.5, 0., .25, .5, .75, 1., 1.25, 1.5]
Y01 = [0., .25, .5, .75, 1.]

if __name__ == "__main__":
    print("1. Feasibility t* (<= 1: some member fits every point of the data set inside tolerance; > 1: none does)")
    for lab, mems in (("2%", B2), ("10%", B10), ("joint 2%+10%", BJ)):
        print(f" data: {lab}")
        report("M: shared H (r=1), y0=1 [Start]", [1.], [1.], mems)
        report("M + start y0 in [0, 1]", [1.], Y01, mems)
        report("M + any start y0 in [-0.5, 1.5]", [1.], Y0S, mems)
        report("M6: r >= 1 (old curvature >= new), y0=1", RS_HI, [1.], mems)
        report("M6: r >= 1, y0 in [0, 1]", RS_HI, Y01, mems)
        report("M6: r >= 1, any y0", RS_HI, Y0S, mems)
        report("M6: 0 < r <= 1 (no flat directions), y0=1", [r for r in RS_LO if r > 0], [1.], mems)
        report("M6: r <= 1, y0=1", RS_LO, [1.], mems)
        report("M6: r <= 1, y0 in [0, 1]", RS_LO, Y01, mems)
        report("M6: all r in [0, 100], y0=1", RS_ALL, [1.], mems)
        report("M6: all r, any y0", RS_ALL, Y0S, mems)

    K, Rr, Y = atoms([1.], [1.])
    A, o, tol, ids = design({n: v ** 2 for n, v in responses(K, Rr, Y).items()}, BJ)
    N = len(o) // 2
    fl = np.abs(o[:N] - o[N:]) / (tol[:N] + tol[N:])
    print(f"  joint floor (any model predicts the same value at both buffers): t* >= max |o2 - o10|/(tol2 + tol10) = {fl.max():.3f} "
          f"({ids[int(np.argmax(fl))].split('@')[0]})")
    print("\n2. Robustness of the exclusion of M (joint data)")
    D = ("late_E0.5_s0.5",)
    for lab, rs, ys in (("M y0=1", [1.], [1.]), ("M y0 in [0,1]", [1.], Y01), ("M any y0", [1.], Y0S), ("r>=1 y0 in [0,1]", RS_HI, Y01),
                        ("r>=1 any y0", RS_HI, Y0S), ("r<=1 y0=1", RS_LO, [1.])):
        K, Rr, Y = atoms(rs, ys)
        Ysq = {n: v ** 2 for n, v in responses(K, Rr, Y).items()}
        A, o, tol, ids = design(Ysq, BJ)
        keep = np.array([not i.startswith(D) for i in ids])
        t1 = solve(A[keep], o[keep], tol[keep])[0]
        keep2 = np.array([i.startswith(("late", "ramp")) for i in ids])
        t2 = solve(A[keep2], o[keep2], tol[keep2])[0]
        keep3 = np.array([i.startswith(("late",)) or i.startswith("window") for i in ids])
        t3 = solve(A[keep3], o[keep3], tol[keep3])[0]
        print(f"  {lab:16s} without the lam=1 arm: t* {t1:.3f} | span arms only (no windows): {t2:.3f} | late arms + windows (no ramps): {t3:.3f}")
    # grid refinement
    for nk in (41, 161):
        kap = np.geomspace(.1, 2e4, nk)
        for lab, rs, ys in (("M y0=1", [1.], [1.]), ("r>=1 any y0", RS_HI, Y0S), ("r<=1 y0=1", RS_LO, [1.])):
            K, Rr, Y = atoms(rs, ys, kap)
            Ysq = {n: v ** 2 for n, v in responses(K, Rr, Y).items()}
            A, o, tol, ids = design(Ysq, BJ)
            print(f"  kappa grid {nk:3d} points, {lab:12s}: t* = {solve(A, o, tol)[0]:.3f}")
    # finer r grid between 1 and 1.5 and below 1: where does feasibility begin?
    print("  smallest-r atom needed: class {M atoms} + {one extra r0 at all kappa}, y0 = 1, joint data")
    for r0 in (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.2, 2.):
        K, Rr, Y = atoms([1., r0], [1.])
        Ysq = {n: v ** 2 for n, v in responses(K, Rr, Y).items()}
        A, o, tol, ids = design(Ysq, BJ)
        print(f"    r0 = {r0:4.2f}: t* = {solve(A, o, tol)[0]:.3f}")

    print("\n3a. Which atoms are NECESSARY? Class 'r <= 1, y0 = 1', per buffer: drop a band of atoms and re-solve")
    K, Rr, Y = atoms(RS_LO, [1.])
    Ysq = {n: v ** 2 for n, v in responses(K, Rr, Y).items()}
    for mem in (B2, B10):
        A, o, tol, ids = design(Ysq, mem)
        t, c, _, _ = solve(A, o, tol)
        sup = np.where(c > 1e-6 * c.max())[0]
        print(f"   {mem[0][0]:>3s}: t* {t:.3f}, best-member support (kappa_n, r): " + ", ".join(f"({K[j]:.0f}, {Rr[j]:g})" for j in sup))
        for lab, mask in (("drop r in [0.1, 0.5]", (Rr >= .1) & (Rr <= .5)), ("drop 0<r<1 at kappa_n in [30, 150]", (Rr > 0) & (Rr < 1) & (K >= 30) & (K <= 150)),
                          ("drop 0<r<1 at kappa_n >= 30", (Rr > 0) & (Rr < 1) & (K >= 30)), ("drop all 0<r<1", (Rr > 0) & (Rr < 1)), ("drop r = 0", Rr == 0)):
            print(f"        {lab:36s} t* = {solve(A[:, ~mask], o, tol)[0]:.3f}")
    print("\n3. Best member of 'M6: 0 < r <= 1, y0 = 1', joint data (support and every point)")
    best = report("M6 0<r<=1 joint", [r for r in RS_LO if r > 0], [1.], BJ, show=True)

    print("\n4. Predictions for DIAGNOSIS-span proposal A arms (mean 0.5, vs ramp 0.2->0.8) and a fixed-tail pair, newest pp.")
    print("   Feasible class (t* <= 1 on that buffer): [min, max] over ALL members with every point inside tolerance.")
    print("   Infeasible class: its best member (t = t*) only. Transfer five-domain -> Rot-5 is an ASSUMPTION.")
    print("   T0Q80 / T2Q80: prefix 0 or 0.2 for 600 updates, then 0.8 for 600 (identical tails; means 0.4 / 0.5).")
    CON = [("P0Q65", "ramp28"), ("P0Q80", "ramp28"), ("P2Q65", "ramp28"), ("P2Q80", "ramp28"),
           ("P0Q80", "P2Q80"), ("P0Q65", "P2Q65"), ("P2Q80", "P2Q65"), ("T0Q80", "T2Q80")]
    for lab, rs, ys in (("M, y0 in [0,1]", [1.], Y01), ("M6 r>=1, y0 in [0,1]", RS_HI, Y01),
                        ("M6 r<=1, y0=1", RS_LO, [1.]), ("M6 r<=1, y0 in [0,1]", RS_LO, Y01)):
        K, Rr, Y = atoms(rs, ys)
        Ysq = {n: v ** 2 for n, v in responses(K, Rr, Y).items()}
        for mem in (B2, B10):
            A, o, tol, ids = design(Ysq, mem)
            t, c, _, _ = solve(A, o, tol)
            res = dict(A=A, o=o, tol=tol)
            cells = []
            for a, b in CON:
                f = -(Ysq[a] - Ysq[b])
                if t <= 1:
                    lo, hi = pred_range(res, f)
                    cells.append(f"{a}-{b} [{lo:+.2f},{hi:+.2f}]")
                else:
                    cells.append(f"{a}-{b} {f @ c:+.2f}")
            print(f"   {lab:20s} {mem[0][0]:>3s} (t*={t:.2f}) " + " | ".join(cells))

    print("\n5. Candidate (3), momentum transient: the best member of 'M6 r<=1, y0=1' (2%) rerun with beta = 0 at the")
    print("   effective lr eta/(1-beta) (same atoms, same c). The difference is everything momentum adds, onset transient included.")
    K, Rr, Y = atoms(RS_LO, [1.])
    Ysq = {n: v ** 2 for n, v in responses(K, Rr, Y).items()}
    A, o, tol, ids = design(Ysq, B2)
    t, c, _, _ = solve(A, o, tol)
    sup = c > 0
    hn = F.kappa_to_h(K[sup])
    yb = F.sim(LAM, hn, Rr[sup] * hn, Y[sup], 0., F.ETA / (1 - F.BETA), 0.)
    Ysq0 = {n: yb[i] ** 2 for i, n in enumerate(NAMES)}
    for a in F.ARMS:
        n = F.arm_name(*a)
        hb = -(Ysq[n][sup] - Ysq[f"ref{a[1]}"][sup]) @ c[sup]
        gd = -(Ysq0[n] - Ysq0[f"ref{a[1]}"]) @ c[sup]
        print(f"     {n:16s} heavy ball {hb:+7.2f}   GD at effective lr {gd:+7.2f}")
