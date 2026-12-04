"""Numerical checks for T3 (theory/T3.md).
Run from theory/:   python3 checks/t3_check.py
Prints PASS/FAIL for every exact statement, then the gap tables quoted in T3.md.
Runtime ~10 min (dominated by the QP solves)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from t3_lib import *

rng = np.random.default_rng(3)
ok = True


def report(name, err, tol):
    global ok
    flag = "PASS" if err <= tol else "FAIL"
    ok &= bool(err <= tol)
    print(f"[{flag}] {name}: {err:.3e} (tol {tol:.0e})")


def rand_monotone(R, B):
    """Random non-decreasing schedule in K (sorted uniform, then projected; projection of a
    sorted vector onto K stays sorted because clip(x - nu) is monotone)."""
    x = np.sort(rng.uniform(0, 1, R)) * rng.uniform(.5, 2)
    return proj_K(x, B)


SETTINGS = {"MNIST": (1200, .01), "CIFAR": (500, .1)}

# ------------------------------------------------------------------------------------------
print("== Part 1: exact statements (random instances) ==")
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    B = .5 * R
    ks = np.geomspace(1, 1000, 9)
    P = Problem(eta, ks, rng.uniform(.1, 3, 9), rng.uniform(0, 1.2, 9), .7)
    e_id = e_abel = e_cvx = e_two = 0.0
    viol_abel = viol_cvx = viol_two = viol_tv = -np.inf
    for trial in range(200):
        lam = rand_monotone(R, B) if trial % 2 else proj_K(rng.uniform(0, 1, R), B)
        lam2 = rand_monotone(R, B)
        e1, e2 = P.resid(lam), P.resid(lam2)
        d = P.A @ (lam - lam2)
        # (A1) exact gap identity
        e_id = max(e_id, abs(P.E(lam) - P.E(lam2) - np.sum(P.c * (e2 * d + .5 * d * d))))
        # (B1) Abel identity  <G, p-q> = sum_s (G(s)-G(s+1)) D(s)
        D = np.cumsum(lam - lam2)[:-1]
        abel = (P.A[:, :-1] - P.A[:, 1:]) @ D
        e_abel = max(e_abel, np.max(np.abs(abel - d)))
        rho = np.array([abel_rho(g, lam, lam2) for g in P.A])
        TV = np.abs(np.diff(P.A, axis=1)).sum(1)
        viol_abel = max(viol_abel, np.max(np.abs(d) - rho))
        viol_tv = max(viol_tv, np.max(rho - TV * np.max(np.abs(D))))
        # (B2) convexity bound  E(lam) - E(lam2) <= sum c |e(lam)| rho
        viol_cvx = max(viol_cvx, P.E(lam) - P.E(lam2) - np.sum(P.c * np.abs(e1) * rho))
        # (B3) two-sided  |E(lam) - E(lam2)| <= sum c (|e(lam2)| rho + rho^2/2)
        viol_two = max(viol_two, abs(P.E(lam) - P.E(lam2)) - np.sum(P.c * (np.abs(e2) * rho + .5 * rho * rho)))
    report(f"{name} A1 gap identity", e_id, 1e-12)
    report(f"{name} B1 Abel summation identity", e_abel, 1e-13)
    report(f"{name} B1 |<G,p-q>| <= rho (max violation, <=0 passes)", max(viol_abel, 0), 1e-14)
    report(f"{name} B1 rho <= TV(G) max|D| (max violation)", max(viol_tv, 0), 1e-12)
    report(f"{name} B2 E(p)-E(q) <= sum c|e(p)| rho (max violation)", max(viol_cvx, 0), 1e-13)
    report(f"{name} B3 |E(p)-E(q)| <= sum c(|e(q)|rho+rho^2/2) (max violation)", max(viol_two, 0), 1e-13)
    # (C1) affine-schedule moment = mass x centroid ; (C2) sum G = 1 - phi(y0=1,u0=0)
    u = np.arange(R) / (R - 1)
    err1 = err2 = 0.0
    for k in np.geomspace(.3, 3000, 15):
        h = m.kappa_to_h(k, hi, R)
        g = m.G(eta, h)
        cen = (g * u).sum() / g.sum()
        err1 = max(err1, abs(g @ m.ramp(R) - g.sum() * (.2 + .6 * cen)))
        err2 = max(err2, abs(g.sum() - (1 - m.free_response(eta, h, 1.0))))
    report(f"{name} C1 <G,ramp> = sum(G)(0.2+0.6 ubar)", err1, 1e-13)
    report(f"{name} C2 sum G = 1 - phi", err2, 1e-11)

# ------------------------------------------------------------------------------------------
print("\n== Part 2: single curvature, closed form (Prop D) vs solver ==")
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    for k, w, Bf in [(100, .8, .5), (1000, .5, .3), (3, .5, .5), (30, .95, .5)]:
        B = Bf * R
        P = Problem(eta, [k], 1.0, 1.0, w)
        g = P.A[0]
        mlo, mhi = g @ lin_min(g, B), g @ lin_max(g, B)
        t = P.t[0]
        dist = max(mlo - t, 0, t - mhi)
        Estar_cf = .5 * dist ** 2
        lam, Ehat, gap = solve(P, B, iters=8000)
        report(f"{name} kappa={k} w={w} B/R={Bf}: E* closed form vs solver bracket",
               max(Ehat - Estar_cf, Estar_cf - (Ehat - gap), 0) if Estar_cf > Ehat - gap - 1e-15 else 1.0, 1e-10)

# ------------------------------------------------------------------------------------------
print("\n== Part 3: gap of the ramp vs exact optimum (multi-direction spectra) ==")
print("columns: E* | ramp gap | const gap | excess bound 1/2 sum c e_r^2 | Abel-cvx bound sum c|e_r|rho(r,lam*)"
      " | TV bound sum c|e_r| TV ||D||inf | FW cert | amount sens |E(r+-.1)-E(r)| | gap/amt | gap/E(0)")
cases = []
k12 = np.geomspace(1, 1000, 12)
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    cases += [
        (name, "single kappa=100 w=.8", eta, [100], 1., 1., .8),
        (name, "single kappa=1000 w=.5 (counterex.)", eta, [1000], 1., 1., .5),
        (name, "loguni[1,1e3] eq c, w=.8", eta, k12, 1., 1., .8),
        (name, "loguni[1,1e3] eq c, w=.5", eta, k12, 1., 1., .5),
        (name, "loguni[10,1e3] eq c, w=.67", eta, np.geomspace(10, 1000, 12), 1., 1., 2 / 3),
        (name, "loguni[1,1e3] c~1/kappa, w=.8", eta, k12, 1 / k12 ** .5, 1., .8),
        (name, "signed mix y0~U[0,1.2], c~logU", eta, k12, np.exp(rng.uniform(-2, 2, 12)), rng.uniform(0, 1.2, 12), .7),
    ]
rows = []
for name, label, eta, ks, c, y0, w in cases:
    R = len(eta)
    for Bf in (.3, .5, .7):
        B = Bf * R
        P = Problem(eta, ks, c, y0, w)
        r = ramp_B(R, B)
        lam, Es, cert = solve(P, B, iters=15000)
        er = P.resid(r)
        rho = np.array([abel_rho(g, r, lam) for g in P.A])
        TV = np.abs(np.diff(P.A, axis=1)).sum(1)
        Dinf = np.max(np.abs(np.cumsum(r - lam)))
        gap = P.E(r) - Es
        cgap = P.E(np.full(R, B / R)) - Es
        b_exc = P.E(r)                       # = 1/2 sum c e_r^2 >= gap (E* >= 0)
        b_abel = np.sum(P.c * np.abs(er) * rho)
        b_tv = np.sum(P.c * np.abs(er) * TV) * Dinf
        fw, _ = fw_gap(P, r, B)
        amt = max(abs(P.E(np.clip(r + .1, 0, 1)) - P.E(r)), abs(P.E(np.clip(r - .1, 0, 1)) - P.E(r)))
        ok_b = gap <= b_abel + 1e-12 and gap <= b_exc + 1e-15 and gap <= fw + 1e-12 and b_abel <= b_tv + 1e-12
        ok &= bool(ok_b)
        rows.append((name, label, Bf, Es, gap, cgap, b_exc, b_abel, b_tv, fw, amt, cert))
        print(f"{'PASS' if ok_b else 'FAIL'} {name:5s} {label:36s} B/R={Bf:.1f} E*={Es:.3e} gap={gap:.3e} "
              f"const={cgap:.3e} | exc={b_exc:.3e} abel={b_abel:.3e} tv={b_tv:.3e} fw={fw:.3e} | "
              f"amt={amt:.3e} gap/amt={gap / amt:.2f} gap/E(0)={gap / P.E(np.zeros(R)):.3f} "
              f"[solver cert {cert:.1e}]  lam* 10ths={np.round(m.windows(lam, 10) / (R / 10), 2)}")

# ------------------------------------------------------------------------------------------
print("\n== Part 4: mis-specified ramp vs kernel centroid (single fast direction, y0=1, B=R/2) ==")
print("gap/E(no replay) for the 0.2->0.8 ramp; optimum reaches the floor in every row (target reachable)")
for name, (R, hi) in SETTINGS.items():
    eta = m.cosine(R, hi, 1e-4)
    u = np.arange(R) / (R - 1)
    for k in (3, 10, 30, 50, 100, 146, 300, 1000):
        P0 = Problem(eta, [k], 1., 1., .5)
        g = P0.A[0]
        cen = (g * u).sum() / g.sum()
        out = []
        for w in (.5, 2 / 3, .75, .8):
            P = Problem(eta, [k], 1., 1., w)
            mlo, mhi = g @ lin_min(g, R / 2), g @ lin_max(g, R / 2)
            reach = mlo <= P.t[0] <= mhi
            out.append(f"w={w:.2f}:{P.E(m.ramp(R)) / P.E(np.zeros(R)):.4f}{'' if reach else '*'}")
        print(f"{name} kappa={k:5d} centroid={cen:.3f} ramp kernel-avg={.2 + .6 * cen:.3f}  " + "  ".join(out))

# ------------------------------------------------------------------------------------------
print("\n== Part 5: data contrasts, model quantities (single direction, kappa in [50,146] from PREDICTION.md) ==")
R = 1200


def span_ramp(E, a):
    from fractions import Fraction
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src", "schedulers"))
    import ramp as rs
    return np.array([float(x) for x in rs.ramp_ratios(Fraction(str(E)), R, Fraction(str(a)))])


def late(E, s):
    split = int(R * s)
    return np.r_[np.zeros(split), np.full(R - split, E / (1 - s))]


WS = (1 / 2, 2 / 3, 3 / 4, 4 / 5)  # the four boundaries of a five-task stream


def model_delta(lam, ref, eta, k):
    """kernel-average difference and summed excess-loss difference over the 4 boundaries."""
    P = Problem(eta, [k], 1., 1., .5)
    g = P.A[0]
    dbar = g @ (lam - ref) / g.sum()
    dE = sum(Problem(eta, [k], 1., 1., w).E(lam) - Problem(eta, [k], 1., 1., w).E(ref) for w in WS)
    return dbar, dE


contrasts = []
eta = m.cosine(R)
for E in (.4, .5, .6):
    for a in (.8, 1.):
        contrasts.append((f"ramp_E{E}_a{a:g} - ramp_E{E}_a0.6 (cosine)", span_ramp(E, a), span_ramp(E, .6), eta))
for E in (.4, .5):
    for s in (.4, .5):
        contrasts.append((f"late_E{E}_s{s} - ramp_E{E}_a0.6 (cosine)", late(E, s), span_ramp(E, .6), eta))
for lr in ("cosine", "step", "warmup_cosine", "constant", "reversed_cosine"):
    contrasts.append((f"constant .5 - ramp .2->.8 ({lr})", np.full(R, .5), m.ramp(R), m.SCHEDULES[lr](R)))
for lab, lam, ref, et in contrasts:
    vals = [model_delta(lam, ref, et, k) for k in (50, 100, 146)]
    print(f"{lab:46s} dbar(k=50,100,146)=" + ",".join(f"{v[0]:+.3f}" for v in vals)
          + "  sum dE (+ = worse) = " + ",".join(f"{v[1]:+.4f}" for v in vals))
# amount comparison: ramp mean .4 -> .6 at span .6
for k in (50, 100, 146):
    P = Problem(eta, [k], 1., 1., .5)
    g = P.A[0]
    print(f"amount: ramp_E0.6_a0.6 - ramp_E0.4_a0.6 kernel-avg diff k={k}: "
          f"{g @ (span_ramp(.6, .6) - span_ramp(.4, .6)) / g.sum():+.3f}")

print("\nALL EXACT CHECKS PASS" if ok else "\nSOME CHECK FAILED")
