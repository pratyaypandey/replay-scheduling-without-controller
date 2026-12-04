"""Numerical check for T2 (back-loading) in model M. Run from theory/:

    python3 checks/t2_check.py

Sections (numbers quoted in T2.md):
  S1  closed forms: beta=0 kernel product formula; constant-lr heavy-ball kernel h*eta*U_k.
  S2  beta=0 monotonicity criterion  G_h(s+1) >= G_h(s)  <=>  1/eta_{s+1} - 1/eta_s <= h,
      checked for every lr schedule in model.py on a grid of h; critical h_c per schedule.
  S3  constrained optimum (box + budget) by FISTA with a Frank-Wolfe duality-gap certificate,
      over lr schedules x spectra x budgets x w x beta.  For each case: is the optimum
      non-decreasing; does certificate (C*) hold; if so, is the optimum the end block
      (Theorem T2.2); Chebyshev dominance (Lemma T2.1c) for ramp vs constant.
  S4  beta = 0.9, constant lr: unimodality of G and the terminal-layer length k*.
  S5  model predictions vs existing data rows (schedule-and-amount, span, response curve).
"""
import os
import sys
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model as M  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
from scipy.sparse import diags, hstack, vstack, csr_matrix  # noqa: E402

R, HI = 1200, M.HI
np.set_printoptions(linewidth=150)


# ------------------------------------------------------------------ helpers
def proj(x, B):
    """Exact Euclidean projection onto {0 <= x <= 1, sum x = B}: x -> clip(x - tau, 0, 1), with tau
    found on the piecewise-linear non-increasing map g(tau) = sum clip(x - tau, 0, 1)."""
    bp = np.concatenate([x - 1.0, x])
    dslope = np.concatenate([-np.ones_like(x), np.ones_like(x)])
    o = np.argsort(bp, kind="stable")
    bp, dslope = bp[o], dslope[o]
    slope = np.concatenate([[0.0], np.cumsum(dslope)])[:-1]      # slope of g just left of each bp
    g = len(x) + np.concatenate([[0.0], np.cumsum(slope[1:] * np.diff(bp))])  # g at each bp
    j = np.searchsorted(-g, -B, side="left")                       # first bp with g <= B
    if j == 0:
        tau = bp[0]
    else:
        sl = slope[j]
        tau = bp[j - 1] + (B - g[j - 1]) / sl if sl != 0 else bp[j - 1]
    return np.clip(x - tau, 0, 1)


def lmo(m, B):
    """argmax_{feasible} <m, x>: ones on the top floor(B) entries, fraction on the next."""
    x = np.zeros_like(m)
    order = np.argsort(-m, kind="stable")
    k = int(np.floor(B))
    x[order[:k]] = 1.0
    if k < len(m):
        x[order[k]] = B - k
    return x


class Problem:
    """F(lam) = 1/2 sum_i c_i (yfree_i + <G_i, lam> - w)^2 (+ const)."""

    def __init__(self, eta, hs, cs, w, beta, y0=1.0):
        self.eta, self.hs, self.cs, self.w, self.beta = eta, np.asarray(hs), np.asarray(cs), w, beta
        self.Gm = np.array([M.G(eta, h, beta) for h in self.hs])          # d x R
        self.yfree = np.array([M.free_response(eta, h, y0, beta) for h in self.hs])

    def yR(self, lam):
        return self.yfree + self.Gm @ lam

    def F(self, lam):
        return .5 * np.sum(self.cs * (self.yR(lam) - self.w) ** 2)

    def m(self, lam):  # marginal value  -dF/dlam
        return (self.cs * (self.w - self.yR(lam))) @ self.Gm

    def solve(self, B, iters=5000, max_iters=200000, tol=1e-13):
        A = np.sqrt(self.cs)[:, None] * self.Gm
        L = np.linalg.eigvalsh(A @ A.T).max()
        x = np.full(len(self.eta), B / len(self.eta))
        z, t = x.copy(), 1.0
        done = 0
        while True:
          for _ in range(iters):
            xn = proj(z + self.m(z) / L, B)
            tn = .5 * (1 + np.sqrt(1 + 4 * t * t))
            if self.F(xn) > self.F(x):          # adaptive restart (O'Donoghue-Candes)
                tn, z, xn = 1.0, x, proj(x + self.m(x) / L, B)
            else:
                z = xn + (t - 1) / tn * (xn - x)
            x, t = xn, tn
          done += iters
          mm = self.m(x)
          gap = float(mm @ (lmo(mm, B) - x))        # Frank-Wolfe gap >= F(x) - F*
          if gap <= tol * max(1.0, self.F(x)) or done >= max_iters:
              return x, gap

    def certificate(self, B):
        """(C*): sum_i c_i min_{r in [rmin_i, rmax_i]} r * dG_i(s) > 0 for all s.
        r_i interval from the extreme values of <G_i, lam> over the feasible set."""
        lo_terms = []
        for G, yf, c in zip(self.Gm, self.yfree, self.cs):
            top = G @ lmo(G, B)
            bot = G @ lmo(-G, B)
            rmin, rmax = self.w - yf - top, self.w - yf - bot
            dG = np.diff(G)
            lo_terms.append(c * np.minimum(rmin * dG, rmax * dG))
        s = np.sum(lo_terms, axis=0)
        return bool(np.all(s > 0)), s


def mono_residual(P, lam_opt, B):
    """Does SOME optimal schedule be non-decreasing?  Every optimum has the same weighted final
    state sqrt(c_i) y_R,i (strict convexity of F in that state; Lemma T2.0b), so a non-decreasing
    optimum exists iff the LP  {0<=lam_0<=...<=lam_{R-1}<=1, sum lam = B, G lam = y* - yfree}
    is feasible.  Returns min over non-decreasing feasible lam of sum_i sqrt(c_i)|(G lam)_i - target_i|
    (0 => a non-decreasing optimum exists), solved by HiGHS with slack variables."""
    Rr, d = len(lam_opt), len(P.cs)
    W = np.sqrt(P.cs)
    target = P.Gm @ lam_opt
    D = diags([np.ones(Rr - 1), -np.ones(Rr - 1)], [0, 1], shape=(Rr - 1, Rr))      # lam_s - lam_{s+1} <= 0
    A_ub = hstack([D, csr_matrix((Rr - 1, 2 * d))])
    Geq = W[:, None] * P.Gm
    A_eq = vstack([hstack([csr_matrix(Geq), -np.eye(d), np.eye(d)]),
                   hstack([csr_matrix(np.ones((1, Rr))), csr_matrix((1, 2 * d))])])
    b_eq = np.concatenate([W * target, [B]])
    cost = np.concatenate([np.zeros(Rr), np.ones(2 * d)])
    res = linprog(cost, A_ub=A_ub, b_ub=np.zeros(Rr - 1), A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, 1)] * Rr + [(0, None)] * (2 * d), method="highs")
    return float(res.fun) if res.status == 0 else float("inf")


def end_block(R_, B):
    x = np.zeros(R_)
    k = int(np.floor(B))
    if k:
        x[R_ - k:] = 1.0
    if k < R_:
        x[R_ - k - 1] = B - k
    return x


def ramp_mean(R_, mean, span):
    """Mean-preserving clipped linear ramp (float version of scheduler.ramp_schedule.ramp_ratios)."""
    off = span * (np.arange(R_) / (R_ - 1) - .5)
    lo, hi = -2.0, 2.0
    for _ in range(200):
        b = .5 * (lo + hi)
        if np.clip(b + off, 0, 1).mean() < mean:
            lo = b
        else:
            hi = b
    return np.clip(.5 * (lo + hi) + off, 0, 1)


def shape(lam, tol=1e-6):
    drops = np.diff(lam)
    on = np.where(lam > .5)[0]
    return dict(nondec=bool(drops.min() >= -tol) if len(drops) else True, maxdrop=float(-drops.min()),
                first=int(on[0]) if len(on) else -1, last=int(on[-1]) if len(on) else -1,
                end=float(lam[-1]))


# ------------------------------------------------------------------ S1
print("=" * 100)
print("S1  closed forms")
err0 = errc = 0.0
for name, f in M.SCHEDULES.items():
    eta = f(R)
    for h in [1e-3, .1, 1., 10., 80.]:
        G = M.G(eta, h, 0.0)
        Gc = np.array([h * eta[s] * np.prod(1 - eta[s + 1:] * h) for s in range(R)])
        err0 = max(err0, np.abs(G - Gc).max() / np.abs(Gc).max())
eta = M.constant(R)
for beta in [.5, .9, .99]:
    for h in [1e-3, .05, .26, 1., 5.]:
        T = 1 + beta - HI * h
        mu = np.roots([1, -T, beta]).astype(complex)
        k = np.arange(R)[::-1]                       # k = R-1-s
        U = ((mu[0] ** (k + 1) - mu[1] ** (k + 1)) / (mu[0] - mu[1])).real if abs(mu[0] - mu[1]) > 1e-12 \
            else (k + 1) * mu[0].real ** k
        G = M.G(eta, h, beta)
        errc = max(errc, np.abs(G - h * HI * U).max() / np.abs(G).max())
print(f"beta=0 product formula, max rel err over 5 schedules x 5 h: {err0:.2e}")
print(f"constant lr, G = h*eta*U_(R-1-s), max rel err over 3 beta x 5 h: {errc:.2e}")

# ------------------------------------------------------------------ S2
print("=" * 100)
print("S2  beta=0 criterion: G nondecreasing at s  <=>  d(1/eta)_s <= h   (requires eta_t h < 1)")
mism = 0
hgrid = np.geomspace(1e-3, 99., 60)
for name, f in M.SCHEDULES.items():
    eta = f(R)
    d = np.diff(1 / eta)
    for h in hgrid:
        if eta.max() * h >= 1:
            continue
        G = M.G(eta, h, 0.0)
        mism += int(np.sum((np.diff(G) >= 0) != (d <= h)))
    hc = d.max()
    print(f"  {name:16s} h_c = max d(1/eta) = {hc:10.4g}   (eta_0*h_c = {eta[0] * hc:8.3g});"
          f"  G_h nondecreasing on the whole horizon iff h >= h_c")
print(f"  pointwise mismatches between criterion and kernel over all schedules/h: {mism}")

# ------------------------------------------------------------------ S3
print("=" * 100)
print("S3  constrained optimum: schedules x spectra x budgets x w x beta (y0=1, u0=0)")
SPECTRA = {
    "fast(k=100)": [100.],
    "slow(k=1)": [1.],
    "mixed(k=.1..1000)": list(np.geomspace(.1, 1000, 8)),
}
rows = []
for beta, sname, (spn, kap), Bf, w in itertools.product(
        [0.0, .9], list(M.SCHEDULES), SPECTRA.items(), [.02, .1, .3, .5], [.5, .8]):
    eta = M.SCHEDULES[sname](R)
    hs = [M.kappa_to_h(k, HI, R, beta) for k in kap]
    cs = hs                                   # Delta_i = 1, c_i = h_i
    P = Problem(eta, hs, cs, w, beta)
    B = Bf * R
    lam, gap = P.solve(B)
    Fs = P.F(lam)
    cert, _ = P.certificate(B)
    sh = shape(lam)
    eb = end_block(R, B)
    eb_ok = bool(np.abs(lam - eb).max() < 1e-3) if cert else None
    r = P.w - P.yR(lam)
    ramp = ramp_mean(R, Bf, min(.6, 2 * Bf, 2 * (1 - Bf)))
    const = np.full(R, Bf)
    mr = P.m(ramp)
    cheb = bool(np.all(np.diff(mr) >= -1e-15))
    dF = P.F(ramp) - P.F(const)
    res = mono_residual(P, lam, B)
    scale = np.sqrt(2 * max(gap, 0)) + 1e-9          # optimum's state is known to ~sqrt(2*gap)
    rows.append(dict(beta=beta, sch=sname, spec=spn, Bf=Bf, w=w, F=Fs, gap=gap, cert=cert, eb_ok=eb_ok,
                     mres=res, exists_mono=bool(res <= 10 * scale) if gap < 1e-9 else None, scale=scale,
                     rpos=bool(np.all(r > 0)), rneg=bool(np.all(r < 0)), cheb=cheb, dF=dF, **sh))

print(f"{'beta':>4} {'lr':15} {'spectrum':18} {'B/R':>4} {'w':>3} {'nondec':>6} {'maxdrop':>7} "
      f"{'first':>5} {'last':>5} {'lam_end':>7} {'r>0':>4} {'r<0':>4} {'C*':>4} {'endblk':>6} "
      f"{'FWgap':>8} {'F*':>9} {'monoLPres':>9} {'monoOpt':>7} {'F(ramp)-F(const)':>16} {'m(ramp)up':>9}")
for q in rows:
    print(f"{q['beta']:4.1f} {q['sch']:15} {q['spec']:18} {q['Bf']:4.2f} {q['w']:3.1f} {str(q['nondec']):>6} "
          f"{q['maxdrop']:7.3f} {q['first']:5d} {q['last']:5d} {q['end']:7.3f} {str(q['rpos']):>4} "
          f"{str(q['rneg']):>4} {str(q['cert']):>4} {str(q['eb_ok']):>6} {q['gap']:8.1e} {q['F']:9.2e} "
          f"{q['mres']:9.1e} {str(q['exists_mono']):>7} "
          f"{q['dF']:16.3e} {str(q['cheb']):>9}")

print("\nS3 summary")
gaps = np.array([q["gap"] for q in rows])
print(f"  cases: {len(rows)};  max absolute FW gap (>= F(lam)-F*): {gaps.max():.1e};  median {np.median(gaps):.1e};"
      f"  max FW gap / max(F*, 1e-12): {max(q['gap'] / max(q['F'], 1e-12) for q in rows):.1e}")
print("  'nondec' = the computed optimum is non-decreasing; 'monoOpt' = SOME optimum is non-decreasing (LP, tol 10*sqrt(2 gap))")
cert_rows = [q for q in rows if q["cert"]]
print(f"  (C*) holds in {len(cert_rows)} cases; optimum == end block in "
      f"{sum(q['eb_ok'] for q in cert_rows)} of them (Theorem T2.2)")
for beta in [0.0, .9]:
    sub = [q for q in rows if q["beta"] == beta]
    print(f"  beta={beta}: computed optimum non-decreasing in {sum(q['nondec'] for q in sub)}/{len(sub)};"
          f" some optimum non-decreasing in {sum(q['exists_mono'] is True for q in sub)}/{len(sub)};"
          f" F* < 1e-12 (target reachable, optimum not unique) in {sum(q['F'] < 1e-12 for q in sub)};"
          f" undetermined (FW gap >= 1e-9) {sum(q['exists_mono'] is None for q in sub)}")
    for sname in M.SCHEDULES:
        ss = [q for q in sub if q["sch"] == sname]
        nd = sum(q["nondec"] for q in ss)
        nd_pos = sum(q["nondec"] for q in ss if q["rpos"])
        npos = sum(q["rpos"] for q in ss)
        em = sum(q["exists_mono"] is True for q in ss)
        em_pos = sum(q["exists_mono"] is True for q in ss if q["rpos"])
        em_neg = sum(q["exists_mono"] is True for q in ss if q["rneg"])
        nneg = sum(q["rneg"] for q in ss)
        nreach = sum(q["F"] < 1e-12 for q in ss)
        em_reach = sum(q["exists_mono"] is True for q in ss if q["F"] < 1e-12)
        print(f"     {sname:16s} some-opt-nondec {em:2d}/{len(ss)} | all r>0: {em_pos}/{npos}"
              f" | all r<0: {em_neg}/{nneg} | reachable (F*=0): {em_reach}/{nreach}"
              f" | computed opt has lam_end=0 in {sum(q['end'] < 1e-3 for q in ss)}")
cheb_rows = [q for q in rows if q["cheb"]]
print(f"  Lemma T2.1c: m(ramp) non-decreasing in {len(cheb_rows)} cases; F(ramp) <= F(const) in "
      f"{sum(q['dF'] <= 1e-15 for q in cheb_rows)} of them")
print(f"  (all cases) F(ramp) < F(const) in {sum(q['dF'] < 0 for q in rows)}/{len(rows)}")

# ------------------------------------------------------------------ S4
print("=" * 100)
print("S4  beta=0.9, constant lr: G unimodal; terminal layer k* = R-1-argmax G")
eta = M.constant(R)
beta = .9
for kap in [.1, 1, 10, 31, 100, 300]:
    h = M.kappa_to_h(kap, HI, R, beta)
    G = M.G(eta, h, beta)
    sgn = np.sign(np.diff(G))
    nchg = int(np.sum(sgn[1:] != sgn[:-1]))
    T = 1 + beta - HI * h
    over = HI * h <= (1 - np.sqrt(beta)) ** 2
    if over:
        mu1, mu2 = sorted(np.roots([1, -T, beta]).real)[::-1]
        kstar = int(np.ceil(np.log((1 - mu1) / (1 - mu2)) / np.log(mu2 / mu1) - 1))
    else:
        kstar = None
    print(f"  kappa={kap:6.1f} eta*h={HI * h:.2e} overdamped={over!s:5} min G/max G={G.min() / G.max():+.2e}"
          f" monotonicity changes={nchg} k*(numeric)={R - 1 - G.argmax():4d} k*(formula)={kstar}"
          f"  G(R-1)/maxG={G[-1] / G.max():.3f}")
print("  beta=0.9, every schedule, kappa grid: number of local maxima of G (strict) and peak position s/R")
for sname, f in M.SCHEDULES.items():
    eta = f(R)
    out = []
    for kap in [1, 10, 100, 1000]:
        G = M.G(eta, M.kappa_to_h(kap, HI, R, .9), .9)
        dG = np.diff(G)
        nmax = int(np.sum((dG[:-1] > 0) & (dG[1:] <= 0)))
        out.append(f"k={kap}: peak {G.argmax() / R:.3f}, maxima {nmax}, G<0 {int((G < 0).sum())}")
    print(f"  {sname:16s} " + " | ".join(out))

print("  S4b  terminal-layer budget N = #{s : G(s) > G(R-1)} (Proposition T2.3: for a single new-biased")
print("       direction every optimum has lam_{R-1} = 0, hence is NOT non-decreasing, whenever 0 < B <= N)")
for beta in [0.0, .9]:
    for sname, f in M.SCHEDULES.items():
        eta = f(R)
        out = []
        for kap in [1, 10, 100, 1000]:
            G = M.G(eta, M.kappa_to_h(kap, HI, R, beta), beta)
            out.append(f"k={kap}: N/R={np.sum(G > G[-1]) / R:.3f}")
        print(f"  beta={beta:3.1f} {sname:16s} " + " | ".join(out))

# ------------------------------------------------------------------ S5
print("=" * 100)
print("S5  model vs data. Single direction, kappa in {50,100,146} (PREDICTION.md calibration on the")
print("    MNIST response curve: 1 constant, 12 points; NOT refitted here), beta=0.9, y0=1, u0=0, w=k/(k+1).")
KAPS = [50., 100., 146.]
WS = [1 / 2, 2 / 3, 3 / 4, 4 / 5]


def dF_avg(eta, lamA, lamB, kap, beta=.9):
    """mean over w (tasks 2..5 of a 5-task stream) of F(lamA) - F(lamB), single direction, c = 1."""
    h = M.kappa_to_h(kap, HI, R, beta)
    yA = M.simulate(lamA, eta, h, 1., 0., beta)
    yB = M.simulate(lamB, eta, h, 1., 0., beta)
    return np.mean([.5 * ((yA - w) ** 2 - (yB - w) ** 2) for w in WS]), yA, yB


print("\n  (a) schedule-and-amount: published ramp 0.2->0.8 minus constant 0.5 (model dF<0 = ramp better)")
print("      data (rot5 2%, final acc, constant - ramp): cosine -0.742 r_446a5da5fb529ba4; step -0.612 r_6af866aec285d490;")
print("      warmup -0.596 r_6d9d31e9382b7e18; constant -0.980 r_676df200527f6fe4; reversed -0.402 r_0210104eb70e97ab")
ramp, const = M.ramp(R), np.full(R, .5)
for sname, f in M.SCHEDULES.items():
    eta = f(R)
    s = []
    for kap in KAPS:
        d, yA, yB = dF_avg(eta, ramp, const, kap)
        s.append(f"k={kap:.0f}: dF={d:+.4f} (yR ramp {yA:.3f}, const {yB:.3f})")
    print(f"   {sname:16s} " + "; ".join(s))

print("\n  (b) span arms (benchmark 'five', cosine lr), each minus ramp_E{E}_a0.6 at the same mean E")
data = {  # (arm, memory) -> paired delta vs ramp_E_a0.6, from results.tsv (eval phase, 5 seeds)
    ("late_E0.4_s0.4", "2%"): (.332, "r_feb05c38959c4516"), ("late_E0.4_s0.4", "10%"): (-.468, "r_753b74cfcc92cc53"),
    ("late_E0.4_s0.5", "2%"): (.336, "r_75e2699c1d12b000"), ("late_E0.4_s0.5", "10%"): (-1.028, "r_8cdfc2acbf7d2811"),
    ("late_E0.5_s0.4", "2%"): (.372, "r_834fad6ca8183a3d"), ("late_E0.5_s0.4", "10%"): (-.620, "r_30d3842739ea2e37"),
    ("late_E0.5_s0.5", "2%"): (-1.540, "r_bb72c2258adf8207"), ("late_E0.5_s0.5", "10%"): (-2.880, "r_dcd57c05cfd844e2"),
    ("ramp_E0.4_a0.8", "2%"): (.306, "r_dfcf68b24e901f7b"), ("ramp_E0.4_a0.8", "10%"): (-.014, "r_b597629de956e6bc"),
    ("ramp_E0.4_a1", "2%"): (.396, "r_534b230560c9690b"), ("ramp_E0.4_a1", "10%"): (-.074, "r_751f8a4d6042058d"),
    ("ramp_E0.5_a0.8", "2%"): (.230, "r_e83b5edaff3f7708"), ("ramp_E0.5_a0.8", "10%"): (.096, "r_54c027828757dece"),
    ("ramp_E0.5_a1", "2%"): (.378, "r_8575aa14f419d0f2"), ("ramp_E0.5_a1", "10%"): (.066, "r_56ca466eb973f49c"),
}
eta = M.cosine(R)


def arm(name):
    E = float(name.split("_E")[1].split("_")[0])
    if name.startswith("late"):
        s = float(name.split("_s")[1])
        lam = np.zeros(R)
        lam[int(R * s):] = E / (1 - s)
        return lam, E
    return ramp_mean(R, E, float(name.split("_a")[1])), E


agree = {"2%": 0, "10%": 0}
for name in sorted({k[0] for k in data}):
    lam, E = arm(name)
    ref = ramp_mean(R, E, .6)
    ds = [dF_avg(eta, lam, ref, kap)[0] for kap in KAPS]
    pred = "better" if max(ds) < 0 else ("worse" if min(ds) > 0 else "mixed")
    line = f"   {name:15s} model dF(arm-ref) over kappa: " + ", ".join(f"{d:+.4f}" for d in ds) + f" -> arm {pred:6s}"
    for mem in ["2%", "10%"]:
        dv, rid = data[(name, mem)]
        ok = (pred == "better" and dv > 0) or (pred == "worse" and dv < 0)
        agree[mem] += ok
        line += f" | {mem}: {dv:+.3f} ({rid}) {'agree' if ok else 'DISAGREE'}"
    print(line)
print(f"   sign agreement: 2% {agree['2%']}/8, 10% {agree['10%']}/8")

print("\n  (c) response curve (MNIST, base constant 0.3, +0.3 in window k of 12, cosine lr)")
meas = np.array([-.146, -.074, -.018, .014, .018, .044, .116, .184, .234, .406, .304, .136])  # 2%, average acc
base = np.full(R, .3)
for kap in KAPS:
    resp = []
    for k in range(12):
        resp.append(-dF_avg(eta, M.window(R, 12, k, base), base, kap)[0])
    resp = np.array(resp)
    print(f"   kappa={kap:.0f}: model -dF by window (norm. to max |.|): {np.round(resp / np.abs(resp).max(), 2)}")
print(f"   data 2% (rows r_a4c361551fe8986d .. r_7a01e868abbb081d), norm.:       {np.round(meas / meas.max(), 2)}")

print("\n  (d) model optimum at B = 0.5R (budget of the published ramp), cosine lr, mean over w via w=2/3 (k=2)")
for kap in KAPS:
    h = M.kappa_to_h(kap, HI, R, .9)
    P = Problem(eta, [h], [1.0], 2 / 3, .9)
    lam, gap = P.solve(.5 * R)
    print(f"   kappa={kap:.0f}: F*={P.F(lam):.2e} (FW gap {gap:.1e}); non-decreasing optimum exists: "
          f"LP residual {mono_residual(P, lam, .5 * R):.1e}; F(ramp)={P.F(M.ramp(R)):.2e}; "
          f"F(const)={P.F(np.full(R, .5)):.2e}; optimum windows of 12: {np.round(M.windows(lam, 12) / 100, 2)}")
    Pb = Problem(eta, [h], [1.0], 2 / 3, .9)
    lamb, gapb = Pb.solve(.05 * R)
    print(f"              B=0.05R (budget-limited? r={2 / 3 - Pb.yR(lamb)[0]:+.3f}): optimum windows of 12: "
          f"{np.round(M.windows(lamb, 12) / 100, 2)}, lam_end={lamb[-1]:.3f}")
