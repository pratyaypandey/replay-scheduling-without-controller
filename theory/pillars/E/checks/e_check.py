"""Pillar E checks: single crossing of the replay response (see pillars/E/THM.md).

Run from theory/:   python3 pillars/E/checks/e_check.py      (about 1-2 minutes)
Seed 20261118. Every exact identity is asserted to machine precision; every PROVED statement is attacked
with random cases (including cases near the boundary of its hypotheses) and asserted to have zero
violations; every counterexample is asserted to be one; everything outside the proofs is printed as data.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e_lib import (np, m1, kernels, persist, yR_sim, yR_formula, omega, window_omega, helps_terminal,  # noqa: E402
                   hurts_terminal, bad_intervals, measure, up_variation, signs, windows, ROOT)
import model2 as m2  # noqa: E402

rng = np.random.default_rng(20261118)
OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def info(msg):
    print(f"[info] {msg}")


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


MN = dict(R=1200, hi=.01, lo=1e-4)   # MNIST harness
CF = dict(R=500, hi=.1, lo=1e-4)     # CIFAR runner


def sched(name, R, hi, lo):
    if name == "random":
        return hi * rng.uniform(.01, 1, R)
    return m1.SCHEDULES[name](R, hi, lo)


def rand_lr(R=None):
    R = int(rng.integers(20, 300)) if R is None else R
    name = rng.choice(["cosine", "constant", "step", "warmup_cosine", "reversed_cosine", "random"])
    return sched(name, R, 1.0, 1e-3), name


def rand_hs(eta, n, frac=0.999):
    """n curvatures with eta_t h < 1 for all t, log-spread over 4 decades."""
    hmax = frac / eta.max()
    return np.sort(hmax * 10 ** rng.uniform(-4, 0, n))


# =====================================================================================================
print("=" * 100)
print("E0  abstract single crossing (TP2 kernels, ordered residuals) and threshold form")
# (i) MLR lemma: omega nonincreasing when phi nonincreasing in h (beta = 0 kernels, eta h < 1)
viol = 0
N = 1500
for _ in range(N):
    eta, _n = rand_lr()
    n = int(rng.integers(2, 9))
    hs = rand_hs(eta, n)
    K = kernels(eta, hs)
    phi = np.sort(rng.normal(size=n))[::-1]           # nonincreasing in h
    if rng.random() < .3:
        phi[1:] = phi[:-1] - np.abs(rng.normal(size=n - 1)) * 1e-9  # near-ties
        phi = np.minimum.accumulate(phi)
    b = 10 ** rng.uniform(-3, 3, n)
    _, om = omega(K, b, phi)
    if np.any(np.diff(om) > 1e-12 * (1 + np.abs(om[1:]))):
        viol += 1
check("E0(b) omega(k) nonincreasing when phi nonincreasing in h (6 lr types, near-ties)", viol == 0,
      f"{viol}/{N} violations")

# (ii) exactness of W_bad = union_{k<k'} (om_k, om_k'] against brute force over w, unordered phi
mism = 0
tot = 0
bound_bad = 0
for _ in range(300):
    eta, _n = rand_lr()
    n = int(rng.integers(2, 7))
    hs = rand_hs(eta, n)
    K = kernels(eta, hs)
    phi = rng.normal(size=n)
    b = 10 ** rng.uniform(-2, 2, n)
    B, om = omega(K, b, phi)
    iv = bad_intervals(om)
    if measure(iv) > up_variation(om) + 1e-12:
        bound_bad += 1
    ws = rng.uniform(om.min() - .1, om.max() + .1, 200)
    for w in ws:
        if np.min(np.abs(om - w)) < 1e-10:
            continue
        S = b * (phi - w) @ K
        inbad = any(lo < w <= hi for lo, hi in iv)
        tot += 1
        mism += (inbad == helps_terminal(S))
check("E0(c) single crossing at w  <=>  w not in W_bad (brute force over w)", mism == 0, f"{mism}/{tot} mismatches")
check("E0(c) |W_bad| <= sum of up-steps of omega", bound_bad == 0, f"{bound_bad}/300 violations")

# (iii) sign-ordered coefficients alone (T1 Prop B abstract form), arbitrary magnitudes
viol = 0
for _ in range(1500):
    eta, _n = rand_lr()
    n = int(rng.integers(2, 9))
    hs = rand_hs(eta, n)
    K = kernels(eta, hs)
    m = int(rng.integers(0, n + 1))
    a = np.concatenate([10 ** rng.uniform(-3, 3, m), -10 ** rng.uniform(-3, 3, n - m)])
    if not helps_terminal(a @ K):
        viol += 1
check("E0(a) sign-ordered coefficients (+ on slow, - on fast) give single crossing", viol == 0, f"{viol}/1500")

# =====================================================================================================
print("=" * 100)
print("E1  finite windows: exact threshold form, flip set, margin condition")
# (a) exact identity dF_k = delta B_k (omega_k - w), any beta, any base, any start
worst = 0.0
for trial in range(60):
    beta = [0.0, 0.9, 0.5, 0.99][trial % 4]
    R = int(rng.integers(24, 240))
    eta = sched(rng.choice(["cosine", "constant", "step", "random"]), R, .3, 1e-3)
    n = int(rng.integers(1, 6))
    hs = 10 ** rng.uniform(-3, 0, n)
    c = 10 ** rng.uniform(-1, 1, n)
    lam = rng.uniform(0, 1, R)
    y0 = rng.normal(1, .5, n)
    u0 = rng.normal(0, .3, n)
    w = rng.uniform(.1, .9)
    W = int(rng.choice([4, 6, 12]))
    delta = float(rng.choice([.3, -.2, 1.0]))
    G = kernels(eta, hs, beta)
    g = windows(G, W)
    y = yR_sim(eta, hs, lam, y0, beta, u0)
    B, om0, tau, om = window_omega(g, c, y, delta)
    F0 = .5 * np.sum(c * (y - w) ** 2)
    for k in range(W):
        lk = m1.window(R, W, k, lam, delta)
        yk = yR_sim(eta, hs, lk, y0, beta, u0)
        dF = .5 * np.sum(c * (yk - w) ** 2) - F0
        pred = delta * B[k] * (om[k] - w)
        worst = max(worst, abs(dF - pred) / (abs(dF) + 1e-12 * F0 + 1e-300))
check("E1(a) dF_k = delta B_k (omega0_k + tau_k - w) vs direct simulation (beta in 0,.5,.9,.99)", worst < 1e-8,
      f"max rel err {worst:.1e}")

# (b) window kernels TP2 (beta = 0, eta h < 1)
viol = 0
for _ in range(1000):
    eta, _n = rand_lr()
    hs = rand_hs(eta, 2)
    W = int(rng.integers(2, min(13, len(eta))))
    g = windows(kernels(eta, hs), W)
    r = g[1] / g[0]
    if np.any(g <= 0) or np.any(np.diff(r) < -1e-12 * r[1:]):
        viol += 1
check("E1 Lemma: window masses positive and TP2 in (h, window)", viol == 0, f"{viol}/1000")

# (c) the review's example and the single-direction flip wedge
R, W, dl = 1200, 12, .3
eta = m1.cosine(R, .01, 0.0)
h = 100 / (.01 * R)
lam = np.full(R, .3)
y = yR_sim(eta, [h], lam, 1.0)[0]
G = kernels(eta, [h])
g = windows(G, W)[0]
w = .31001
dF = np.array([.5 * ((yR_sim(eta, [h], m1.window(R, W, k, lam, dl), 1.0)[0] - w) ** 2 - (y - w) ** 2) for k in range(W)])
B, om0, tau, om = window_omega(g[None, :], [1.0], [y], dl)
iv = bad_intervals(om)
kp = int(np.argmax(g))
unimodal = bool(np.all(np.diff(g[:kp + 1]) > 0) and np.all(np.diff(g[kp:]) < 0))
wedge = (y + dl * g[0] / 2, y + dl * g.max() / 2)
check("E1(c) review example reproduced: window signs (+ = hurts)", signs(dF) == "--------+++-", signs(dF))
check("E1(c) single direction, unimodal g: W_bad = (y_R + delta g_1/2, y_R + delta g_max/2]",
      unimodal and len(iv) == 1 and abs(iv[0][0] - wedge[0]) < 1e-15 and abs(iv[0][1] - wedge[1]) < 1e-15,
      f"y_R = {y:.6f}, g_1 = {g[0]:.2e}, g_max = {g.max():.4f}; W_bad = ({iv[0][0]:.5f}, {iv[0][1]:.5f}], "
      f"width {measure(iv):.5f}; w = {w} inside: {iv[0][0] < w <= iv[0][1]}")

# (d) margin condition (sufficient) and exact flip set (iff), random cases under E2 hypotheses
mis_iff = 0
mis_margin = 0
nmarg = 0
tot = 0
bound_viol = 0
for _ in range(400):
    eta, _n = rand_lr()
    R = len(eta)
    n = int(rng.integers(1, 7))
    hs = rand_hs(eta, n)
    c = 10 ** rng.uniform(-2, 2, n)
    lam0 = rng.uniform(0, .9)
    lam = np.sort(rng.uniform(0, lam0, R))[::-1]
    lam[0] = lam0                                     # nonincreasing base
    y0 = lam0 + np.sort(rng.uniform(0, 1.5, n))[::-1]  # y0 - lam0 >= 0, nonincreasing in h
    y = yR_sim(eta, hs, lam, y0)
    W = int(rng.integers(2, min(13, R)))
    delta = float(rng.uniform(.05, 1.0))
    g = windows(kernels(eta, hs), W)
    B, om0, tau, om = window_omega(g, c, y, delta)
    iv = bad_intervals(om)
    if measure(iv) > up_variation(tau) + 1e-12:
        bound_viol += 1
    for w in rng.uniform(om0.min() - .05, om.max() + .05, 60):
        if np.min(np.abs(np.concatenate([om, om0]) - w)) < 1e-10:
            continue
        resp = delta * B * (om - w)
        ok_sc = helps_terminal(resp)
        tot += 1
        mis_iff += (ok_sc == any(lo < w <= hi for lo, hi in iv))
        marg = np.any((w - om0 > 0) & (w - om0 <= tau))
        if not marg:
            nmarg += 1
            mis_margin += (not ok_sc)
check("E1(c) window single crossing at (w, delta)  <=>  w not in W_bad(delta)", mis_iff == 0, f"{mis_iff}/{tot}")
check("E1(d) no marginal window (w - omega0_k not in (0, tau_k]) => single crossing", mis_margin == 0,
      f"{mis_margin}/{nmarg} cases without a marginal window")
check("E1(d) |W_bad(delta)| <= upward variation of tau (under E2 hypotheses)", bound_viol == 0, f"{bound_viol}/400")

# (e) size and location of the flip set in harness-like settings (beta = 0, MNIST schedule)
print("[info] E1(e) flip set W_bad(delta = 0.3) in w, MNIST cosine schedule, beta = 0, y0 = 1, constant base:")
eta = m1.cosine(MN["R"], MN["hi"], MN["lo"])
spec_k = np.geomspace(.1, 1000, 60)
for label, ks, cs in [("single kappa = 50", [50.], [1.]), ("single kappa = 86", [86.], [1.]),
                      ("single kappa = 146", [146.], [1.]),
                      ("log-uniform kappa in [0.1, 1000], equal c", spec_k, np.ones(60)),
                      ("same, c ~ kappa^-1 (power-law tail)", spec_k, 1 / spec_k)]:
    hs = np.asarray(ks) / (MN["hi"] * MN["R"])
    G = kernels(eta, hs)
    for base, W in [(.3, 12), (.1, 6), (.5, 6)]:
        lam = np.full(MN["R"], base)
        y = yR_sim(eta, hs, lam, 1.0)
        g = windows(G, W)
        B, om0, tau, om = window_omega(g, np.asarray(cs), y, .3)
        iv = bad_intervals(om)
        ivs = ", ".join(f"({lo:.4f}, {hi:.4f}]" for lo, hi in iv) or "empty"
        print(f"       {label:44s} base {base} W={W:2d}: W_bad = {ivs}; |W_bad| = {measure(iv):.4f}, "
              f"bound (delta/2) TV+(gbar) = {up_variation(tau):.4f}, max tau = {tau.max():.4f}; "
              f"omega0 last window = {om0[-1]:.4f}")

# =====================================================================================================
print("=" * 100)
print("E2  unequal starts and non-constant (nonincreasing) bases, beta = 0")
worst = 0.0
for _ in range(200):
    eta, _n = rand_lr()
    n = int(rng.integers(1, 6))
    hs = rand_hs(eta, n)
    lam = rng.uniform(-.5, 1.5, len(eta))
    y0 = rng.normal(size=n)
    worst = max(worst, rel(yR_formula(eta, hs, lam, y0), yR_sim(eta, hs, lam, y0)))
check("E2 Lemma: y_R = lam_{R-1} + (y0 - lam_0) P - sum (lam_{s+1} - lam_s) Pi_s", worst < 1e-12, f"{worst:.1e}")

viol_D = viol_om = viol_y = 0
N = 1500
for _ in range(N):
    eta, _n = rand_lr()
    R = len(eta)
    n = int(rng.integers(2, 9))
    hs = rand_hs(eta, n)
    c = 10 ** rng.uniform(-3, 3, n)
    kind = rng.integers(4)
    lam0 = rng.uniform(0, 1)
    if kind == 0:
        lam = np.full(R, lam0)
    elif kind == 1:
        lam = np.sort(rng.uniform(0, lam0, R))[::-1]; lam[0] = lam0
    elif kind == 2:
        lam = np.where(np.arange(R) < rng.integers(1, R), lam0, lam0 * rng.uniform())  # step down
    else:
        lam = lam0 - (lam0 - .2 * lam0) * np.arange(R) / (R - 1)                       # reversed ramp
    gaps = np.sort(10 ** rng.uniform(-3, .3, n))[::-1]
    if rng.random() < .3:
        gaps = np.full(n, gaps[0])                 # equal starts (Prop B generalised)
    if rng.random() < .2:
        gaps[-1] = 0.0                              # boundary: fastest direction starts exactly at lam0
    y0 = lam0 + gaps
    y = yR_sim(eta, hs, lam, y0)
    if np.any(np.diff(y) > 1e-12):
        viol_y += 1
    G = kernels(eta, hs)
    _, om = omega(G, c, y)
    if np.any(np.diff(om) > 1e-12 * (1 + np.abs(om[1:]))):
        viol_om += 1
    for w in np.concatenate([rng.uniform(y.min(), y.max(), 5), y[:1] - 1e-9, [y.mean()]]):
        if not helps_terminal((c * (y - w)) @ G):
            viol_D += 1
check("E2 Thm: y_R nonincreasing in h (lam nonincreasing, y0 - lam0 >= 0 nonincreasing)", viol_y == 0, f"{viol_y}/{N}")
check("E2 Thm: omega(s) nonincreasing", viol_om == 0, f"{viol_om}/{N}")
check("E2 Thm: D single crossing hurts -> helps for every w tried", viol_D == 0, f"{viol_D}/{7 * N}")

# boundary attacks: violate one hypothesis slightly
for label, mk in [("one start inverted (y0 increasing between two adjacent h)", "inv"),
                  ("fastest start below lam0 by 0.05", "below"),
                  ("base with one up-step of +0.05", "up")]:
    cnt = 0
    N2 = 600
    for _ in range(N2):
        eta, _n = rand_lr()
        R = len(eta)
        n = int(rng.integers(2, 7))
        hs = rand_hs(eta, n)
        c = 10 ** rng.uniform(-3, 3, n)
        lam0 = rng.uniform(.1, .9)
        lam = np.full(R, lam0)
        y0 = lam0 + np.sort(rng.uniform(0, 1, n))[::-1]
        if mk == "inv":
            j = int(rng.integers(0, n - 1)); y0[j], y0[j + 1] = y0[j + 1], y0[j]
        elif mk == "below":
            y0[-1] = lam0 - .05
        else:
            lam[int(rng.integers(1, R)):] += .05
        y = yR_sim(eta, hs, lam, y0)
        G = kernels(eta, hs)
        if any(not helps_terminal((c * (y - w)) @ G) for w in rng.uniform(y.min(), y.max(), 8)):
            cnt += 1
    info(f"E2 boundary attack, {label}: cases with some w violating single crossing {cnt}/{N2}")

# reversal: equal starts below the (constant) base -> help -> hurt for every w
viol = 0
seen = 0
for _ in range(800):
    eta, _n = rand_lr()
    R = len(eta)
    n = int(rng.integers(2, 7))
    hs = rand_hs(eta, n)
    c = 10 ** rng.uniform(-2, 2, n)
    lam0 = rng.uniform(.1, .95)
    y0 = lam0 - rng.uniform(.01, 1)
    y = yR_sim(eta, hs, np.full(R, lam0), y0)
    G = kernels(eta, hs)
    for w in rng.uniform(y.min(), y.max(), 6):
        D = (c * (y - w)) @ G
        viol += not hurts_terminal(D)
        seen += (not helps_terminal(D))
check("E2 reversal: y0 = const < lam0 (const base) => {D > 0} terminal (help -> hurt) for every w", viol == 0,
      f"{viol}/4800 violations; {seen}/4800 cases show an actual help -> hurt crossing")

# the review's unequal-start counterexample, located relative to the hypotheses
eta = m1.cosine(120, 1.0, .01)
hs = np.array([0.0012, 0.0718, 0.3543]); c = np.array([75.3, 61.6, 2.03]); y0 = np.array([-0.395, 0.435, 0.883])
y = yR_sim(eta, hs, np.full(120, .623), y0)
D = (c * (y - .231)) @ kernels(eta, hs)
check("E2 review counterexample (y0 increasing in h, below lam0) is help -> hurt",
      (not helps_terminal(D)) and hurts_terminal(D), f"y_R = {np.round(y, 3)}, D signs by 12 windows {signs(m1.windows(D, 12))}")

# stream-generated starts: collinear optima (Cor E2.3)
def collinear_stream(s, d, lam0s, eta, beta=0.0, weights=None, H=None, u=None, o=None):
    if H is None:
        V, _ = np.linalg.qr(rng.standard_normal((d, d)))
        hv = (0.999 / eta.max()) * 10 ** rng.uniform(-4, 0, d)
        H = (V * hv) @ V.T
    u = rng.standard_normal(d) if u is None else u
    o = rng.standard_normal(d) if o is None else o
    opts = [o + sj * u for sj in s]
    tasks = [m2.Task(H, op) for op in opts]
    lams = [np.full(len(eta), l) for l in lam0s]
    phases, obj = m2.stream(tasks, lams, [eta] * (len(s) - 1), weights=weights, beta=beta)
    return phases, obj, opts, H, u, o


viol_y0 = viol_D = 0
N = 150
for _ in range(N):
    K = int(rng.integers(3, 7))
    eta = m1.cosine(int(rng.integers(60, 200)), 1.0, 1e-2)
    s = np.concatenate([[0.], np.cumsum(10 ** rng.uniform(-1, .5, K - 1))])   # increasing positions
    lam0 = rng.uniform(.05, .7)
    phases, obj, opts, H, u, o = collinear_stream(s, 6, [lam0] * (K - 1), eta)
    # check the drifting condition (D) holds: targets T_k nondecreasing, s_0 <= T_1, s_k > sbar_k
    T = [s[k] - lam0 * (s[k] - s[:k].mean()) for k in range(1, K)]
    assert s[0] <= T[0] and np.all(np.diff(T) >= -1e-12) and all(s[k] > s[:k].mean() for k in range(1, K))
    # start of the last phase, in last-phase coordinates, per eigen-direction
    th = opts[0]
    th_last, _ = m2.simulate(phases[:-1], th)
    hv, V = np.linalg.eigh(H)
    abar = np.mean(opts[:-1], axis=0)
    y0 = (V.T @ (th_last - opts[-1])) / (V.T @ (abar - opts[-1]))
    if np.any(np.diff(y0) > 1e-9) or np.any(y0 < lam0 - 1e-9):
        viol_y0 += 1
    F, gr, _, _ = m2.grad_lam(phases, obj, th)
    if not helps_terminal(gr[-1]):
        viol_D += 1
check("E2 Cor (drifting collinear stream): last-phase starts satisfy y0 - lam0 >= 0, nonincreasing in h", viol_y0 == 0,
      f"{viol_y0}/{N}")
check("E2 Cor (drifting collinear stream): last-phase dF/dlam single crossing", viol_D == 0, f"{viol_D}/{N}")

# returning collinear stream: explicit counterexample (constructed in THM.md, Cor E2.3 remark)
eta = m1.cosine(150, 1.0, 1e-2)
s = np.array([0., 2., 1.2]); lam0 = .3
H = np.diag([.0014, .0319, .5]); u = np.ones(3); o = np.zeros(3)
wts = np.array([.3, .38, .32])
phases, obj, opts, _, _, _ = collinear_stream(s, 3, [lam0, lam0], eta, weights=wts, H=H, u=u, o=o)
th1, _ = m2.simulate(phases[:1], opts[0])
y0 = (th1 - opts[-1]) / (np.mean(opts[:-1], axis=0) - opts[-1])
F, gr, _, _ = m2.grad_lam(phases, obj, opts[0])
check("E2 returning stream s = (0, 2, 1.2), lam0 = 0.3: last-phase D violates single crossing",
      not helps_terminal(gr[-1]),
      f"y0 = {np.round(y0, 3)} (not >= lam0); s* = {wts @ s:.3f}; D by 12 windows (+ = hurts) {signs(m1.windows(gr[-1], 12))}")

# =====================================================================================================
print("=" * 100)
print("E3  ramp base 0.2 -> 0.8 (increasing): does single crossing survive?")
for lab, P, beta in [("MNIST beta=0", MN, 0.0), ("CIFAR beta=0", CF, 0.0), ("MNIST beta=0.9", MN, .9),
                     ("CIFAR beta=0.9", CF, .9)]:
    eta = m1.cosine(P["R"], P["hi"], P["lo"])
    kmax = .99 * P["R"] if beta == 0 else 1000.
    ks = np.geomspace(.1, kmax, 120)
    hs = ks * (1 - beta) / (P["hi"] * P["R"])
    y = yR_sim(eta, hs, m1.ramp(P["R"]), 1.0, beta)
    i = int(np.argmin(y))
    info(f"E3 {lab}: y_R(kappa) under the ramp, y0 = 1: slowest {y[0]:.3f}, min {y[i]:.3f} at kappa {ks[i]:.2f}, "
         f"fastest (kappa {ks[-1]:.0f}) {y[-1]:.3f}  -> not monotone")
    G = kernels(eta, hs, beta)
    for base_lab, lam in [("ramp 0.2->0.8", m1.ramp(P["R"])), ("reversed ramp 0.8->0.2", m1.ramp(P["R"])[::-1].copy()),
                          ("constant 0.5", np.full(P["R"], .5))]:
        yy = yR_sim(eta, hs, lam, 1.0, beta)
        for clab, cc in [("equal c", np.ones_like(hs)), ("c ~ 1/kappa", 1 / ks)]:
            B, om = omega(G, cc, yy)
            iv = bad_intervals(om) if np.all(B > 0) else bad_intervals(om[B > 0])
            ivs = ", ".join(f"({lo:.3f}, {hi:.3f}]" for lo, hi in iv) or "empty"
            info(f"     {base_lab:24s} log-uniform spectrum, {clab:11s}: W_bad (derivative) = {ivs}, measure {measure(iv):.3f}"
                 + ("" if np.all(B > 0) else " (B > 0 steps only)"))
        if beta == 0 and base_lab != "ramp 0.2->0.8":
            check(f"E3 {lab} {base_lab}: no w violates single crossing (Thm E2)", measure(iv) < 1e-12, f"{measure(iv):.1e}")
# explicit three-direction counterexample, MNIST, beta = 0, w = 2/3
eta = m1.cosine(MN["R"], MN["hi"], MN["lo"])
ks = np.array([.5, 6., 1000.]); hs = ks / (MN["hi"] * MN["R"])
y = yR_sim(eta, hs, m1.ramp(MN["R"]), 1.0)
D = (np.ones(3) * (y - 2 / 3)) @ kernels(eta, hs)
sc = np.sign(D[np.abs(D) > 0])
check("E3 counterexample: kappa = (0.5, 6, 1000), c = 1, y0 = 1, ramp, w = 2/3 -> hurts, helps, hurts",
      (not helps_terminal(D)) and sc[0] > 0 and sc[-1] > 0,
      f"y_R = {np.round(y, 4)}; D by 12 windows {signs(m1.windows(D, 12))}; sign changes {np.count_nonzero(np.diff(sc))}")
# the same with momentum 0.9 (effective-lr kappa convention)
hs9 = ks * .1 / (MN["hi"] * MN["R"])
y9 = yR_sim(eta, hs9, m1.ramp(MN["R"]), 1.0, .9)
D9 = (np.ones(3) * (y9 - 2 / 3)) @ kernels(eta, hs9, .9)
info(f"E3 same directions with beta = 0.9: y_R = {np.round(y9, 4)}; D by 12 windows {signs(m1.windows(D9, 12))}")

# =====================================================================================================
print("=" * 100)
print("E4  multi-task streams")
# (a) exact stream, collinear drifting optima, beta = 0, same lr per phase: summed response
worst_formula = 0.0
viol = viol_sig = 0
finite_viol = 0
N = 150
for trial in range(N):
    K = int(rng.integers(3, 7))
    R = int(rng.integers(60, 200))
    eta = m1.cosine(R, 1.0, 1e-2)
    s = np.concatenate([[0.], np.cumsum(10 ** rng.uniform(-1, .5, K - 1))])
    lam0 = rng.uniform(.05, .7)
    wts = rng.dirichlet(np.ones(K))
    phases, obj, opts, H, u, o = collinear_stream(s, 6, [lam0] * (K - 1), eta, weights=wts)
    F, gr, _, _ = m2.grad_lam(phases, obj, opts[0])
    S = np.sum(gr, axis=0)
    # closed form  S(s) = - sum_i b_i M(h_i) (sigma_i - s*) G_i(s)
    hv, V = np.linalg.eigh(H)
    ui = V.T @ u
    P = persist(eta, hv)[:, 0]
    sbar = np.array([s[:k].mean() for k in range(1, K)])
    sk = s[1:]
    M = sum((sk[k] - sbar[k]) * P ** (K - 2 - k) for k in range(K - 1))
    sig = np.full(6, s[0])
    for k in range(K - 1):
        sig = yR_sim(eta, hv, np.full(R, sk[k] - lam0 * (sk[k] - sbar[k])), sig)
    sstar = wts @ s / wts.sum()
    Wt = wts.sum()
    S_cf = -(Wt * hv * ui ** 2 * M * (sig - sstar)) @ kernels(eta, hv)
    worst_formula = max(worst_formula, rel(S_cf, S))
    if np.any(np.diff(sig) < -1e-12):
        viol_sig += 1
    if not helps_terminal(S):
        viol += 1
    # finite +0.3 windows in every phase (12 windows), exact
    lams = [p.lam for p in phases]
    Wn = 12
    resp = []
    for kwin in range(Wn):
        ph2, _, _, _, _, _ = collinear_stream(s, 6, [lam0] * (K - 1), eta, weights=wts, H=H, u=u, o=o)
        for p in ph2:
            p.lam = m1.window(R, Wn, kwin, p.lam, .3)
        resp.append(obj(m2.simulate(ph2, opts[0])[0]) - F)
    finite_viol += not helps_terminal(np.array(resp))
check("E4(a) closed form S(s) = -sum_i b_i M(h_i)(sigma_i - s*) G_i(s) vs model2 costate", worst_formula < 1e-9,
      f"max rel err {worst_formula:.1e}")
check("E4(a) sigma_end nondecreasing in h (drifting targets)", viol_sig == 0, f"{viol_sig}/{N}")
check("E4(a) summed first-order response single crossing (random objective weights)", viol == 0, f"{viol}/{N}")
info(f"E4(a) finite +0.3 in the same window of every phase (12 windows): violations {finite_viol}/{N}")

# (b) streams outside (D): returning collinear and random (non-collinear) optima
for lab in ["returning collinear", "random optima"]:
    cnt = 0
    N2 = 200
    for _ in range(N2):
        K = int(rng.integers(3, 7))
        R = 150
        eta = m1.cosine(R, 1.0, 1e-2)
        lam0 = rng.uniform(.05, .7)
        if lab == "returning collinear":
            s = np.concatenate([[0., 2.], rng.uniform(0, 2, K - 2)])
            phases, obj, opts, H, u, o = collinear_stream(s, 6, [lam0] * (K - 1), eta, weights=rng.dirichlet(np.ones(K)))
        else:
            V, _ = np.linalg.qr(rng.standard_normal((6, 6)))
            H = (V * (0.999 * 10 ** rng.uniform(-4, 0, 6))) @ V.T
            opts = [rng.standard_normal(6) for _ in range(K)]
            phases, obj = m2.stream([m2.Task(H, op) for op in opts], [np.full(R, lam0)] * (K - 1), [eta] * (K - 1),
                                    weights=rng.dirichlet(np.ones(K)), beta=0.0)
        F, gr, _, _ = m2.grad_lam(phases, obj, opts[0])
        cnt += not helps_terminal(np.sum(gr, axis=0))
    info(f"E4(b) {lab} streams, beta = 0, constant base: summed response violates single crossing in {cnt}/{N2}")

# (c) boundary-sum approximation, w_k = k/(k+1)
eta = m1.cosine(MN["R"], MN["hi"], MN["lo"])
viol = 0
N = 600
for _ in range(N):
    Kb = int(rng.integers(2, 10))
    n = int(rng.integers(2, 8))
    hs = np.sort(np.geomspace(.1, 1000, 200)[rng.choice(200, n, replace=False)]) / (MN["hi"] * MN["R"])
    lam0s = rng.uniform(.05, .7, Kb)                                  # each boundary: own constant base
    y0s = lam0s + rng.uniform(0, 1, Kb)                              # own equal start >= its base
    ys = [yR_sim(eta, hs, np.full(MN["R"], lam0s[k]), y0s[k]) for k in range(Kb)]
    ci = 10 ** rng.uniform(-2, 2, n)
    gam = 10 ** rng.uniform(-1, 1, Kb)
    wk = np.arange(1, Kb + 1) / np.arange(2, Kb + 2)
    A = sum(gam[k] * ci * (ys[k] - wk[k]) for k in range(Kb))       # proportional gaps
    viol += not helps_terminal(A @ kernels(eta, hs))
check("E4(c) boundary sum, proportional gaps c_ik = gamma_k c_i, w_k = k/(k+1): single crossing", viol == 0, f"{viol}/{N}")
# non-proportional gaps: wbar_i non-monotone in h
hs = np.array([.5, 3., 1000.]) / (MN["hi"] * MN["R"])
lam0 = .7
y = yR_sim(eta, hs, np.full(MN["R"], lam0), 1.0)
wk = np.array([1 / 2, 9 / 10])                    # boundaries k = 1 and k = 9
cik = np.array([[1., 0.], [0., 1.], [1., 0.]])     # boundary 1 loads the slow and fast directions, boundary 9 the middle
A = np.sum(cik * (y[:, None] - wk[None, :]), axis=1)
D = A @ kernels(eta, hs)
check("E4(c) counterexample, non-proportional gaps (wbar = 0.5, 0.9, 0.5 across kappa = 0.5, 3, 1000), base 0.7",
      not helps_terminal(D), f"y = {np.round(y, 3)}, coefficients {np.round(A, 3)}, D by 12 windows {signs(m1.windows(D, 12))}")

# =====================================================================================================
print("=" * 100)
print("E5  momentum beta = 0.9")
cpath = os.path.join(ROOT, "pillars", "C", "THM.md")
info(f"pillar C defect bound file {cpath}: {'present' if os.path.exists(cpath) else 'NOT present'}")
beta = .9
od = (1 - np.sqrt(beta)) ** 2
for lab, P in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m1.cosine(P["R"], P["hi"], P["lo"])
    hs = np.geomspace(1e-4, 1, 300) * od / eta.max()
    G = kernels(eta, hs, beta)
    pos = bool(np.all(G > 0))
    r = G[1:] / G[:-1]
    tp2 = bool(np.all(np.diff(r, axis=1) >= -1e-10 * np.abs(r[:, 1:])))
    Pf = yR_sim(eta, hs, np.zeros(P["R"]), 1.0, beta)
    mono = bool(np.all(np.diff(Pf) < 0))
    kap_od = od / eta.max() * P["hi"] * P["R"] / (1 - beta)
    check(f"E5 {lab} overdamped grid (kappa <= {kap_od:.1f}): G > 0, adjacent TP2, free response decreasing in h",
          pos and tp2 and mono, f"pos {pos}, TP2 {tp2}, monotone {mono} (300 curvatures)")

for lab, P in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m1.cosine(P["R"], P["hi"], P["lo"])
    kap_od = od / eta.max() * P["hi"] * P["R"] / (1 - beta)
    for rlab, (klo, khi), u0s in [("overdamped", (.1, kap_od), 0.), ("calibrated kappa 1-146", (1, 146), 0.),
                                  ("kappa 1-1000", (1, 1000), 0.),
                                  ("overdamped, carried velocity u0 ~ N(0, 0.01^2)", (.1, kap_od), .01)]:
        cnt = cntw = 0
        N = 300
        for _ in range(N):
            n = int(rng.integers(2, 7))
            ks = np.exp(rng.uniform(np.log(klo), np.log(khi), n))
            hs = ks * (1 - beta) / (P["hi"] * P["R"])
            c = 10 ** rng.uniform(-2, 2, n)
            lam0 = rng.uniform(.05, .7)
            u0 = rng.normal(0, u0s, n) if u0s else 0.
            y = yR_sim(eta, hs, np.full(P["R"], lam0), 1.0, beta, u0)
            G = kernels(eta, hs, beta)
            Ds = [(c * (y - w)) @ G for w in rng.uniform(.3, .95, 6)]
            cnt += any(not helps_terminal(D) for D in Ds)
            cntw += any(not helps_terminal(m1.windows(D, 12)) for D in Ds)
        info(f"E5 {lab} beta = 0.9, y0 = 1, constant base, {rlab}: cases with a violating w {cnt}/{N} "
             f"(per step), {cntw}/{N} (summed over 12 windows)")
        if rlab == "overdamped":
            check(f"E5 {lab} overdamped: zero violations (conditional theorem applies)", cnt == 0)
# finite windows with momentum: flip set, single kappa 86 and spectrum
eta = m1.cosine(MN["R"], MN["hi"], MN["lo"])
for label, ks in [("kappa = 86", np.array([86.])), ("log-uniform kappa 0.1-1000", np.geomspace(.1, 1000, 60))]:
    hs = ks * .1 / (MN["hi"] * MN["R"])
    y = yR_sim(eta, hs, np.full(MN["R"], .3), 1.0, beta)
    G = kernels(eta, hs, beta)
    Bs, oms = omega(G, np.ones_like(hs), y)
    g = windows(G, 12)
    B, om0, tau, om = window_omega(g, np.ones_like(hs), y, .3)
    ivd = bad_intervals(oms[Bs > 0]) if np.all(Bs > 0) else None
    iv = bad_intervals(om)
    info(f"E5 MNIST beta = 0.9 base 0.3 {label}: derivative W_bad {'B>0 everywhere: ' + str([(round(a, 4), round(b, 4)) for a, b in ivd]) if ivd is not None else 'B changes sign'}; "
         f"window (delta = 0.3) W_bad = {[(round(a, 4), round(b, 4)) for a, b in iv]}, measure {measure(iv):.4f}")

# =====================================================================================================
print("=" * 100)
print("E6  probe outside the shared Hessian (model2, non-commuting H_o != H_n), start at a, constant base")
for beta in [0.0, .9]:
    for eps in [0.0, .1, .3, 1.0]:
        cnt = 0
        N = 150
        for _ in range(N):
            d = 5
            R = 150
            eta0 = .5 if beta == 0 else .05
            eta = m1.cosine(R, eta0, 1e-3)
            V, _ = np.linalg.qr(rng.standard_normal((d, d)))
            # beta = 0: eta h <= 0.45 (<= 0.9 after a relative change eps <= 1);
            # beta = 0.9: Hn inside the overdamped regime eta h <= (1 - sqrt(beta))^2
            hv = 10 ** rng.uniform(-3, 0, d) * (.9 if beta == 0 else (1 - np.sqrt(beta)) ** 2 / eta0)
            Hn = (V * hv) @ V.T
            E = rng.standard_normal((d, d)); E = (E + E.T) / 2
            Ho = Hn + eps * np.linalg.norm(Hn, 2) * E / np.linalg.norm(E, 2)
            ev = np.linalg.eigvalsh(Ho)
            if ev.min() <= 0:
                Ho = Ho + (1e-3 - ev.min()) * np.eye(d)
            a, b = rng.standard_normal(d), rng.standard_normal(d)
            phases, obj = m2.two_task(Ho, a, Hn, b, np.full(R, rng.uniform(.05, .7)), eta, rng.uniform(.3, .9), beta)
            F, (gl,), _, _ = m2.grad_lam(phases, obj, a)
            cnt += not helps_terminal(gl)
        info(f"E6 beta = {beta}, relative Hessian difference eps = {eps}: single-crossing violations {cnt}/{N}")

# =====================================================================================================
print("=" * 100)
print("REPAIRS after adversarial review (pillars/E/REVIEW.md); THM.md section 'Adversarial review and repairs'")

# R1. E1(c) Model M form needs B_k > 0: at beta = 0.9 a window mass sum can be negative.
eta = m1.cosine(MN["R"], MN["hi"], MN["lo"])
hs = np.array([3306. * .1 / (MN["hi"] * MN["R"])])
lam = np.full(MN["R"], .3)
y = yR_sim(eta, hs, lam, 1.0, .9)
g = windows(kernels(eta, hs, .9), 12)
B, om0, tau, om = window_omega(g, np.ones(1), y, .3)
kneg = int(np.argmin(B))
w = .299305
Lk = B[kneg] * (om0[kneg] - w)
Qk = g[0, kneg] ** 2
dF_exact = .5 * ((yR_sim(eta, hs, m1.window(MN["R"], 12, kneg, lam, .3), 1.0, .9)[0] - w) ** 2 - (y[0] - w) ** 2)
mm_form = 0 < w - om0[kneg] <= tau[kneg]
gen_form = 0 < -Lk <= .3 * Qk / 2
check("R1 E1(c): B_k < 0 at beta = 0.9 makes the unconditioned Model M marginality test wrong; the General form is right",
      B[kneg] < 0 and Lk < 0 and dF_exact > 0 and (not mm_form) and gen_form,
      f"window {kneg + 1}/12: B_k = g = {B[kneg]:.5f}, y_R = {y[0]:.6f}, L_k = {Lk:.2e}, exact dF_k = {dF_exact:.2e}; "
      f"Model M test (no B>0) says marginal: {mm_form}; General test says marginal: {gen_form}")
# R1b. without 'first-order terminal', 'no marginal window' does not give single crossing (E3 ramp, delta tiny)
ks = np.array([.5, 6., 1000.]); hs = ks / (MN["hi"] * MN["R"])
lam = m1.ramp(MN["R"]); y = yR_sim(eta, hs, lam, 1.0)
g = windows(kernels(eta, hs), 12)
B, om0, tau, om = window_omega(g, np.ones(3), y, 1e-4)
w = 2 / 3
nmarg = int(np.sum((w - om0 > 0) & (w - om0 <= tau)))
check("R1b E1(c): no marginal window but first-order signs not terminal -> windows not single crossing (E3 ramp, delta 1e-4)",
      nmarg == 0 and not helps_terminal(B * (om - w)), f"marginal windows {nmarg}; window signs {signs(B * (om - w))}")

# R2. E1(d): (delta/2) TV+(gbar) <= (delta/2) max g needs unimodal gbar. Counterexample inside E2's hypotheses.
lrw = np.array([.9055, .1131, .1131, .9055, .1131, .9055, .1131, .9055, .9055, .1131, .9055, .1131])
eta = np.repeat(lrw, 10)
hs = np.array([0.001621, 0.012373]); c = np.array([1.0968, 0.6162]); dl = .5835
y = yR_sim(eta, hs, np.full(120, .1764), 1.0)
g = windows(kernels(eta, hs), 12)
B, om0, tau, om = window_omega(g, c, y, dl)
iv = bad_intervals(om)
check("R2 E1(d): |W_bad| <= TV+(tau) holds but can exceed (delta/2) max g when gbar is not unimodal",
      measure(iv) <= up_variation(tau) + 1e-15 and measure(iv) > dl / 2 * g.max() and np.max(eta) * hs.max() < 1,
      f"|W_bad| = {measure(iv):.4f}, TV+(tau) = {up_variation(tau):.4f}, (delta/2) max g = {dl / 2 * g.max():.4f}")

# R3. E1(d) 'review case' parameters: the quoted (0.30000, 0.36007] uses cosine 0.01 -> 0 (floor 0), beta 0, 12 windows
for lo_, lab in [(0.0, "floor 0 (as quoted)"), (MN["lo"], "floor 1e-4 (harness)")]:
    eta = m1.cosine(1200, .01, lo_)
    h = 100 / (.01 * 1200)
    y = yR_sim(eta, [h], np.full(1200, .3), 1.0)
    g = windows(kernels(eta, [h]), 12)
    B, om0, tau, om = window_omega(g, np.ones(1), y, .3)
    iv = bad_intervals(om)
    info(f"R3 single kappa = 100, base 0.3, delta 0.3, 12 windows, cosine {lab}: W_bad = "
         + ", ".join(f"({a:.5f}, {b:.5f}]" for a, b in iv) + f"; w = 0.31001 inside: {any(a < .31001 <= b for a, b in iv)}")

# R4. E2-S Example needs equal pi (or sbar nondecreasing): unequal pi can make phase targets decrease
s = np.array([0., 1., 1.1, 1.2]); lam0 = .5
sbar = [0.0, np.mean(s[:2]), 1.0 * s[0]]         # phase 1: pool {s0}; phase 2: equal pi; phase 3: pi = (1, 0, 0)
T = [s[k + 1] + lam0 * (sbar[k] - s[k + 1]) for k in range(3)]
Teq = [s[k + 1] + lam0 * (np.mean(s[:k + 1]) - s[k + 1]) for k in range(3)]
check("R4 E2-S Example: unequal pi breaks (DS)(ii); equal pi keeps it",
      T[2] < T[1] and np.all(np.diff(Teq) > 0), f"targets unequal pi {np.round(T, 3)}, equal pi {np.round(Teq, 3)}")

# R5. E2-X(1) with c = (1, 1, 1) instead of the c used above
eta = m1.cosine(120, 1.0, .01)
hs = np.array([0.0012, 0.0718, 0.3543]); y0 = np.array([-0.395, 0.435, 0.883])
y = yR_sim(eta, hs, np.full(120, .623), y0)
D1 = (np.ones(3) * (y - .231)) @ kernels(eta, hs)
check("R5 E2-X(1) with c = (1, 1, 1): still help -> hurt", (not helps_terminal(D1)) and hurts_terminal(D1),
      f"D by 12 windows {signs(m1.windows(D1, 12))}")

# R6. E3 at beta = 0.9: bands depend on the spectrum top; reversed ramp can fail when the spectrum reaches
#     the heavy-ball stability limit (kappa_eff = 2(1+beta)R/(1-beta) for eta_0 h < 2(1+beta)).
def scan_bad(G, cc, yy, wgrid):
    bad = [w for w in wgrid if not helps_terminal((cc * (yy - w)) @ G)]
    return (min(bad), max(bad), len(bad)) if bad else None


for lab, P in [("MNIST", MN), ("CIFAR", CF)]:
    eta = m1.cosine(P["R"], P["hi"], P["lo"])
    klim = 2 * 1.9 * P["R"] / .1
    for top_lab, kmax in [("kappa_eff <= 1000", 1000.), ("kappa_eff <= 0.999 x stability limit", .999 * klim)]:
        ks = np.geomspace(.1, kmax, 120)
        hs = ks * .1 / (P["hi"] * P["R"])
        G = kernels(eta, hs, .9)
        for base_lab, lam in [("ramp 0.2->0.8", m1.ramp(P["R"])), ("reversed ramp 0.8->0.2", m1.ramp(P["R"])[::-1].copy())]:
            yy = yR_sim(eta, hs, lam, 1.0, .9)
            out = []
            for clab, cc in [("equal c", np.ones_like(hs)), ("c ~ 1/kappa", 1 / ks)]:
                r = scan_bad(G, cc, yy, np.arange(0, 1.0001, 5e-4))
                out.append(f"{clab}: " + (f"[{r[0]:.4f}, {r[1]:.4f}] ({r[2]} grid pts)" if r else "empty"))
                if lab == "MNIST" and base_lab.startswith("reversed") and clab == "equal c" and kmax > 1000:
                    rev_fail = r
            info(f"R6 E3 {lab} beta = 0.9, {top_lab} (top {kmax:.0f}), {base_lab}: violating w (grid 5e-4) " + "; ".join(out))
check("R6 E3: reversed ramp at beta = 0.9, MNIST, spectrum to the stability limit, equal c: single crossing fails",
      rev_fail is not None, f"violating w in [{rev_fail[0]:.4f}, {rev_fail[1]:.4f}]" if rev_fail else "none")

# R7. E4(b)(ii) needs y_i nonincreasing: identical y from the E3 ramp, wbar constant 2/3
eta = m1.cosine(MN["R"], MN["hi"], MN["lo"])
ks = np.array([.5, 6., 1000.]); hs = ks / (MN["hi"] * MN["R"])
y = yR_sim(eta, hs, m1.ramp(MN["R"]), 1.0)
cik = np.full((3, 2), .5); wk = np.array([2 / 3, 2 / 3])
A = np.sum(cik * (y[:, None] - wk[None, :]), axis=1)
D = A @ kernels(eta, hs)
check("R7 E4(b)(ii) without 'y_i nonincreasing': identical y across boundaries, wbar constant, not single crossing",
      not helps_terminal(D), f"y = {np.round(y, 4)}, wbar = 2/3, S by 12 windows {signs(m1.windows(D, 12))}")

print("=" * 100)
print("ALL CHECKS PASS" if OK else "SOME CHECKS FAILED")
sys.exit(0 if OK else 1)
