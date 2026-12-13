#!/usr/bin/env python3
"""Q2: which results of Sections 4.4-4.6 survive outside their hypotheses (model numerics, CPU).

  python3 src/theory/numerics/q2_counter.py src/theory/numerics/results/Q2            # skips if src/theory/numerics/results/Q2/result.json exists
  python3 src/theory/numerics/q2_counter.py --check               # implementation checks only

Units are those of src/theory/numerics/kernel.py. Direction i has per-step curvature x_{t,i} = h_i eta_t, and
G_i depends on (x_i, beta) only. With e0_i = y_free_{R,i} - w (y_free is the final position at
lambda = 0 from the start (y0_i, u0_i)):
  y_{R,i}(lam) = y_free_{R,i} + <G_i, lam>,   F(lam) = 1/2 sum_i c_i (y_{R,i}(lam) - w)^2  (+ const),
  D(s) = dF/dlam_s = sum_i c_i (y_{R,i} - w) G_i(s),   m = -D,   r_i = w - y_{R,i}.

Claims, their hypotheses as stated in the paper, and what counts as a violation. Tolerances are
relative; "tol" is 1e-9 times the max |.| of the compared quantity unless stated.

C1 nonneg: G_i(s) >= 0 for all i, s.
   Hypothesis: beta = 0 and x_{t,i} < 1 for all t, i (Prop. 4.4); for beta > 0 the overdamped regime
   x_{t,i} <= (1 - sqrt beta)^2 (Sec. 4.4: "proved in the overdamped regime").
   Violation: min_s G_i(s) < -tol for some i.
C2 single crossing (Thm 4.4): D has at most one sign change on s = 0..R-1, and that change goes from > 0 to <= 0.
   Hypothesis: C1's hypothesis, a constant base schedule lambda_t = lam0 in [0, 1), and y0_i = 1 with u0_i = 0.
   D is evaluated at the base schedule. Entries with |D| <= tol are treated as zero.
   Violation: more than one sign change, or a single change from < 0 to > 0.
C3 crossing moves later (Cor. 4.4): with base lam and lam' = lam + delta (delta > 0 a constant
   and lam' <= 1), the first step where replay helps, s_help = min{s : D(s) < -tol} (R if none),
   satisfies s_help(lam') >= s_help(lam).
   Hypothesis: as C2.
   Violation: s_help(lam') < s_help(lam). Also recorded, as secondary: D(s; lam') < D(s; lam) - tol for some s.
C4 substitutes (Prop. 4.4): for lam <= lam' and delta >= 0 (feasible in [0,1]),
   F(lam' + delta) - F(lam') >= F(lam + delta) - F(lam).
   By Thm 4.2(b) the difference is exactly sum_i c_i <G_i, lam' - lam><G_i, delta>. So a violation
   exists for some feasible (lam, lam', delta) at an interior base iff the matrix
   M = G^T C G (R x R) has a negative entry (take impulses at s and s').
   Hypothesis: G_i(s) >= 0 for all i, s (checked numerically, tolerance as C1).
   Violation: min_{s,s'} M(s,s') < -1e-9 max|M|. The worst pair is re-verified by evaluating F directly.
C5 late but not last (Thm 4.5): let lam* minimize F over P_B = {lam in [0,1]^R : sum lam = B},
   m* = m(.; lam*), and N = #{s : m*(s) > m*(R-1)} (counted with margin 1e-6 max|m*|).
   If 0 < B <= N, every optimum has lam*_{R-1} = 0.
   Hypothesis: none beyond the model (theorem), i.e. B <= N.
   Budget B = 1 in the search.
   N is counted from the solver's m with certified error bars: |r_i - r*_i| <= sqrt(2 gap / c_i).
   Violation (theorem; "weak"): the solver's optimum (Frank-Wolfe gap <= 1e-9 S) has lam_{R-1} > 1e-3.
   Consequence tested outside the N condition (Sec. 4.5: "the best use of a small budget ... is a
   block that ends before the task does"):
   - strong violation: forcing lam_{R-1} = 0 raises the optimal F by more than 1e-7 S (certified
     with both Frank-Wolfe gaps), i.e. no optimum leaves the last step empty;
   - weak violation as above, recorded everywhere.
   Recorded per violation: whether beta <= x_{R-1,i} for some direction i.
   Registered claim to confirm: no strong violation when beta > x_{R-1,i} for every direction i.
C6 end block (Prop. 4.5 with Thm 4.5(c)): under a constant or increasing learning rate, the end
   block EB = (0, ..., 0, theta, 1, ..., 1) (floor(B) ones, theta = B - floor B) is optimal over P_B.
   Hypothesis: beta = 0, x_{t,i} < 1, lr constant or increasing, and r*_i > 1e-6 for all i
   ("budget too small to overshoot"; then m* is strictly increasing and EB is the unique optimum).
   Applies to instances with a constant or increasing lr only.
   Budget B = R * U(0.02, 0.5).
   Violation: F(EB) > F(lam*) + 1e-7 S, with lam* a certified optimum. This cannot fire falsely,
   since F(lam*) >= F*.
   Recorded per violation: min_i r*_i.
   Registered claim to confirm: no violation when r*_i > 1e-6 for all i (any beta, any stable x,
   lr constant or increasing).
C7 near-equivalence (Thm 4.6): for p, q with sum p = sum q and A(s) = sum_{r<=s} (p_r - q_r):
   (a) |<G_i, p - q>| <= rho_i <= TV(G_i) max_s |A(s)|, for every i;
   (b) |E(p) - E(q)| <= sum_i c_i (|e_i(q)| rho_i + rho_i^2 / 2).
   Hypothesis: none (identities). Violation: either inequality fails by more than 1e-9 relative.
C8 near-equivalence with T_i <= 2 max G_i (Cor. 4.6 practical form):
   |E(p) - E(q)| <= sum_i c_i (|e_i(q)| T_i eps + T_i^2 eps^2 / 2), T_i = 2 max(max_s G_i, 0), eps = max_s |A(s)|.
   Hypothesis: every G_i is nonnegative and unimodal.
   Violation: the inequality fails by more than 1e-9 relative.
   For C7 and C8, q is the base schedule and p is the projection onto
   {[0,1]^R, sum = sum q} of q + alpha * pattern, with alpha in {.05, .1, .2, .3} and pattern
   sin(2 pi f u + phi), f in {1, 2, 4, 8}, or white noise. Four draws per instance; an instance
   violates if any draw does.

S (scale) = 1/2 sum_i c_i (|e0_i| + sum_s |G_i(s)|)^2, an upper bound on F over [0,1]^R.
Instances whose QP certificate (Frank-Wolfe gap <= 1e-9 S) is not reached within the iteration
limit are counted as unresolved for C5/C6 and excluded from their rates.
"""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kernel import kernel, lr_shape, sign_changes, simulate

SEED = 2859035451                      # fresh index 62
RS = [20, 50, 100, 200]
KS = [2, 5, 20]
BETAS = [0.0, 0.5, 0.9, 0.99]
SCHEDS = ['cosine0', 'cosine_floor', 'step', 'constant', 'warmup', 'increasing']
N_SEARCH = 8000
N_CHECK = 3000
GAP_TOL = 1e-9
TOLF = 1e-7
LAST_TOL = 1e-3
RT = 1e-9


# ---------------------------------------------------------------- instances
def sched_shape(name, R, eps):
    if name == 'cosine0':
        return lr_shape('cosine', R, 0.0)
    if name == 'cosine_floor':
        return lr_shape('cosine', R, eps)
    if name == 'warmup':
        return lr_shape('warmup', R, 0.0)
    return lr_shape(name, R)


def gen_instance(part, i, region=None):
    """part 0: search; part 1: hypothesis checks (region-targeted). Every draw comes from
    default_rng([SEED, part, i]) in a fixed order, so (part, i, region) reproduces the instance."""
    g = np.random.default_rng([SEED, part, i])
    k = int(g.choice(KS)); R = int(g.choice(RS if region is None else RS[:3]))
    beta = float(g.choice(BETAS)); sched = str(g.choice(SCHEDS)); eps = float(10 ** g.uniform(-3, -1))
    y0mode = str(g.choice(['old', 'random'])); base = str(g.choice(['constant', 'ramp']))
    lam0 = float(g.uniform(0, .95)); lo = float(g.uniform(0, .5)); hi = float(g.uniform(lo, .95))
    w = float(g.uniform(.05, .95))
    xm = 10 ** g.uniform(-3, np.log10(.98 * 2 * (1 + beta)), k)
    if region in ('nonneg', 'eb'):
        if region == 'eb':
            beta = 0.0; sched = str(g.choice(['constant', 'increasing']))
        if region == 'nonneg':
            base, y0mode = 'constant', 'old'
        xm = 10 ** g.uniform(-3, np.log10(.999), k) if beta == 0 else (1 - np.sqrt(beta)) ** 2 * 10 ** g.uniform(-2, 0, k)
    c = xm * g.normal(size=k) ** 2 + 1e-12
    y0 = np.ones(k) if y0mode == 'old' else g.uniform(-.5, 1.5, k)
    u0 = np.zeros(k) if y0mode == 'old' else g.uniform(-.2, .2, k)
    B_eb = float(R * g.uniform(.02, .5))
    delta_frac = float(g.uniform(.05, 1))
    draws = [(float(g.choice([.05, .1, .2, .3])), str(g.choice(['sin1', 'sin2', 'sin4', 'sin8', 'white'])),
              float(g.uniform(0, 2 * np.pi)), int(g.integers(2 ** 31))) for _ in range(4)]
    if region == 'eb':      # aim at "budget too small to overshoot": start at the old optimum, small B, high w
        y0mode = 'old'; y0 = np.ones(k); u0 = np.zeros(k)
        w = float(g.uniform(.5, .95)); B_eb = float(R * g.uniform(.02, .2))
    return dict(part=part, idx=i, region=region, k=k, R=R, beta=beta, sched=sched, eps=eps, y0mode=y0mode, base=base,
                lam0=lam0, lo=lo, hi=hi, w=w, xm=xm.tolist(), c=c.tolist(), y0=y0.tolist(), u0=u0.tolist(),
                B_eb=B_eb, delta_frac=delta_frac, draws=draws)


def materialize(p):
    R, k = p['R'], p['k']
    shape = sched_shape(p['sched'], R, p['eps'])
    x = np.asarray(p['xm'])[:, None] * (shape / shape.max())[None, :]
    G = kernel(x, p['beta'])
    yfree = np.array([simulate(x[i], p['beta'], np.zeros((1, R)), p['y0'][i], p['u0'][i])[0] for i in range(k)])
    base = np.full(R, p['lam0']) if p['base'] == 'constant' else p['lo'] + (p['hi'] - p['lo']) * np.arange(R) / (R - 1)
    return x, G, yfree, base


# ---------------------------------------------------------------- batched QP over P_B with box [0, U]
def project(v, Lb, U, B):
    """Euclidean projection of each row of v onto {Lb <= lam <= U, sum lam = B}."""
    lo = (v - U).min(1) - 1.0
    hi = (v - Lb).max(1) + 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        big = np.clip(v - mid[:, None], Lb, U).sum(1) > B
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    tau = (lo + hi) / 2
    lam = np.clip(v - tau[:, None], Lb, U)
    d = v - tau[:, None]
    na = ((d > Lb) & (d < U)).sum(1)
    corr = np.where(na > 0, (lam.sum(1) - B) / np.maximum(na, 1), 0.0)
    return np.clip(v - (tau + corr)[:, None], Lb, U)


def lmo(g, Lb, U, B):
    """argmin <g, s> over {Lb <= s <= U, sum s = B}: start at Lb, fill capacity at the smallest g first."""
    o = np.argsort(g, axis=1)
    cap = np.take_along_axis(U - Lb, o, 1)
    rem = B - Lb.sum(1)
    before = np.cumsum(cap, 1) - cap
    ss = np.clip(rem[:, None] - before, 0, cap)
    s = np.empty_like(ss); np.put_along_axis(s, o, ss, 1)
    return s + Lb


def fval(G, c, e0, lam):
    e = e0 + np.einsum('nkr,nr->nk', G, lam)
    return 0.5 * (c * e * e).sum(1), np.einsum('nkr,nk->nr', G, c * e)


def fw_gap(G, c, e0, lam, Lb, U, B):
    F, g = fval(G, c, e0, lam)
    return F, np.einsum('nr,nr->n', g, lam - lmo(g, Lb, U, B))


def solve_qp(G, c, e0, B, Lb, U, S, init=None, maxit=6000, check=100):
    """FISTA with adaptive restart on {Lb <= lam <= U, sum = B}. Stops per instance once the
    Frank-Wolfe gap (an upper bound on F - F*) is <= GAP_TOL * S. Returns (lam, F, gap)."""
    n, k, R = G.shape
    Gs = np.sqrt(c)[:, :, None] * G
    Lc = np.linalg.eigvalsh(Gs @ Gs.transpose(0, 2, 1))[:, -1] + 1e-300
    lam = project(np.zeros((n, R)) if init is None else init, Lb, U, B)
    out = lam.copy()
    act = np.arange(n)
    y = lam.copy(); t = np.ones(n)
    for it in range(1, maxit + 1):
        a = act
        _, g = fval(G[a], c[a], e0[a], y)
        new = project(y - g / Lc[a, None], Lb[a], U[a], B[a])
        restart = np.einsum('nr,nr->n', g, new - lam) > 0
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        mom = np.where(restart, 0.0, (t - 1) / tn)
        y = new + mom[:, None] * (new - lam)
        t = np.where(restart, 1.0, tn)
        lam = new
        if it % check == 0 or it == maxit:
            out[a] = lam
            _, gap = fw_gap(G[a], c[a], e0[a], lam, Lb[a], U[a], B[a])
            keep = gap > GAP_TOL * S[a]
            if not keep.any():
                break
            act, lam, y, t = a[keep], lam[keep], y[keep], t[keep]
    F, gap = fw_gap(G, c, e0, out, Lb, U, B)
    return out, F, gap


def end_block(R, B):
    lam = np.zeros(R); nf = int(np.floor(B + 1e-12))
    if nf:
        lam[R - nf:] = 1.0
    if nf < R:
        lam[R - nf - 1] = B - nf
    return lam


# ---------------------------------------------------------------- non-QP claims
def unimodal(Gi):
    d = np.diff(Gi); tol = 1e-12 * np.max(np.abs(Gi))
    neg = np.flatnonzero(d < -tol)
    return bool(len(neg) == 0 or not np.any(d[neg[0]:] > tol))


def D_of(G, c, yfree, w, lam):
    yR = yfree + G @ lam
    return (c * (yR - w)) @ G


def first_help(D):
    tol = RT * np.max(np.abs(D))
    idx = np.flatnonzero(D < -tol)
    return int(idx[0]) if len(idx) else len(D)


def crossing_info(D):
    tol = RT * np.max(np.abs(D))
    s = np.where(np.abs(D) <= tol, 0, np.sign(D)); nz = s[s != 0]
    ch = int(np.sum(nz[1:] != nz[:-1])) if len(nz) else 0
    up = ch == 1 and nz[0] < 0
    return ch, bool(ch > 1 or up)


def perturbation(q, draw):
    alpha, pat, phi, sd = draw
    R = len(q); u = np.arange(R) / (R - 1)
    z = np.random.default_rng(sd).normal(size=R) if pat == 'white' else np.sin(2 * np.pi * int(pat[3:]) * u + phi)
    return project((q + alpha * z)[None], np.zeros((1, R)), np.ones((1, R)), np.array([q.sum()]))[0]


def nonqp_claims(p, x, G, yfree, base):
    k, R, beta, w = p['k'], p['R'], p['beta'], p['w']
    c = np.asarray(p['c']); out = {}
    xmax = x.max()
    hyp_nonneg = (beta == 0 and xmax < 1) or (beta > 0 and xmax <= (1 - np.sqrt(beta)) ** 2)
    ming = [G[i].min() / np.max(np.abs(G[i])) for i in range(k)]
    nonneg = all(m >= -RT for m in ming)
    out['C1'] = dict(hyp=bool(hyp_nonneg), viol=not nonneg, min_rel_G=float(min(ming)))
    hyp_sc = bool(hyp_nonneg and p['base'] == 'constant' and p['y0mode'] == 'old')
    D = D_of(G, c, yfree, w, base)
    ch, bad = crossing_info(D)
    out['C2'] = dict(hyp=hyp_sc, viol=bad, sign_changes=ch)
    delta = p['delta_frac'] * (1 - base.max())
    D2 = D_of(G, c, yfree, w, base + delta)
    s1, s2 = first_help(D), first_help(D2)
    dmono = bool(np.any(D2 < D - RT * max(np.max(np.abs(D)), np.max(np.abs(D2)))))
    out['C3'] = dict(hyp=hyp_sc, viol=bool(s2 < s1), s_help=s1, s_help_more=s2, delta=float(delta), D_not_monotone=dmono)
    M = (G * c[:, None]).T @ G
    j = np.unravel_index(np.argmin(M), M.shape)
    bad4 = bool(M[j] < -RT * np.max(np.abs(M)))
    if bad4:   # re-verify by evaluating F with impulses at the worst pair, at an interior base
        a = 0.2; lam = np.full(R, .5); lp = lam.copy(); lp[j[0]] += a; dl = np.zeros(R); dl[j[1]] += a
        Fn = lambda l: 0.5 * np.sum(c * (yfree + G @ l - w) ** 2)
        lhs = (Fn(lp + dl) - Fn(lp)) - (Fn(lam + dl) - Fn(lam))
        assert np.isclose(lhs, a * a * M[j], rtol=1e-4, atol=1e-14 * max(1.0, np.max(np.abs(M)))), (lhs, a * a * M[j])
    out['C4'] = dict(hyp=bool(nonneg), viol=bad4, min_rel_M=float(M[j] / np.max(np.abs(M))), pair=[int(j[0]), int(j[1])])
    q = base; eq = yfree + G @ q - w
    hyp8 = bool(nonneg and all(unimodal(G[i]) for i in range(k)))
    v7 = v8 = False; worst8 = 0.0
    for draw in p['draws']:
        pp = perturbation(q, draw)
        assert abs(pp.sum() - q.sum()) < 1e-9 * max(1, q.sum())
        A = np.cumsum(pp - q); eps_ = np.max(np.abs(A))
        dG = np.abs(G[:, :-1] - G[:, 1:])
        rho = dG @ np.abs(A[:-1]); tv = dG.sum(1)
        ip = G @ (pp - q)
        v7 |= bool(np.any(np.abs(ip) > rho * (1 + RT) + 1e-15) or np.any(rho > tv * eps_ * (1 + RT) + 1e-15))
        dE = abs(0.5 * np.sum(c * (eq + ip) ** 2) - 0.5 * np.sum(c * eq ** 2))
        b7 = np.sum(c * (np.abs(eq) * rho + 0.5 * rho ** 2))
        v7 |= bool(dE > b7 * (1 + RT) + 1e-15)
        T = 2 * np.maximum(G.max(1), 0)
        b8 = np.sum(c * (np.abs(eq) * T * eps_ + 0.5 * (T * eps_) ** 2))
        if dE > b8 * (1 + RT) + 1e-15:
            v8 = True; worst8 = max(worst8, dE / max(b8, 1e-300))
    out['C7'] = dict(hyp=True, viol=v7)
    out['C8'] = dict(hyp=hyp8, viol=v8, worst_ratio=float(worst8))
    return out


# ---------------------------------------------------------------- driver
def scale(c, e0, G):
    return 0.5 * np.sum(c * (np.abs(e0) + np.abs(G).sum(2)) ** 2, axis=1)


def evaluate(insts):
    """insts: list of param dicts. Returns per-instance records with claim outcomes."""
    recs = []
    groups = {}
    for p in insts:
        groups.setdefault(p['R'], []).append(p)
    for R, ps in sorted(groups.items()):
        mats = [materialize(p) for p in ps]
        kmax = max(p['k'] for p in ps)
        n = len(ps)
        Gb = np.zeros((n, kmax, R)); cb = np.zeros((n, kmax)); e0b = np.zeros((n, kmax))
        for j, (p, (x, G, yfree, base)) in enumerate(zip(ps, mats)):
            Gb[j, :p['k']] = G; cb[j, :p['k']] = p['c']; e0b[j, :p['k']] = yfree - p['w']
        S = scale(cb, e0b, Gb)
        rs = []
        for p, (x, G, yfree, base) in zip(ps, mats):
            r = dict(part=p['part'], idx=p['idx'], region=p['region'], k=p['k'], R=R, beta=p['beta'], sched=p['sched'],
                     y0mode=p['y0mode'], base=p['base'])
            r.update(nonqp_claims(p, x, G, yfree, base)); rs.append(r)
        # C5: B = 1. Two QPs: full P_B, and the last step forced to 0.
        one, zero = np.ones((n, R)), np.zeros((n, R)); B = np.ones(n)
        lam1, F1, g1 = solve_qp(Gb, cb, e0b, B, zero, one, S)
        Uz = one.copy(); Uz[:, -1] = 0
        lamz, Fz, gz = solve_qp(Gb, cb, e0b, B, zero, Uz, S, init=lam1)
        tol = TOLF * S
        Flo = F1 - g1; Fhi = np.minimum(F1, Fz)
        strong_v = Fz - gz > Fhi + tol; strong_n = Fz - Flo <= tol
        ok1 = g1 <= GAP_TOL * S
        weak_v = ok1 & (lam1[:, -1] > LAST_TOL); weak_n = ok1 & ~weak_v
        for j, (p, (x, G, yfree, base)) in enumerate(zip(ps, mats)):
            c = np.asarray(p['c'])
            r1 = p['w'] - (yfree + G @ lam1[j]); dr = np.sqrt(2 * max(g1[j], 0) / c)
            m = (c * r1) @ G; err = (c * dr) @ np.abs(G)
            Nlo = int(np.sum(m - err > m[-1] + err[-1] + 1e-12 * np.max(np.abs(m))))
            some_low = bool(np.any(p['beta'] <= x[:, -1]))
            rs[j]['C5'] = dict(hyp=bool(Nlo >= 1), resolved=bool((weak_v[j] or weak_n[j]) and (strong_v[j] or strong_n[j])),
                               viol=bool(weak_v[j]), strong=bool(strong_v[j]), N_lower=Nlo, lam_last=float(lam1[j, -1]),
                               cost_zero=float((Fz[j] - F1[j]) / S[j]), beta_le_xlast_some=some_low, claim_region=not some_low,
                               strong_resolved=bool(strong_v[j] or strong_n[j]))
        # C6: constant / increasing lr only. Certificate at EB first; QP only where EB is not certified optimal.
        sel = np.array([p['sched'] in ('constant', 'increasing') for p in ps])
        if sel.any():
            s_ = np.flatnonzero(sel); ns = len(s_)
            Be = np.array([ps[j]['B_eb'] for j in s_])
            EB = np.stack([end_block(R, b) for b in Be])
            o6, z6 = np.ones((ns, R)), np.zeros((ns, R))
            Feb, geb = fw_gap(Gb[s_], cb[s_], e0b[s_], EB, z6, o6, Be)
            need = geb > TOLF * S[s_]
            lam6, F6, g6 = EB.copy(), Feb.copy(), geb.copy()
            if need.any():
                q_ = np.flatnonzero(need)
                lam6[q_], F6[q_], g6[q_] = solve_qp(Gb[s_][q_], cb[s_][q_], e0b[s_][q_], Be[q_], z6[q_], o6[q_], S[s_][q_], init=EB[q_])
            for a, j in enumerate(s_):
                p = ps[j]; x, G, yfree, base = mats[j]; c = np.asarray(p['c'])
                tl = TOLF * S[j]
                v_ = Feb[a] > F6[a] + tl
                n_ = Feb[a] - (F6[a] - g6[a]) <= tl
                rst = p['w'] - (yfree + G @ lam6[a]); dr = np.sqrt(2 * max(g6[a], 0) / c)
                rlo, rhi = (rst - dr).min(), (rst + dr).min()
                region = rlo > 1e-6; region_known = region or rhi <= 1e-6
                hyp = bool(p['beta'] == 0 and x.max() < 1 and region)
                rs[j]['C6'] = dict(hyp=hyp, resolved=bool((v_ or n_) and region_known), viol=bool(v_), min_r=float(rst.min()),
                                   B=float(Be[a]), claim_region=bool(region), eb_certified=bool(not need[a]))
        recs += rs
    return recs


CLAIMS = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8']


def check_implementation():
    # (i) multi-direction y_R(lam) = y_free + G lam against direct simulation, random starts and schedules
    for i in range(50):
        p = gen_instance(9, i); x, G, yfree, base = materialize(p)
        lam = np.random.default_rng(i).uniform(0, 1, p['R'])
        for d in range(p['k']):
            y = simulate(x[d], p['beta'], lam[None], p['y0'][d], p['u0'][d])[0]
            assert abs(y - (yfree[d] + G[d] @ lam)) <= 1e-9 * (1 + abs(y)), (i, d)
    # (ii) QP solver: certified optimum agrees with scipy SLSQP on small instances
    from scipy.optimize import minimize
    for i in range(20):
        p = gen_instance(8, i); p['R'] = 20; x, G, yfree, base = materialize(p)
        c = np.asarray(p['c']); e0 = yfree - p['w']; S = scale(c[None], e0[None], G[None])
        B = 3.3
        lam, F, gap = solve_qp(G[None], c[None], e0[None], np.array([B]), np.zeros((1, 20)), np.ones((1, 20)), S, maxit=200000)
        assert gap[0] <= GAP_TOL * S[0], gap
        f = lambda l: 0.5 * np.sum(c * (e0 + G @ l) ** 2)
        r = minimize(f, np.full(20, B / 20), bounds=[(0, 1)] * 20, constraints=[dict(type='eq', fun=lambda l: l.sum() - B)],
                     method='SLSQP', options=dict(ftol=1e-15, maxiter=2000))
        assert F[0] <= r.fun + 1e-7 * S[0], (F[0], r.fun)
    # (iii) under the paper's hypotheses every claim has zero violations
    regions = ['nonneg', 'eb', None]
    insts = [gen_instance(1, i, regions[i % 3]) for i in range(N_CHECK)]
    recs = evaluate(insts)
    report = {}
    for cl in CLAIMS:
        hyp = [r for r in recs if cl in r and r[cl]['hyp']]
        v = [r for r in hyp if r[cl]['viol']]
        report[cl] = dict(in_hypothesis=len(hyp), violations=len(v))
        assert len(hyp) >= 100, (cl, len(hyp))
        assert not v, (cl, v[:3])
    return report


def tabulate(recs, cl):
    app = [r for r in recs if cl in r and r[cl].get('resolved', True)]
    factors = ['k', 'R', 'beta', 'sched', 'y0mode', 'base']
    rate = lambda rs: dict(n=len(rs), violations=int(sum(r[cl]['viol'] for r in rs)),
                           rate=float(np.mean([r[cl]['viol'] for r in rs])) if rs else None)
    out = dict(all=rate(app), in_hypothesis=rate([r for r in app if r[cl]['hyp']]),
               outside_hypothesis=rate([r for r in app if not r[cl]['hyp']]),
               unresolved=int(sum(1 for r in recs if cl in r and not r[cl].get('resolved', True))))
    out['by'] = {f: {str(v): rate([r for r in app if r[f] == v]) for v in sorted({r[f] for r in app}, key=str)} for f in factors}
    viol = sorted([r for r in app if r[cl]['viol']], key=lambda r: (r['k'], r['R'], r['idx']))
    if viol:
        r = viol[0]
        out['smallest_counterexample'] = dict(instance=gen_instance(r['part'], r['idx'], r['region']), outcome=r[cl])
    if cl == 'C5':
        allc = [r for r in recs if cl in r]
        reg = [r for r in allc if r[cl]['claim_region'] and r[cl]['strong_resolved']]
        out['registered_claim'] = dict(region='beta > x_{R-1,i} for every i', n=len(reg),
                                       unresolved=int(sum(1 for r in allc if r[cl]['claim_region'] and not r[cl]['strong_resolved'])),
                                       strong_violations=int(sum(r[cl]['strong'] for r in reg)),
                                       weak_violations=int(sum(r[cl]['viol'] for r in reg)))
        out['strong_all'] = dict(n=int(sum(r[cl]['strong_resolved'] for r in allc)), violations=int(sum(r[cl]['strong'] for r in allc)))
        out['theorem_B_le_N'] = rate([r for r in app if r[cl]['hyp']])
        vv = [r for r in app if r[cl]['viol']]
        out['violations_with_beta_le_xlast_some'] = int(sum(r[cl]['beta_le_xlast_some'] for r in vv))
        sv = sorted([r for r in reg if r[cl]['strong']], key=lambda r: (r['k'], r['R'], r['idx']))
        if sv:
            out['registered_claim']['smallest_counterexample'] = dict(instance=gen_instance(sv[0]['part'], sv[0]['idx'], sv[0]['region']), outcome=sv[0][cl])
    if cl == 'C6':
        reg = [r for r in app if r[cl]['claim_region']]
        out['registered_claim'] = dict(region='r*_i > 1e-6 for every i (lr constant or increasing)', n=len(reg),
                                       violations=int(sum(r[cl]['viol'] for r in reg)),
                                       by_beta={str(b): int(sum(r[cl]['viol'] for r in reg if r['beta'] == b)) for b in BETAS})
        out['violation_min_r'] = [r[cl]['min_r'] for r in app if r[cl]['viol']][:2000]
        sv = sorted([r for r in reg if r[cl]['viol']], key=lambda r: (r['k'], r['R'], r['idx']))
        if sv:
            out['registered_claim']['smallest_counterexample'] = dict(instance=gen_instance(sv[0]['part'], sv[0]['idx'], sv[0]['region']), outcome=sv[0][cl])
    return out


def main(outdir, n=N_SEARCH):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        print('exists, skipping'); return
    t0 = time.time()
    chk = check_implementation()
    print('implementation checks passed', chk, f'{time.time() - t0:.0f}s', flush=True)
    recs = evaluate([gen_instance(0, i) for i in range(n)])
    res = dict(id='Q2', seed=SEED, n_search=n, R_values=RS, k_values=KS, betas=BETAS, schedules=SCHEDS,
               checks_under_hypotheses=chk, claims={cl: tabulate(recs, cl) for cl in CLAIMS}, seconds=time.time() - t0)
    with gzip.open(out / 'instances.jsonl.gz', 'wt') as fh:
        for r in recs:
            fh.write(json.dumps(r) + '\n')
    (out / 'result.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({cl: res['claims'][cl]['all'] for cl in CLAIMS}))


if __name__ == '__main__':
    if sys.argv[1] == '--check':
        print(check_implementation())
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else N_SEARCH)
