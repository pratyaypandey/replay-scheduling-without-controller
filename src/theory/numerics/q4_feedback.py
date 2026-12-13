#!/usr/bin/env python3
"""Q4: how tight is the feedback bound of Section 4.7 (noisy model (5), Monte Carlo).

  python3 src/theory/numerics/q4_feedback.py src/theory/numerics/results/Q4 [--workers 8]    # skips if src/theory/numerics/results/Q4/result.json exists

Coordinates (paper 4.7): x_R = y_R - w = f - w + sum_s g_s o (lam_s + xi_s), loss E^ = 1/2 ||C^{1/2} x_R||^2,
xi_{t,i} ~ N(0, rho / (b c_i)) independent over i and t. g_s = (G_1(s), ..., G_k(s)), G exact (Theorem 4.2).

Controllers, on common random numbers:
  open loop  lam* = argmin_{lam in K} E(lam), K = {lam in [0,1]^R : sum lam = B}; expected loss E(lam*) + T.
  CE         at each step t, re-solve min_{lam in K_t(B_t)} 1/2 ||C^{1/2}(x_t + Gamma_t lam)||^2 from the
             current predicted residual x_t (it has seen xi_0..xi_{t-1}, not xi_t) and apply the first entry.
             Ties among optimal plans are broken toward the previous plan: each re-solve minimizes
             the objective + (DELTA/2) ||lam - p_prev||^2 (proximal tie-break, DELTA tiny), solved exactly
             by Newton's method on the (k+1)-dimensional convex dual. At rho = 0 this reproduces lam*.
Bound: T = 1/2 sum_t tr S_t, S_t = diag(rho G_i(t)^2 / b); U = 1/2 sum_t tr((I - Pi_{t+1}) S_t),
       Pi_{t+1} the projector onto V_{t+1} = span{C^{1/2}(g_s - g_s') : s, s' >= t+1}; N = T - U.
Prediction: gain = E[loss(open loop)] - E[loss(CE)] <= N in every setting.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kernel import kernel, lr_shape, simulate, stable

SEED = 1787707567           # fresh index 63
R, EPS = 200, 1e-2          # steps per task; cosine with the Rot-5 floor (eta_min / eta_0 = 1e-4 / 1e-2)
PATHS, CHUNK = 10_000, 2_500
DELTA = 1e-6                # proximal tie-break weight (suboptimality certified per re-solve)
KS = [1, 5]
RHO_B = [1e-3, 1e-2, 1e-1]
BETAS = [0.0, 0.9]
REGIMES = {                 # name: (w, B / R)
    'reachable': (0.5, 0.5),    # target reachable for every direction; open-loop optimum interior, E* ~ 0
    'box_binds': (0.95, 0.2),   # target unreachable with 20% budget; optimum on the box boundary
}


def instance(k, beta, w, Bf):
    """Kernels and free response. k = 1: kappa_eff = 100; k = 5: kappa_eff log-spaced in [10, 300] (300 keeps
    beta = 0 stable at R = 200).
    kappa_eff = h eta_0 R / (1 - beta); c_i = 1; start at the old optimum y0 = 1, u0 = 0."""
    kap = np.array([100.0]) if k == 1 else np.logspace(1, np.log10(300), 5)
    shape = lr_shape('cosine', R, EPS)
    X = kap[:, None] * (1 - beta) / R * shape[None, :]
    assert stable(X, np.full(k, beta)).all()
    G = kernel(X, beta)                                           # k x R
    f = np.array([simulate(X[i], beta, np.zeros((1, R)), 1.0, 0.0)[0] for i in range(k)])
    return dict(k=k, beta=beta, w=w, B=Bf * R, kappa_eff=kap, X=X, G=G, f=f, c=np.ones(k))


def bound(inst, rho_b, rtol=1e-10):
    G, c = inst['G'], inst['c']
    k = len(c); sc = np.sqrt(c)
    T = U = 0.0
    S2 = np.zeros((k, k)); s1 = np.zeros(k); n = 0
    for t in range(R - 1, -1, -1):
        St = np.diag(rho_b * G[:, t] ** 2)                       # weighted covariance of omega_t
        Pi = np.zeros((k, k))
        if n >= 2:                                                # differences need two remaining columns
            M = S2 - np.outer(s1, s1) / n
            M = sc[:, None] * M * sc[None, :]
            ev, Uv = np.linalg.eigh((M + M.T) / 2)
            keep = ev > rtol * max(ev.max(), 1e-300)
            Pi = Uv[:, keep] @ Uv[:, keep].T
        T += 0.5 * np.trace(St); U += 0.5 * np.trace((np.eye(k) - Pi) @ St)
        g = G[:, t]; S2 += np.outer(g, g); s1 += g; n += 1
    return T, U, T - U


def nu_solve(zb, B, nu0=None, iters=200):
    """nu with sum_j clip(zb_j - nu, 0, 1) = B, row-wise; safeguarded Newton on a monotone piecewise-linear map."""
    lo = zb.min(1) - 1.0; hi = zb.max(1)
    nu = np.clip(nu0, lo, hi) if nu0 is not None else (lo + hi) / 2
    tolS = 1e-12 * (1 + B) + 1e-15 * zb.shape[1] * np.abs(zb).max(1)
    for _ in range(iters):
        z = zb - nu[:, None]
        S = np.clip(z, 0, 1).sum(1)
        done = np.abs(S - B) <= tolS
        if done.all():
            break
        lo = np.where(S > B, nu, lo); hi = np.where(S > B, hi, nu)
        nF = ((z > 0) & (z < 1)).sum(1)
        cand = nu + (S - B) / np.maximum(nF, 1)
        bad = (nF == 0) | (cand <= lo) | (cand >= hi)
        nu = np.where(done, nu, np.where(bad, (lo + hi) / 2, cand))
    assert np.all(np.abs(np.clip(zb - nu[:, None], 0, 1).sum(1) - B) <= 10 * tolS)
    return nu


def fw_gap(a, M, lam, B):
    """Frank-Wolfe gap of 1/2 ||a + M lam||^2 over K at feasible lam: rigorous bound on its suboptimality."""
    g = (a + lam @ M.T) @ M
    gs = np.sort(g, 1)
    n = g.shape[1]; nf = np.floor(B + 1e-12).astype(int)
    idx = np.arange(n)[None, :]
    wts = np.where(idx < nf[:, None], 1.0, np.where(idx == nf[:, None], (B - nf)[:, None], 0.0))
    return np.sum(g * lam, 1) - np.sum(gs * wts, 1)


def prox_qp(a, M, p, B, yv=None, nu=None, iters=100, tol=0.0):
    """Rows independent. Re-solve min_{lam in K(B)} E(lam) = 1/2 ||a + M lam||^2, ties broken toward p.
    Dual of E + DELTA/2 ||lam - p||^2 in yh = y / DELTA: lam(yh) = clip(p - M^T yh - nu(yh), 0, 1) with nu(yh)
    solved exactly so that sum lam = B (every iterate feasible). Newton on the convex reduced dual
    Psi(yh) = DELTA/2 |yh|^2 - a.yh + sum H(p - M^T yh - nu) + B nu, grad Psi = DELTA yh - a - M lam,
    with Armijo backtracking on Psi (the Newton direction is a descent direction: J is positive definite).
    Only rows still active are updated. Stops a row when cert <= max(tol, 1e-13 + 1e-9 E(lam)), when its gradient
    vanishes, or when no step is accepted (precision floor).
    Returns cert = min(Frank-Wolfe gap, E(lam)) >= E(lam) - E* (E* >= 0), per row."""
    P, k = a.shape
    H = lambda z: np.where(z < 0, 0.0, np.where(z > 1, z - 0.5, 0.5 * z * z)).sum(1)

    def evaluate(yv, nu0, a, p, B):
        nu = nu_solve(p - yv @ M, B, nu0)
        z = p - yv @ M - nu[:, None]
        lam = np.clip(z, 0, 1)
        psi = 0.5 * DELTA * np.sum(yv * yv, 1) - np.sum(a * yv, 1) + H(z) + B * nu
        return nu, z, lam, psi, DELTA * yv - a - lam @ M.T

    def cert(a, lam, B):
        return np.minimum(fw_gap(a, M, lam, B), 0.5 * np.sum((a + lam @ M.T) ** 2, 1))

    yv = np.zeros((P, k)) if yv is None else yv.copy()
    nu, z, lam, psi, g1 = evaluate(yv, nu, a, p, B)
    cc = cert(a, lam, B)
    stalled = np.zeros(P, bool)
    it = 0
    for it in range(iters):
        active = ((cc > np.maximum(tol, 1e-13 + 1e-9 * 0.5 * np.sum((a + lam @ M.T) ** 2, 1)))
                  & (np.abs(g1).max(1) > 1e-14 * (1 + np.abs(a).max(1))) & ~stalled)
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        aa, pp, BB = a[ix], p[ix], B[ix]
        y0, n0, z0, p0, gg = yv[ix], nu[ix], z[ix], psi[ix], g1[ix]
        Fm = ((z0 > 0) & (z0 < 1)).astype(float)
        nF = Fm.sum(1)
        S2 = np.einsum('pn,kn,ln->pkl', Fm, M, M)
        s1 = Fm @ M.T
        J = S2 - s1[:, :, None] * s1[:, None, :] / np.maximum(nF, 1)[:, None, None] + DELTA * np.eye(k)
        d = np.linalg.solve(J, -gg[:, :, None])[:, :, 0]
        slope = np.sum(gg * d, 1)                                  # < 0
        step = np.ones(len(ix)); accept = np.zeros(len(ix), bool)
        new = [y0.copy(), n0.copy(), z0.copy(), lam[ix].copy(), p0.copy(), gg.copy()]
        for _ in range(30):
            todo = np.flatnonzero(~accept)
            yt = y0[todo] + step[todo, None] * d[todo]
            nt, zt, lt, pt, gt = evaluate(yt, n0[todo], aa[todo], pp[todo], BB[todo])
            ok = ((pt <= p0[todo] + 1e-4 * step[todo] * slope[todo])
                  | (np.sqrt(np.sum(gt ** 2, 1)) < 1e-3 * np.sqrt(np.sum(gg[todo] ** 2, 1))))
            sel = todo[ok]
            for arr, val in zip(new, (yt, nt, zt, lt, pt, gt)):
                arr[sel] = val[ok]
            accept[sel] = True
            if accept.all():
                break
            step[todo[~ok]] /= 2
        stalled[ix[~accept]] = True                                # precision floor reached: stop this row
        yv[ix], nu[ix], z[ix], lam[ix], psi[ix], g1[ix] = new
        cc[ix] = cert(aa, lam[ix], BB)
    return lam, yv, nu, it, cc


def open_loop(inst):
    sc = np.sqrt(inst['c'])
    M = sc[:, None] * inst['G']
    a = (sc * (inst['f'] - inst['w']))[None]
    lam, _, _, _, _ = prox_qp(a, M, np.full((1, R), inst['B'] / R), np.array([inst['B']]))
    lam = lam[0]
    # optimality certificate for the un-regularized problem: Frank-Wolfe gap
    g = (a[0] + M @ lam) @ M
    order = np.argsort(g); nf = int(np.floor(inst['B'] + 1e-12)); mu = np.zeros(R)
    mu[order[:nf]] = 1; mu[order[nf]] = inst['B'] - nf
    E = 0.5 * float(np.sum((a[0] + M @ lam) ** 2))
    fw = min(float(g @ (lam - mu)), E)                            # certificate: E(lam) - E* <= fw
    return lam, E, fw


def run_paths(inst, rho_b, lam_ol, seed, paths, record=0, tol=0.0):
    """CE and open loop on the same noise. Returns per-path losses, CE bound-hit share, and optional records."""
    k, c = inst['k'], inst['c']; sc = np.sqrt(c); G = inst['G']
    rng = np.random.default_rng(seed)
    x_ce = np.tile(inst['f'] - inst['w'], (paths, 1))
    x_ol = x_ce.copy()
    Bt = np.full(paths, inst['B'])
    plan = np.tile(lam_ol, (paths, 1))
    yv = nu = None
    lam_rec, xi_rec = np.zeros((record, R)), np.zeros((record, R, k))
    at_bound = 0; newton_its = []; max_gap = 0.0
    for t in range(R):
        n = R - t
        Bt = np.clip(Bt, 0.0, n)                                  # remove round-off drift (|drift| ~ 1e-10)
        if n == 1:
            lam = Bt.copy()
        else:
            M = sc[:, None] * G[:, t:]
            sol, yv, nu, its, gp = prox_qp(sc * x_ce, M, plan, Bt, yv, nu, tol=tol)
            newton_its.append(its); max_gap = max(max_gap, float(gp.max()))
            lam = sol[:, 0]; plan = sol[:, 1:]
        at_bound += np.sum((lam <= 1e-9) | (lam >= 1 - 1e-9))
        xi = rng.standard_normal((paths, k)) * np.sqrt(rho_b / c)
        x_ce = x_ce + G[:, t] * (lam[:, None] + xi)
        x_ol = x_ol + G[:, t] * (lam_ol[t] + xi)
        Bt = Bt - lam
        if record:
            lam_rec[:, t] = lam[:record]; xi_rec[:, t] = xi[:record]
    assert np.all(np.abs(Bt) <= 1e-7), np.abs(Bt).max()
    L_ce = 0.5 * np.sum(c * x_ce ** 2, 1); L_ol = 0.5 * np.sum(c * x_ol ** 2, 1)
    return L_ol, L_ce, at_bound / (paths * R), dict(lam=lam_rec, xi=xi_rec, x_ce=x_ce[:record]), max(newton_its) if newton_its else 0, max_gap


def check_simulation(inst, rec):
    """Moment bookkeeping vs direct simulation of (5) for recorded CE paths."""
    err = 0.0
    for i in range(inst['k']):
        yR = simulate(inst['X'][i], inst['beta'], rec['lam'], 1.0, 0.0, noise=rec['xi'][:, :, i])
        err = max(err, np.max(np.abs((yR - inst['w']) - rec['x_ce'][:, i])))
    return err


def one_setting(args):
    k, rho_b, beta, regime, seed = args
    w, Bf = REGIMES[regime]
    inst = instance(k, beta, w, Bf)
    lam_ol, E_ol, fw = open_loop(inst)
    T, U, N = bound(inst, rho_b)
    Lo, Lc, hits, its, maxgap = [], [], [], 0, 0.0
    sim_err = None
    for j, s in enumerate(np.random.SeedSequence([seed, k, int(rho_b * 1e6), int(beta * 100), len(regime)]).spawn(PATHS // CHUNK)):
        lo, lc, h, rec, it, gp = run_paths(inst, rho_b, lam_ol, s, CHUNK, record=20 if j == 0 else 0, tol=1e-4 * N)
        maxgap = max(maxgap, gp)
        if j == 0:
            sim_err = check_simulation(inst, rec)
            assert sim_err < 1e-9, sim_err
        Lo.append(lo); Lc.append(lc); hits.append(h); its = max(its, it)
    Lo, Lc = np.concatenate(Lo), np.concatenate(Lc)
    d = Lo - Lc
    gain, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    se_ol = float(Lo.std(ddof=1) / np.sqrt(len(Lo)))
    z_ol = (Lo.mean() - (E_ol + T)) / se_ol
    assert abs(z_ol) < 5, z_ol                                    # MC open loop matches E(lam*) + T
    certified = bool(maxgap <= 0.01 * N and fw <= 0.01 * N)       # amendment 1: recorded, not asserted (double-precision floor)
    ol_at_bound = int(np.sum((lam_ol <= 1e-9) | (lam_ol >= 1 - 1e-9)))
    return dict(k=k, rho_over_b=rho_b, beta=beta, regime=regime, w=w, B=inst['B'], kappa_eff=inst['kappa_eff'].tolist(),
                E_ol_star=E_ol, fw_gap_ol=fw, ol_coords_at_bound=ol_at_bound,
                T=T, U=U, N=N, N_over_T=N / T, mc_open_loop=float(Lo.mean()), mc_open_loop_z_vs_exact=float(z_ol),
                mc_ce=float(Lc.mean()), gain=gain, gain_se=se, gain_ci95=[gain - 1.96 * se, gain + 1.96 * se],
                gain_over_N=gain / N, gain_over_N_ci95=[(gain - 1.96 * se) / N, (gain + 1.96 * se) / N],
                violation=bool(gain - 1.96 * se > N), certified=certified, ce_share_at_bound=float(np.mean(hits)),
                max_newton_iters=int(its), sim_check_max_err=sim_err, ce_max_fw_gap=maxgap, ce_max_fw_gap_over_N=maxgap / N)


def check_implementation():
    """(i) prox QP vs projected-gradient reference; (ii) rho = 0: CE loss equals the open-loop optimum;
    (iii) k = 1 bound equals the paper's closed form rho/(2b) sum_{t <= R-3} G(t)^2."""
    rng = np.random.default_rng(1)
    out = {}
    # (i)
    worst = 0.0
    for _ in range(5):
        kk, n = 3, 40
        M = rng.normal(size=(kk, n)) * 0.1; a = rng.normal(size=(4, kk)) * 0.3
        p = rng.uniform(0, 1, (4, n)); B = rng.uniform(5, 30, 4)
        lam, _, _, _, _ = prox_qp(a, M, p, B)
        obj = lambda L: 0.5 * np.sum((a + L @ M.T) ** 2, 1)
        # reference: projected gradient onto K, many iterations
        L = np.clip(p, 0, 1); Lc = np.linalg.eigvalsh(M @ M.T).max() + DELTA
        for _ in range(20000):
            Y = L - ((a + L @ M.T) @ M) / Lc
            lo, hi = Y.min(1) - 1, Y.max(1)
            for _ in range(80):
                mid = (lo + hi) / 2; s = np.clip(Y - mid[:, None], 0, 1).sum(1)
                lo, hi = np.where(s > B, mid, lo), np.where(s > B, hi, mid)
            L = np.clip(Y - ((lo + hi) / 2)[:, None], 0, 1)
        worst = max(worst, float(np.max(obj(lam) - obj(L))))
    assert worst <= 1e-9, worst
    out['prox_qp_minus_reference_objective_max'] = worst
    # (ii)
    for regime in REGIMES:
        for beta in BETAS:
            inst = instance(5, beta, *REGIMES[regime])
            lam_ol, E_ol, fw = open_loop(inst)
            assert fw <= 1e-9 + 1e-6 * E_ol, (regime, beta, fw)
            Lo, Lc, _, _, _, _ = run_paths(inst, 0.0, lam_ol, 0, 3)
            assert np.allclose(Lc, E_ol, rtol=1e-8, atol=1e-9) and np.allclose(Lo, E_ol, rtol=1e-8, atol=1e-9), (Lc, E_ol)
            out[f'rho0_ce_equals_open_loop/{regime}/beta{beta}'] = [float(Lc[0]), E_ol]
    # (iii)
    inst = instance(1, 0.9, 0.7, 0.5)
    T, U, N = bound(inst, 1e-2)
    closed = 1e-2 / 2 * np.sum(inst['G'][0, :R - 2] ** 2)
    assert abs(N - closed) <= 1e-12 * closed, (N, closed)
    out['k1_bound_vs_closed_form'] = [N, float(closed)]
    return out


def main(outdir, workers=8):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        print('exists, skipping'); return
    checks = check_implementation()
    print('checks', checks, flush=True)
    grid = [(k, rb, beta, rg, SEED) for k in KS for rb in RHO_B for beta in BETAS for rg in REGIMES]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(one_setting, grid))
    res = dict(id='Q4', seed=SEED, R=R, eps=EPS, paths=PATHS, delta=DELTA, regimes=REGIMES, checks=checks, settings=rows,
               violations=sum(r['violation'] for r in rows),
               violations_certified=sum(r['violation'] for r in rows if r['certified']),
               uncertified=[(r['k'], r['rho_over_b'], r['beta'], r['regime'], r['ce_max_fw_gap_over_N']) for r in rows if not r['certified']])
    res['pass'] = res['violations_certified'] == 0
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"k={r['k']} rho/b={r['rho_over_b']:g} beta={r['beta']} {r['regime']:10s} gain/N={r['gain_over_N']:.3f} "
              f"[{r['gain_over_N_ci95'][0]:.3f},{r['gain_over_N_ci95'][1]:.3f}] N/T={r['N_over_T']:.4f} bound-hit={r['ce_share_at_bound']:.3f} cert/N={r['ce_max_fw_gap_over_N']:.4f}")


if __name__ == '__main__':
    w = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 8
    main(sys.argv[1], w)
