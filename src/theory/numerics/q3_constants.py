#!/usr/bin/env python3
"""Q3: recompute the unstated constants of Sections 4.5 and 4.6 at the repo's R and eta_0.

  python3 src/theory/numerics/q3_constants.py src/theory/numerics/results/Q3        # skips if src/theory/numerics/results/Q3/result.json exists

(1) Cosine threshold of Proposition 4.5 (beta = 0): G_h is non-decreasing on the whole task iff
    h >= h_c := max_s (1/eta_{s+1} - 1/eta_s). Reported as eta_0 h_c. Paper: 0.845.
(2) Ramp gaps of Section 4.6, one direction, y0 = 1, u0 = 0, c = 1, B = R/2:
    E(lam) = 1/2 (y_R(lam) - w)^2 = F(lam) - 1/2 w (1 - w)   (excess loss);
    "no-replay loss" = E(0) = 1/2 (y_R(0) - w)^2, the excess loss of lam = 0;
    E* = min over K = {lam in [0,1]^R, sum lam = B}, exact for one direction (fractional knapsack);
    gap(ramp) = E(ramp 0.2 -> 0.8) - E*, reported as gap / E(0).
    Paper: 23-28% (kappa = 1000, w = 1/2); at most 3.5-4% for kernel centroid in [0.75, 0.94]
    and w in [2/3, 4/5]. kappa is kappa_eff = h eta_0 R / (1 - beta) (theory-branch convention).
eta_0 enters only through eps = eta_min / eta_0 and through eta_0 h (threshold) or kappa (gaps).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kernel import kernel, lr_shape, simulate

LR_MIN = 1e-4
SETTINGS = {   # name: (R, eta_0); eps = LR_MIN / eta_0
    'rot5_mlp_R1200': (1200, 0.01),          # src/mlp/f4_base.py, src/scale/sr_train.py rmnist
    'cifar100_R1000': (1000, 0.1),           # src/scale/sr_train.py, 5 tasks, 10000 examples per task
    'cifar100_R500_theory_branch': (500, 0.1),   # origin/theory-ramp assumption (10 tasks)
}
BETAS = [0.9, 0.0]
PAPER = dict(threshold=0.845, gap_counterexample=(0.23, 0.28), gap_regime_max=(0.035, 0.040))
TOL = dict(threshold=0.005, gap=0.01)


def threshold(eta):
    """eta_0 * h_c with h_c = max_s (1/eta_{s+1} - 1/eta_s); inf if some eta_{s+1} = 0."""
    eta = np.asarray(eta, float) / eta[0]
    if np.any(eta[1:] <= 0):
        return float('inf')
    return float(np.max(1 / eta[1:] - 1 / eta[:-1]))


def nondecreasing_threshold_numeric(shape, beta, R):
    """Smallest eta_0 h on a log grid (and refined by bisection) at which the exact kernel is
    non-decreasing at every step. Also reports whether the qualifying set is an up-interval on the grid."""
    grid = np.logspace(-3, np.log10(2 * (1 + beta) / shape.max()) - 1e-9, 600)
    ok = np.array([np.all(np.diff(kernel(a * shape, beta)[0]) >= -1e-15) for a in grid])
    if not ok.any():
        return dict(value=None, up_interval=None)
    j = int(np.argmax(ok))
    up = bool(ok[j:].all())
    lo, hi = (grid[j - 1] if j else 0.0), grid[j]
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.all(np.diff(kernel(mid * shape, beta)[0]) >= -1e-15):
            hi = mid
        else:
            lo = mid
    return dict(value=float(hi), up_interval=up)


def knapsack(g, B, maximize):
    order = np.argsort(-g if maximize else g, kind='stable')
    mu = np.zeros(len(g)); nf = int(np.floor(B + 1e-12))
    mu[order[:nf]] = 1.0
    if nf < len(g):
        mu[order[nf]] = B - nf
    return mu


_CACHE = {}


def _gf(shape, R, beta, kappa):
    key = (R, beta, float(kappa), shape.tobytes())
    if key not in _CACHE:
        x = kappa * (1 - beta) / R * shape
        _CACHE[key] = (kernel(x, beta)[0], simulate(x, beta, np.zeros((1, R)), 1.0, 0.0)[0])
    return _CACHE[key]


def single_direction(shape, R, beta, kappa, w):
    g, f = _gf(shape, R, beta, kappa)
    B = R / 2
    lo, hi = g @ knapsack(g, B, False), g @ knapsack(g, B, True)
    t = w - f
    Estar = 0.5 * max(lo - t, 0.0, t - hi) ** 2
    E = lambda lam: 0.5 * (f + g @ lam - w) ** 2
    ramp = 0.2 + 0.6 * np.arange(R) / (R - 1)
    const = np.full(R, 0.5)
    u = np.arange(R) / (R - 1)
    E0 = E(np.zeros(R))
    return dict(centroid=float(g @ u / g.sum()), E0=float(E0), Estar=float(Estar), reachable=bool(lo <= t <= hi),
                gap_ramp=float((E(ramp) - Estar) / E0), gap_const=float((E(const) - Estar) / E0),
                free=float(f))


def check_implementation():
    """Knapsack E* vs a dense random search over K, and E via kernel vs direct simulation."""
    rng = np.random.default_rng(0)
    R, beta = 60, 0.9
    shape = lr_shape('cosine', R, 1e-2)
    for kappa, w in ((30, .7), (300, .5), (3, .9)):
        r = single_direction(shape, R, beta, kappa, w)
        x = kappa * (1 - beta) / R * shape
        ramp = 0.2 + 0.6 * np.arange(R) / (R - 1)
        yR = simulate(x, beta, ramp[None], 1.0, 0.0)[0]
        assert abs(0.5 * (yR - w) ** 2 - (r['gap_ramp'] * r['E0'] + r['Estar'])) < 1e-12
        # E* lower bound check: no random feasible point beats it
        g = kernel(x, beta)[0]; f = r['free']
        Z = rng.uniform(0, 1, (20000, R)); Z = Z / Z.sum(1, keepdims=True) * (R / 2)
        Z = Z[np.all(Z <= 1, axis=1)]
        assert np.min(0.5 * (f + Z @ g - w) ** 2) >= r['Estar'] - 1e-12
    # threshold: closed form vs numeric non-decreasing threshold at beta = 0
    shape = lr_shape('cosine', 1200, 1e-2)
    a, b = threshold(shape), nondecreasing_threshold_numeric(shape, 0.0, 1200)['value']
    assert abs(a - b) < 1e-6 * a, (a, b)
    return dict(threshold_closed_vs_numeric_beta0=[a, b])


def main(outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        print('exists, skipping'); return
    checks = check_implementation()
    res = dict(id='Q3', paper=PAPER, tol=TOL, checks=checks, lr_min=LR_MIN,
               no_replay_loss='E(0) = 1/2 sum_i c_i (y_R,i(lam=0) - w)^2 = F(0) - 1/2 sum_i c_i w(1-w), one direction, c = 1, y0 = 1, u0 = 0',
               threshold={}, gaps={})
    for name, (R, eta0) in SETTINGS.items():
        eps = LR_MIN / eta0
        for floor_name, e in (('floor', eps), ('to_zero', 0.0)):
            shape = lr_shape('cosine', R, e)
            th = threshold(shape)
            excl = float(np.max(1 / shape[1:-1] - 1 / shape[:-2])) if e == 0 else th
            res['threshold'][f'{name}/{floor_name}'] = dict(
                R=R, eta0=eta0, eps=e, eta0_hc_beta0=th, eta0_hc_beta0_excluding_last_step=excl,
                match_paper=bool(abs(th - PAPER['threshold']) <= TOL['threshold']),
                numeric_nondecreasing_beta09=nondecreasing_threshold_numeric(shape, 0.9, R))
        shape = lr_shape('cosine', R, eps)
        for beta in BETAS:
            key = f'{name}/beta{beta}'
            ce = [single_direction(shape, R, beta, 1000.0, 0.5)]
            kgrid = np.logspace(0, 4, 401)
            kgrid = kgrid[kgrid * (1 - beta) / R * shape.max() < 2 * (1 + beta)]   # stable kernels only
            cents = np.array([single_direction(shape, R, beta, k, .75)['centroid'] for k in kgrid])
            sel = kgrid[(cents >= .75) & (cents <= .94)]
            fine = [(k, w, single_direction(shape, R, beta, k, w)) for k in sel for w in np.linspace(2 / 3, .8, 41)]
            coarse_k = [k for k in (3, 10, 30, 50, 100, 146, 300, 1000)
                        if .75 <= single_direction(shape, R, beta, k, .75)['centroid'] <= .94]
            coarse = [(k, w, single_direction(shape, R, beta, k, w)) for k in coarse_k for w in (2 / 3, .75, .8)]
            # the theory branch's own regime: kappa in [50, 1000] (centroid range derived on MNIST), applied to every R
            tb = [(k, w, single_direction(shape, R, beta, k, w)) for k in (50, 100, 146, 300, 1000) for w in (2 / 3, .75, .8)]
            summ = lambda rows: None if not rows else dict(
                n=len(rows), max_gap=max(r['gap_ramp'] for _, _, r in rows), min_gap=min(r['gap_ramp'] for _, _, r in rows),
                argmax=dict(zip(('kappa', 'w'), max(rows, key=lambda z: z[2]['gap_ramp'])[:2])) | {
                    'centroid': max(rows, key=lambda z: z[2]['gap_ramp'])[2]['centroid']},
                all_reachable=all(r['reachable'] for _, _, r in rows))
            res['gaps'][key] = dict(R=R, eta0=eta0, eps=eps, beta=beta, counterexample_kappa1000_w05=ce[0],
                                    counterexample_match_paper=bool(PAPER['gap_counterexample'][0] - TOL['gap'] <= ce[0]['gap_ramp'] <= PAPER['gap_counterexample'][1] + TOL['gap']),
                                    kappa_range_for_centroid=[float(sel.min()), float(sel.max())] if len(sel) else None,
                                    regime_fine_grid=summ(fine), regime_theory_branch_grid=summ(coarse),
                                    theory_branch_kappa50_1000_grid=summ(tb))
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    for k, v in res['threshold'].items():
        print('threshold', k, round(v['eta0_hc_beta0'], 4), v['numeric_nondecreasing_beta09'])
    for k, v in res['gaps'].items():
        print('gap', k, round(v['counterexample_kappa1000_w05']['gap_ramp'], 4),
              v['regime_fine_grid'] and round(v['regime_fine_grid']['max_gap'], 4),
              v['regime_theory_branch_grid'] and round(v['regime_theory_branch_grid']['max_gap'], 4),
              round(v['theory_branch_kappa50_1000_grid']['max_gap'], 4))


if __name__ == '__main__':
    main(sys.argv[1])
