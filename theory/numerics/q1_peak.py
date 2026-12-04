#!/usr/bin/env python3
"""Q1: peak law of the exact discrete kernel with a learning-rate floor and momentum.

  python3 theory/numerics/q1_peak.py theory/numerics/results/Q1        # skips if theory/numerics/results/Q1/result.json exists

Prediction (registrations/section4/Q1.md): |u_argmax - u*(kappa_eff, eps)| <= 1/20 for every stable setting
with kappa_eff >= 1, where kappa_eff = h eta_0 R / (1 - beta).
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from kernel import kernel, kernel_beta0, lr_shape, sign_changes, simulate, stable, underdamped, ustar

SEED = 3640071043                      # fresh index 61
BETAS = [0, .5, .9, .95, .99]
EPSS = [0, 1e-4, 1e-3, 1e-2, 1e-1]
RS = [100, 500, 1000, 5000]
KAPPAS = np.logspace(-1, 4, 40)
TOL = 1 / 20
N_RANDOM = 100_000


def check_implementation():
    """Exact kernel vs Theorem 4.2(d) at beta = 0, and vs brute-force simulation of (1)."""
    rng = np.random.default_rng(0)
    worst_prod, worst_sim = 0.0, 0.0
    for R in (50, 100, 200):
        for eps in (0, 1e-2):
            for kap in (0.5, 10, 100):
                x = kap / R * lr_shape('cosine', R, eps)
                a, b = kernel(x, 0.0)[0], kernel_beta0(x)[0]
                worst_prod = max(worst_prod, np.max(np.abs(a - b)) / np.max(np.abs(b)))
                for beta in (0, .5, .9, .99):
                    xb = x * (1 - beta)
                    G = kernel(xb, beta)[0]
                    y0, u0 = rng.normal(), rng.normal()
                    base = simulate(xb, beta, np.zeros((1, R)), y0, u0)[0]
                    pert = simulate(xb, beta, np.eye(R), y0, u0)
                    worst_sim = max(worst_sim, np.max(np.abs((pert - base) - G)) / np.max(np.abs(G)))
    assert worst_prod < 1e-10, worst_prod
    assert worst_sim < 1e-8, worst_sim
    return dict(max_rel_err_vs_product_formula=worst_prod, max_rel_err_vs_simulation=worst_sim)


def evaluate(beta, eps, R, kap):
    """All arrays (n,). R may vary; instances are right-aligned and padded with x = 0 on the left
    (the backward recursion meets real steps first, so padding never affects a real entry)."""
    n, Rmax = len(beta), int(np.max(R))
    x = np.zeros((n, Rmax))
    for r in np.unique(R):
        idx = np.where(R == r)[0]
        for i in idx:
            x[i, Rmax - r:] = kap[i] * (1 - beta[i]) / r * lr_shape('cosine', r, eps[i])
    G = kernel(x, beta)
    out = dict(stable=np.zeros(n, bool), u_arg=np.full(n, np.nan), sign_changes=np.zeros(n, int),
               underdamped=np.zeros(n, bool), neg_mass=np.zeros(n))
    for i in range(n):
        r = int(R[i]); xi, Gi = x[i, Rmax - r:], G[i, Rmax - r:]
        out['stable'][i] = stable(xi[None], np.array([beta[i]]))[0] and np.all(np.isfinite(Gi))
        out['underdamped'][i] = underdamped(xi[0], beta[i])
        if not out['stable'][i]:
            continue
        out['u_arg'][i] = np.argmax(Gi) / (r - 1)
        out['sign_changes'][i] = sign_changes(Gi[None])[0]
        out['neg_mass'][i] = -Gi[Gi < 0].sum() / np.abs(Gi).sum()
    out['u_star'], out['no_root'] = ustar(kap, eps)
    out['err'] = np.abs(out['u_arg'] - out['u_star'])
    return out


def batched(beta, eps, R, kap, chunk=2000):
    parts = [evaluate(beta[i:i + chunk], eps[i:i + chunk], R[i:i + chunk], kap[i:i + chunk]) for i in range(0, len(beta), chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def summarize(name, beta, eps, R, kap, o):
    st = o['stable']
    judged = st & (kap >= 1)
    e = np.where(judged, o['err'], -1)
    w = int(np.argmax(e))
    worst = dict(beta=float(beta[w]), eps=float(eps[w]), R=int(R[w]), kappa_eff=float(kap[w]), u_argmax=float(o['u_arg'][w]),
                 u_star=float(o['u_star'][w]), err=float(o['err'][w]), no_root=bool(o['no_root'][w]),
                 underdamped_t0=bool(o['underdamped'][w]), sign_changes=int(o['sign_changes'][w]))
    by_beta = {}
    for b in sorted(set(np.round(beta, 6))) if name == 'grid' else []:
        m = judged & np.isclose(beta, b)
        by_beta[str(b)] = dict(n=int(m.sum()), max_err=float(o['err'][m].max()) if m.any() else None,
                               pass_rate=float(np.mean(o['err'][m] <= TOL)) if m.any() else None)
    return dict(n=len(beta), skipped_unstable=int((~st).sum()), judged=int(judged.sum()),
                violations=int((judged & (o['err'] > TOL)).sum()),
                pass_rate=float(np.mean(o['err'][judged] <= TOL)), max_err=float(o['err'][judged].max()),
                worst=worst, by_beta=by_beta,
                underdamped_t0_share=float(np.mean(o['underdamped'][st])),
                sign_changes_hist={str(k): int(v) for k, v in zip(*np.unique(o['sign_changes'][st], return_counts=True))},
                no_root_count=int((judged & o['no_root']).sum()))


def main(outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        print('exists, skipping'); return
    checks = check_implementation()
    print('implementation checks', checks, flush=True)

    g = np.array([(b, e, r, k) for b in BETAS for e in EPSS for r in RS for k in KAPPAS])
    gb, ge, gR, gk = g[:, 0], g[:, 1], g[:, 2].astype(int), g[:, 3]
    og = batched(gb, ge, gR, gk)

    rng = np.random.default_rng(SEED)
    rb = rng.uniform(0, .99, N_RANDOM)
    re = np.where(rng.random(N_RANDOM) < .2, 0.0, 10 ** rng.uniform(-4, -1, N_RANDOM))
    rR = np.round(10 ** rng.uniform(2, np.log10(5000), N_RANDOM)).astype(int)
    rk = 10 ** rng.uniform(-1, 4, N_RANDOM)
    orr = batched(rb, re, rR, rk)

    res = dict(id='Q1', prediction='error <= 1/20 for every stable setting with kappa_eff >= 1', tol=TOL, seed=SEED,
               checks=checks, grid=summarize('grid', gb, ge, gR, gk, og), random=summarize('random', rb, re, rR, rk, orr))
    res['pass'] = res['grid']['violations'] == 0 and res['random']['violations'] == 0
    with gzip.open(out / 'grid.tsv.gz', 'wt') as fh:
        fh.write('beta\teps\tR\tkappa_eff\tstable\tu_argmax\tu_star\terr\tno_root\tunderdamped_t0\tsign_changes\tneg_mass\n')
        for i in range(len(gb)):
            fh.write(f"{gb[i]}\t{ge[i]}\t{gR[i]}\t{gk[i]:.6g}\t{int(og['stable'][i])}\t{og['u_arg'][i]:.6f}\t{og['u_star'][i]:.6f}\t"
                     f"{og['err'][i]:.6f}\t{int(og['no_root'][i])}\t{int(og['underdamped'][i])}\t{og['sign_changes'][i]}\t{og['neg_mass'][i]:.4g}\n")
    (out / 'result.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('pass',)} | {'grid': {k: res['grid'][k] for k in ('violations', 'judged', 'skipped_unstable', 'max_err')},
                                                        'random': {k: res['random'][k] for k in ('violations', 'judged', 'skipped_unstable', 'max_err')}}))


if __name__ == '__main__':
    main(sys.argv[1])
