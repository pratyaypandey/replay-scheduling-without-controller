#!/usr/bin/env python3
"""E: same-budget sinusoidal perturbations of a frozen Smart Replay schedule.

  python3 experiments/section4/e_build.py sources OUT_DIR             # writes sources.json (live Smart runs, seed index 89)
  python3 experiments/section4/e_build.py tests SOURCE_RUNS OUT_DIR   # after the sources finish: tests.json + eps.json

Perturbation of the reference ratio per task: lam'(u) = clip(lam_ref(u) + c + alpha sin(2 pi f u), 0, 1), u = r/(R-1),
where the shift c is found by bisection so the replay total matches the reference, and integer counts
are assigned by largest remainder so each task's total matches the reference exactly.
eps = max over tasks of max_s |Lambda(s) - Lambda_ref(s)| / R, with Lambda the cumulative replay ratio.
"""
import json
import sys
from pathlib import Path

import numpy as np

B = 200
SEEDS_SRC = {'rmnist': 3716357879}                                     # fresh 89
TEST_SEEDS = [3669384878, 125691057, 2563388028, 3096478700, 4010023618]   # fresh 90..94
ALPHAS = [.05, .1, .2, .3]
FREQS = [1, 2, 4, 8]
BENCHES = {'rot5': 'rmnist', 'perm5': 'pmnist'}
SMART = dict(kind='smart', tau=.2, drho=2., gamma=1., z=50)             # paper, limited memory


def base(run_id, bench, seed, sched):
    return dict(run_id=run_id, benchmark=bench, tasks=5, seed=seed, theta=0.0, memory=dict(kind='fraction', delta=.02), schedule=sched)


def sources():
    return [base(f's4-E-{tag}-smart-source-s{SEEDS_SRC["rmnist"]}', b, SEEDS_SRC['rmnist'], SMART) for tag, b in BENCHES.items()]


def counts_from(lam, total):
    """Integer counts per update with the exact total (largest remainder), each in [0, B]."""
    x = B * lam; c = np.floor(x).astype(int); rem = x - c
    need = int(total - c.sum())
    assert -len(c) <= need <= len(c), need
    if need > 0:
        c[np.argsort(-rem)[:need]] += 1
    elif need < 0:
        c[np.argsort(rem)[:(-need)]] -= 1
    assert c.min() >= 0 and c.max() <= B and c.sum() == total
    return c


def perturb(ref_counts, alpha, f):
    ref = np.asarray(ref_counts, float); R = len(ref); lam = ref / B; u = np.arange(R) / (R - 1)
    total = int(ref.sum())
    g = lambda c: np.clip(lam + c + alpha * np.sin(2 * np.pi * f * u), 0, 1).sum() * B - total
    lo, hi = -2.0, 2.0
    assert g(lo) <= 0 <= g(hi)
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    raw = lam + (lo + hi) / 2 + alpha * np.sin(2 * np.pi * f * u)
    clipped = float(np.mean((raw < 0) | (raw > 1)))
    c = counts_from(np.clip(raw, 0, 1), total)
    eps = float(np.max(np.abs(np.cumsum(c) - np.cumsum(ref))) / B / R)
    return c.tolist(), eps, clipped, float((lo + hi) / 2)


def tests(source_runs):
    out, meta = [], {}
    for tag, b in BENCHES.items():
        src = json.loads((Path(source_runs) / f's4-E-{tag}-smart-source-s{SEEDS_SRC["rmnist"]}' / 'result.json').read_text())
        ref = {str(t['task']): t['replay'] for t in src['trace'] if t['pool']}
        for s in TEST_SEEDS:
            out.append(base(f's4-E-{tag}-ref-s{s}', b, s, dict(kind='frozen', counts=ref, source=src['config']['run_id'])))
        for a in ALPHAS:
            for f in FREQS:
                cs, eps, clip, shift = {}, [], [], []
                for t, rc in ref.items():
                    c, e, cl, sh = perturb(rc, a, f); cs[t] = c; eps.append(e); clip.append(cl); shift.append(sh)
                name = f'a{a}-f{f}'
                meta[f'{tag}/{name}'] = dict(alpha=a, f=f, eps=max(eps), eps_per_task=eps, clip_share=clip, shift=shift)
                for s in TEST_SEEDS:
                    out.append(base(f's4-E-{tag}-{name}-s{s}', b, s, dict(kind='frozen', counts=cs, source=src['config']['run_id'],
                                                                          perturbation=dict(alpha=a, f=f))))
    return out, meta


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'sources':
        d = Path(sys.argv[2]); d.mkdir(parents=True, exist_ok=True)
        (d / 'sources.json').write_text(json.dumps(sources(), indent=1))
    else:
        d = Path(sys.argv[3]); d.mkdir(parents=True, exist_ok=True)
        cfgs, meta = tests(sys.argv[2])
        (d / 'tests.json').write_text(json.dumps(cfgs)); (d / 'eps.json').write_text(json.dumps(meta, indent=1))
        print(len(cfgs), json.dumps({k: round(v['eps'], 4) for k, v in meta.items()}))
