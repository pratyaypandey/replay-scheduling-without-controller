#!/usr/bin/env python3
"""Analyze reproduction audit runs against Chen et al. (2026) Table 1.

Usage:
  python3 src/experiments/reproduction/analyze.py [RESULTS_DIR ...]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PUBLISHED = {
    ('cifar100', 'smart'): 64.58, ('cifar100', 'ramp'): 63.84, ('cifar100', 'union'): 62.30,
    ('tiny', 'smart'): 42.37, ('tiny', 'ramp'): 43.09, ('tiny', 'union'): 41.40,
}


def main():
    dirs = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else [
        ROOT / 'results/reproduction/audit',
        ROOT / 'results/reproduction/tiny_audit',
    ]
    rows = defaultdict(lambda: defaultdict(list))
    fails = []
    for out_dir in dirs:
        for d in sorted(out_dir.iterdir()):
            if not d.is_dir():
                continue
            rp = d / 'result.json'
            if not rp.exists():
                fp = d / 'FAIL.json'
                if fp.exists():
                    fails.append((d.name, json.loads(fp.read_text()).get('tail', '')[-300:]))
                continue
            r = json.loads(rp.read_text())
            cfg = r['config']
            A = np.array(r['accuracy_matrix'], float)
            T = A.shape[0]
            t1 = float(A[0, 0])
            diag = float(np.mean(np.diag(A)))
            forg = float(np.mean([A[i, i] - A[T - 1, i] for i in range(T - 1)])) if T > 1 else 0.0
            B = cfg.get('batch', 200)
            rep_tot = sum(tr['replay_total'] for tr in r['trace'] if tr['pool'] > 0)
            upd_tot = sum(tr['steps_run'] for tr in r['trace'] if tr['pool'] > 0)
            lam_mean = rep_tot / max(1, upd_tot * B)
            lam_end = float(np.mean([tr['replay'][-1] / B for tr in r['trace'] if tr['pool'] > 0])) if T > 1 else 0.0
            rows[cfg['cell']][cfg['arm']].append(dict(
                seed=cfg['seed'], bench=cfg['benchmark'],
                stage=r['stage_average_accuracy'], final=r['final_average_accuracy'],
                t1=t1, diag=diag, forg=forg, lam_mean=lam_mean, lam_end=lam_end, wall=r['wall_seconds']
            ))

    print(f"| Cell | Arm | n | Stage-Avg | Final | Task-1 | Mean-Diag | Forg | Mean-lam | End-lam | Wall(s) | Gap vs Pub |")
    print(f"|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for cell in sorted(rows):
        for arm in sorted(rows[cell]):
            xs = rows[cell][arm]
            n = len(xs)
            bench = xs[0]['bench']
            st = np.mean([x['stage'] for x in xs])
            fi = np.mean([x['final'] for x in xs])
            t1 = np.mean([x['t1'] for x in xs])
            dg = np.mean([x['diag'] for x in xs])
            fg = np.mean([x['forg'] for x in xs])
            lm = np.mean([x['lam_mean'] for x in xs])
            le = np.mean([x['lam_end'] for x in xs])
            wl = np.mean([x['wall'] for x in xs])
            pub = PUBLISHED.get((bench, arm))
            gap = f"{st - pub:+.2f}" if pub is not None else "—"
            print(f"| {cell} | {arm} | {n} | {st:.2f} | {fi:.2f} | {t1:.2f} | {dg:.2f} | {fg:.2f} | {lm:.3f} | {le:.3f} | {wl:.0f} | {gap} |")
    if fails:
        print(f"\nFAILS ({len(fails)}):")
        for name, tail in fails:
            print(f"  {name}: {tail}")


if __name__ == '__main__':
    main()
