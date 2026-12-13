#!/usr/bin/env python3
"""Reproduce the Rot-5 MLP 12-window response curves (Fig. 1c & Appendix Fig. 5a).

Usage:
  REPLAY_DATA_ROOT=./data python3 src/experiments/mlp_response_curve/run.py prepare
  REPLAY_DATA_ROOT=./data python3 src/experiments/mlp_response_curve/run.py run
  REPLAY_DATA_ROOT=./data python3 src/experiments/mlp_response_curve/run.py summary
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import copy
import importlib.util
import json
import math
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get('MLP_RC_OUT', ROOT / 'runs' / 'mlp_response_curve'))
SEEDS = [1287639410, 2408204020, 499748596, 70164733, 588332359]
CELL_ORDER = [(0.3, 0.02), (0.3, 0.1), (0.1, 0.02), (0.1, 0.1), (0.5, 0.02), (0.5, 0.1)]
WINDOW_ORDER = [2, 11, 1, 3, 4, 5, 6, 7, 8, 9, 10, 12]
R, B = 1200, 200


def _load_eval():
    spec = importlib.util.spec_from_file_location('mlp_eval', ROOT / 'src' / 'mlp' / 'evaluate_v2.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def window_ratios(baseline, arm):
    b = F(str(baseline))
    if arm == 'reference':
        return [b] * R
    if arm == 'matched':
        return [b + F(1, 40)] * R
    if arm == 'double_02_11':
        return [b + (F(3, 10) if (100 <= r < 200 or 1000 <= r < 1100) else 0) for r in range(R)]
    w = int(arm.split('_')[1])
    lo, hi = (w - 1) * 100, w * 100
    return [b + (F(3, 10) if lo <= r < hi else 0) for r in range(R)]


def build_plan():
    jobs = []
    for baseline, buf in CELL_ORDER:
        arms = ['reference'] + [f'window_{w:02d}' for w in WINDOW_ORDER] + ['matched']
        if baseline == 0.3 and buf == 0.02:
            arms.append('double_02_11')
        for arm in arms:
            for seed in SEEDS:
                jobs.append(dict(baseline=baseline, buffer=buf, arm=arm, seed=seed))
    return jobs


def run_all():
    import torch
    h = _load_eval()
    t1, f = h.t1, h.f
    raw_dir = OUT / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    datasets = {}
    ckpts = {}
    for job in build_plan():
        seed, buf, baseline, arm = job['seed'], job['buffer'], job['baseline'], job['arm']
        out_p = raw_dir / f'b{baseline:.1f}_buf{int(round(100*buf))}_{arm}_s{seed}.json'
        if out_p.exists():
            continue
        h.setup(seed)
        if seed not in datasets:
            datasets[seed] = h.dataset('rot5', seed, 'evaluation')
        ds, _ = datasets[seed]
        ck_p = raw_dir / f'init_s{seed}.pt'
        if seed not in ckpts:
            if ck_p.exists():
                ckpts[seed] = torch.load(ck_p, map_location='cpu', weights_only=False)
            else:
                ckpts[seed], _, _ = h.init('rot5', seed, 'evaluation', ds, ck_p)
        ck = ckpts[seed]
        model = f.make_model(seed)
        model.load_state_dict(ck['model'])
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
        opt.load_state_dict(copy.deepcopy(ck['optimizer']))
        counts = copy.deepcopy(ck['counts'])
        stages = [ck['stage']]
        vec = t1.allocate(window_ratios(baseline, arm))
        t0 = time.time()
        for d in range(1, 5):
            stage = {'domain': d, 'steps': []}
            stages.append(stage)
            t1.train_domain(model, opt, ds, seed, d, buf, {'counts': vec}, counts, stage)
        acc = np.array([s['endpoint_accuracies'] for s in stages], float)
        rec = dict(
            baseline=baseline, buffer=buf, arm=arm, seed=seed,
            average=float(acc[-1].mean()),
            old=float(acc[-1, :-1].mean()),
            newest=float(acc[-1, -1]),
            wall_seconds=time.time() - t0,
        )
        h.dump(out_p, rec)
        print(f'PASS {out_p.name}: avg={rec["average"]:.2f}', flush=True)


def interval(values):
    a = np.asarray(values, float)
    n = len(a)
    mean = float(a.mean())
    rad = float(student_t.ppf(0.975, n - 1) * a.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    return dict(n=n, mean=mean, low=None if rad is None else mean - rad,
                high=None if rad is None else mean + rad, values=a.tolist())


def summarize():
    raw_dir = OUT / 'raw'
    data = [json.loads(p.read_text()) for p in sorted(raw_dir.glob('b*.json'))] if raw_dir.exists() else []
    lookup = {(x['baseline'], x['buffer'], x['arm'], x['seed']): x for x in data}
    cells = []
    for baseline, buf in CELL_ORDER:
        refs = {s: lookup[(baseline, buf, 'reference', s)] for s in SEEDS if (baseline, buf, 'reference', s) in lookup}
        arms_out = []
        arms = [f'window_{w:02d}' for w in range(1, 13)] + ['matched']
        if baseline == 0.3 and buf == 0.02:
            arms.append('double_02_11')
        for arm in arms:
            ss = [s for s in SEEDS if s in refs and (baseline, buf, arm, s) in lookup]
            if ss:
                arms_out.append(dict(
                    arm=arm, seeds=ss,
                    effects={m: interval([lookup[(baseline, buf, arm, s)][m] - refs[s][m] for s in ss])
                             for m in ('average', 'old', 'newest')},
                ))
        cells.append(dict(baseline=baseline, buffer=buf, arms=arms_out))
    out_p = OUT / 'results.json'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(dict(seeds=SEEDS, complete_arms=len(data), planned_arms=len(build_plan()), cells=cells), indent=2))
    print(f'SUMMARY wrote {out_p} ({len(data)}/{len(build_plan())} arms)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['prepare', 'run', 'summary'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == 'prepare':
        plan = build_plan()
        (OUT / 'plan.json').write_text(json.dumps(plan, indent=1))
        print(f'PREPARED {len(plan)} arms in {OUT / "plan.json"}', flush=True)
    elif a.mode == 'run':
        run_all()
    else:
        summarize()


if __name__ == '__main__':
    main()
