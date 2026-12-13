#!/usr/bin/env python3
"""Build sensitivity suite:
  1. Batch-size scaling (Theorem 4.3 N ~ 1/B) with square-root scaled LR across batch sizes.
     B in {50, 100, 200, 400, 800}, lr = 0.1 * sqrt(B/200) + 5% warmup for B >= 400.
     Live Smart vs Multi-seed Frozen (SRC0) on 5 fresh seeds (T0..T4).
  2. LR-schedule sensitivity at scale on CIFAR-100 (5 seeds T0..T4):
     cosine, linear (to zero), wsd (cooldown), constant, step -> ramp vs fixed0.5 + base0.3/win8/win9.
  3. Longer-budget check (e=60 epochs, matching Chen et al. Supp Table 7) on CIFAR-100 (5 seeds T0..T4):
     smart, frozen_src0, matched_ramp, matched_const, frozen_rev, ramp_02_08.

Usage:
  python3 src/experiments/sensitivity/build.py wave5a [--pipeline-json PIPE.json]
  python3 src/experiments/sensitivity/build.py wave5b WAVE5A_OUT_DIR [--pipeline-json PIPE.json]
"""
import argparse
import json
import math
from pathlib import Path

SEEDS5 = [104729001, 209458003, 314187007, 418916011, 523645013]
SRC0 = 190011223
LIM = dict(kind='fraction', delta=0.1)
SMART = dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=50)
RAMP = dict(kind='linear', lo=0.2, hi=0.8)


def batch_cfg(B):
    # Sqrt-scaled LR + warmup for large batches so B=400,800 converge cleanly
    lr = round(0.1 * math.sqrt(B / 200.0), 4)
    lrs = dict(kind='warmup', warm=0.05, min=1e-4) if B >= 400 else dict(kind='cosine', min=1e-4)
    # Keep controller interval proportional to ~5% of task (z=50 at R=1000, z=25 at R=500, z=12 at R=250)
    z = max(10, int(round(50 * 200 / B)))
    return dict(batch=B, lr=lr, lr_sched=lrs), dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=z)


def build_wave5a(c100_pipe, out_dir):
    cfgs = []
    # 1. Batch-size sweep sources + live runs
    for B in (50, 100, 200, 400, 800):
        bkw, bsmart = batch_cfg(B)
        cell = f'm5-batch-{B}'
        cfgs.append(dict(run_id=f'{cell}-smart_src0-s{SRC0}', cell=cell, arm='smart_src0',
                         benchmark='cifar100', tasks=5, seed=SRC0, theta=0.0, memory=LIM,
                         schedule=bsmart, **c100_pipe, **bkw))
        for s in SEEDS5:
            cfgs.append(dict(run_id=f'{cell}-live-s{s}', cell=cell, arm='live',
                             benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=LIM,
                             schedule=bsmart, **c100_pipe, **bkw))

    # 2. LR-schedule sweep on CIFAR-100 (checks if linear/WSD/step decay creates a late-but-not-last drop)
    lr_specs = [
        ('cosine',   dict(kind='cosine', min=1e-4)),
        ('linear0',  dict(kind='linear', min=1e-5)),
        ('wsd',      dict(kind='wsd', warm=0.05, decay=0.2, min=1e-4)),
        ('constant', dict(kind='constant')),
        ('step',     dict(kind='step', steps=[0.5, 0.75], gamma=0.1)),
    ]
    for lrname, lrs in lr_specs:
        cell = f'm5-lr-{lrname}'
        for s in SEEDS5:
            for arm, sc in [
                ('ramp_02_08', RAMP),
                ('fixed0.5', dict(kind='fixed', ratio=0.5)),
                ('base0.3', dict(kind='fixed', ratio=0.3)),
                ('win8', dict(kind='window', base=0.3, bump=0.3, window=8, windows=10)),
                ('win9', dict(kind='window', base=0.3, bump=0.3, window=9, windows=10)),
            ]:
                cfgs.append(dict(run_id=f'{cell}-{arm}-s{s}', cell=cell, arm=arm,
                                 benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=LIM,
                                 schedule=sc, lr_sched=lrs, **c100_pipe))

    # 3. Longer budget e=60 epochs (Chen et al. Supp Table 7)
    cell60 = 'm5-e60'
    cfgs.append(dict(run_id=f'{cell60}-smart_src0-s{SRC0}', cell=cell60, arm='smart_src0',
                     benchmark='cifar100', tasks=5, seed=SRC0, theta=0.0, memory=LIM,
                     schedule=SMART, epochs=60, **c100_pipe))
    for s in SEEDS5:
        cfgs.append(dict(run_id=f'{cell60}-live-s{s}', cell=cell60, arm='live',
                         benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=LIM,
                         schedule=SMART, epochs=60, **c100_pipe))
        cfgs.append(dict(run_id=f'{cell60}-ramp_02_08-s{s}', cell=cell60, arm='ramp_02_08',
                         benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=LIM,
                         schedule=RAMP, epochs=60, **c100_pipe))

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'wave5a.json').write_text(json.dumps(cfgs, indent=1))
    print(f'Wave 5A wrote {len(cfgs)} configs to {out_dir / "wave5a.json"}')


def _extract_counts(res):
    return {str(tr['task']): tr['replay'] for tr in res['trace'] if tr['pool'] > 0}


def build_wave5b(wave5a_dir, c100_pipe, out_dir):
    wdir = Path(wave5a_dir)
    cfgs = []
    # 1. Frozen arms for batch-size sweep
    for B in (50, 100, 200, 400, 800):
        bkw, _ = batch_cfg(B)
        cell = f'm5-batch-{B}'
        sp = wdir / f'{cell}-smart_src0-s{SRC0}' / 'result.json'
        if not sp.exists():
            continue
        c0 = _extract_counts(json.loads(sp.read_text()))
        for s in SEEDS5:
            cfgs.append(dict(run_id=f'{cell}-frozen_src0-s{s}', cell=cell, arm='frozen_src0',
                             benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=LIM,
                             schedule=dict(kind='frozen', counts=c0, source=f'{cell}:src0'),
                             **c100_pipe, **bkw))
    # 2. Frozen & matched-amount arms for e=60
    cell60 = 'm5-e60'
    sp60 = wdir / f'{cell60}-smart_src0-s{SRC0}' / 'result.json'
    if sp60.exists():
        c0 = _extract_counts(json.loads(sp60.read_text()))
        for s in SEEDS5:
            for arm, sc in [
                ('frozen_src0', dict(kind='frozen', counts=c0, source='e60:src0')),
                ('matched_ramp', dict(kind='matched_ramp', counts=c0, span=0.6)),
                ('matched_const', dict(kind='matched_constant', counts=c0)),
                ('frozen_rev', dict(kind='frozen_reversed', counts=c0)),
            ]:
                cfgs.append(dict(run_id=f'{cell60}-{arm}-s{s}', cell=cell60, arm=arm,
                                 benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=LIM,
                                 schedule=sc, epochs=60, **c100_pipe))

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'wave5b.json').write_text(json.dumps(cfgs, indent=1))
    print(f'Wave 5B wrote {len(cfgs)} configs to {out_dir / "wave5b.json"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wave', choices=['wave5a', 'wave5b'])
    ap.add_argument('wave5a_dir', nargs='?', default=None)
    ap.add_argument('--pipeline-json', default=None)
    ap.add_argument('--out-dir', default=str(Path(__file__).parent))
    a = ap.parse_args()
    c100_pipe = (json.loads(Path(a.pipeline_json).read_text()).get('cifar100', dict(init='kaiming_normal'))
                 if a.pipeline_json else dict(init='kaiming_normal'))
    if a.wave == 'wave5a':
        build_wave5a(c100_pipe, a.out_dir)
    else:
        assert a.wave5a_dir
        build_wave5b(a.wave5a_dir, c100_pipe, a.out_dir)


if __name__ == '__main__':
    main()
