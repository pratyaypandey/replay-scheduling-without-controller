#!/usr/bin/env python3
"""Build every run config for the ramp-suffices batch, grouped into GPU packs per wave.

  python3 experiments/ramp-suffices/build.py            # writes configs/<wave>.json and configs/all.json
Wave 3 item K needs wave 1's Smart trajectory: build.py --frozen <summary.json> adds it.
Item L's test runs need the selection: build.py --tuned GAMMA DRHO adds them.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
SEEDS = [1548469598, 4117124958, 3031821267, 132157976, 1821027904]   # fresh indices 15..19
SELECT = 1833488393                                                    # fresh index 20 (item L selection only)
PACK = {'rmnist': 9, 'cifar100': 4, 'cifar10': 4, 'tiny': 1}

LIM, UNL = dict(kind='fraction', delta=.1), dict(kind='all')
SMART = dict(kind='smart', tau=.2, drho=2., gamma=1., z=50)            # paper, limited memory
SMART_UNL = dict(kind='smart', tau=.5, drho=.5, gamma=1., z=50)        # paper, unlimited memory
RAMP = dict(kind='linear', lo=.2, hi=.8)
UNION = dict(kind='union')


def fixed(v):
    return dict(kind='fixed', ratio=v)


def cfg(item, bench, seed, arm, sched, mem=LIM, theta=0., tasks=None):
    tasks = tasks or {'cifar100': 5, 'cifar10': 5, 'tiny': 10, 'rmnist': 5}[bench]
    mtag = 'lim' if mem['kind'] == 'fraction' else 'unl' if mem['kind'] == 'all' else f"k{mem['size']}"
    cell = f"{bench}-t{tasks}-{mtag}-th{theta:g}"
    return dict(run_id=f'{cell}-{arm}-s{seed}-p1', pipeline_version='p1', item=item, cell=cell, arm=arm, benchmark=bench, tasks=tasks,
                seed=seed, theta=theta, memory=mem, schedule=sched)


def items():
    S3, S5 = SEEDS[:3], SEEDS
    w1 = [cfg('W1', b, s, a, sc) for b in ('cifar100', 'rmnist') for s in S3
          for a, sc in (('smart', SMART), ('ramp', RAMP), ('union', UNION))]
    out = {'wave1': w1}
    w2 = []
    tri = (('smart', SMART), ('ramp', RAMP), ('union', UNION))
    w2 += [cfg('A', 'tiny', s, a, sc, theta=th) for th in (0., .2) for s in S3 for a, sc in tri]
    fixeds = [(f'fixed{v:g}', fixed(v)) for v in (.5, .6, .7, .8)]
    w2 += [cfg('B', 'cifar100', s, a, sc) for s in S5 for a, sc in fixeds + [('smart_d3', dict(SMART, drho=3.))]]
    w2 += [cfg('B', 'cifar100', s, a, sc) for s in SEEDS[3:] for a, sc in tri]
    w2 += [cfg('C', 'cifar100', s, a, sc, theta=.2) for s in S3 for a, sc in fixeds + [('smart_d3', dict(SMART, drho=3.))] + list(tri)]
    w2 += [cfg('D', 'cifar100', s, f'ramp{lo:g}-{hi:g}', dict(kind='linear', lo=lo, hi=hi))
           for s in S3 for lo, hi in ((.1, .7), (.3, .9), (.3, .7), (.1, .9))]
    w2 += [cfg('E', 'tiny', s, a, sc, theta=th) for th in (0., .2) for s in SEEDS[3:] for a, sc in tri]
    w2 += [cfg('E', 'tiny', s, a, sc, theta=.1) for s in S5 for a, sc in tri]
    w2 += [cfg('F', 'tiny', s, a, sc) for s in S3 for a, sc in fixeds]
    w2 += [cfg('G', 'cifar100', s, a, sc, mem=UNL) for s in S3 for a, sc in (('smart', SMART_UNL), ('ramp', RAMP), ('union', UNION))]
    w2 += [cfg('H', 'cifar100', s, 'base0.3', fixed(.3)) for s in S5]
    w2 += [cfg('H', 'cifar100', s, f'win{w}', dict(kind='window', base=.3, bump=.3, window=w, windows=10)) for s in S5 for w in range(10)]
    w2 += [cfg('I', b, s, a, sc, mem=dict(kind='fixed', size=k)) for b in ('cifar10', 'cifar100') for k in (200, 500, 5120)
           for s in S3 for a, sc in (('ramp', RAMP), ('fixed0.5', fixed(.5)), ('smart', SMART))]
    w2 += [cfg('J', 'cifar100', s, a, sc, tasks=20) for s in S3 for a, sc in (('ramp', RAMP), ('fixed0.5', fixed(.5)), ('smart', SMART))]
    w2 += [cfg('L', 'cifar100', SELECT, f'sel_g{g:g}_d{d:g}', dict(SMART, gamma=g, drho=d))
           for g in (.1, 1, 10, 100, 1000) for d in (0, .5, 2, 4)]
    out['wave2'] = w2
    return out


def pack(runs):
    """Tiny-ImageNet one per GPU; others grouped by benchmark, PACK[b] per GPU."""
    packs = []
    for b in ('tiny', 'cifar100', 'cifar10', 'rmnist'):
        rs = [r for r in runs if r['benchmark'] == b]
        packs += [rs[i:i + PACK[b]] for i in range(0, len(rs), PACK[b])]
    return packs


def main():
    d = HERE / 'configs'; d.mkdir(exist_ok=True)
    waves = items()
    extra = []
    if '--frozen' in sys.argv:   # item K: Smart's realized replay counts on seed S0, replayed on S1..S4
        src = json.loads(Path(sys.argv[sys.argv.index('--frozen') + 1]).read_text())
        assert src['config']['arm'] == 'smart' and src['config']['seed'] == SEEDS[0] and src['config']['cell'] == 'cifar100-t5-lim-th0'
        counts = {str(t['task']): t['replay'] for t in src['trace'] if t['pool']}
        extra += [cfg('K', 'cifar100', s, 'frozen_s0', dict(kind='frozen', counts=counts, source=src['config']['run_id'])) for s in SEEDS[1:]]
    if '--tuned' in sys.argv:    # item L test runs
        i = sys.argv.index('--tuned'); g, dr = float(sys.argv[i + 1]), float(sys.argv[i + 2])
        extra += [cfg('L', 'cifar100', s, 'smart_tuned', dict(SMART, gamma=g, drho=dr)) for s in SEEDS]
    if extra:
        waves['wave3'] = extra
    allruns = [r for w in waves.values() for r in w]
    ids = [r['run_id'] for r in allruns]
    assert len(ids) == len(set(ids)), 'duplicate run ids'
    for w, runs in waves.items():
        (d / f'{w}.json').write_text(json.dumps(pack(runs), indent=1))
        print(w, len(runs), 'runs', len(pack(runs)), 'packs', {b: sum(r['benchmark'] == b for r in runs) for b in PACK})


if __name__ == '__main__':
    main()
