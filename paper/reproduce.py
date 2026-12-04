#!/usr/bin/env python3
"""Recompute the paper's main-text numbers at scale from the per-run tables in this repository.

    python3 paper/reproduce.py

Reads experiments/ramp-suffices/runs.tsv.gz and experiments/section4/{C,F}/. Prints Tables 2, 3, 4 (rows at
scale), 6, 7, 13 and 16. Every comparison is paired by seed: mean difference and a two-sided 95% t interval
with n - 1 degrees of freedom (Appendix I). Accuracies are in percentage points.
"""
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = {  # Chen et al. (2026), stage-averaged accuracy, limited memory, base budget
    ('cifar100', 'smart'): 64.58, ('cifar100', 'ramp'): 63.84, ('cifar100', 'union'): 62.30,
    ('tiny', 'smart'): 42.37, ('tiny', 'ramp'): 43.09, ('tiny', 'union'): 41.40,
    ('rmnist', 'smart'): 89.87, ('rmnist', 'ramp'): 89.66, ('rmnist', 'union'): 88.32,
}
SEEDS = [1548469598, 4117124958, 3031821267, 132157976, 1821027904]   # S0..S4 (experiments/ramp-suffices/build.py)
CELL = {'cifar100': 'cifar100-t5-lim-th0', 'tiny': 'tiny-t10-lim-th0', 'rmnist': 'rmnist-t5-lim-th0'}


def runs(path):
    with gzip.open(path, 'rt') as fh:
        rows = list(csv.DictReader(fh, delimiter='\t'))
    for r in rows:
        for k in ('stage_average_accuracy', 'final_average_accuracy'):
            r[k] = float(r[k])
        r['seed'] = int(r['seed'])
    return rows


def by(rows, cell):
    out = defaultdict(dict)
    for r in rows:
        if r['cell'] == cell:
            out[r['arm']][r['seed']] = r
    return out


def mean(x):
    return sum(x) / len(x)


def paired(a, b, metric='stage_average_accuracy', seeds=None):
    """a minus b over shared seeds: (mean, low, high, n)."""
    s = sorted(set(a) & set(b) if seeds is None else seeds)
    d = [a[k][metric] - b[k][metric] for k in s]
    n, m = len(d), mean(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    h = student_t.ppf(.975, n - 1) * sd / math.sqrt(n)
    return m, m - h, m + h, n


def fmt(m, lo=None, hi=None):
    return f'{m:+.2f}' + ('' if lo is None else f' [{lo:+.2f}, {hi:+.2f}]')


def main():
    rs = runs(ROOT / 'experiments/ramp-suffices/runs.tsv.gz')

    print('Table 2. Stage-averaged accuracy, limited memory, base budget; ours, published, gap')
    for bench in ('cifar100', 'tiny', 'rmnist'):
        arms = by(rs, CELL[bench])
        seeds = SEEDS if bench == 'tiny' else SEEDS[:3]   # S0-S2 (S0-S4 for Tiny-ImageNet)
        row = []
        for arm in ('smart', 'ramp', 'union'):
            ours = mean([arms[arm][s]['stage_average_accuracy'] for s in seeds])
            row.append(f'{arm} {ours:.2f} / {PUBLISHED[bench, arm]:.2f} ({ours - PUBLISHED[bench, arm]:+.2f})')
        print(f'  {bench:9s}', '   '.join(row))

    c = by(rs, 'cifar100-t5-lim-th0')
    print('\nTable 3. Frozen schedule (Smart Replay counts from seed S0, replayed on S1-S4) minus live controller')
    print('  stage-averaged', fmt(*paired(c['frozen_s0'], c['smart'])[:3]), ' n =', paired(c['frozen_s0'], c['smart'])[3])
    print('  final         ', fmt(*paired(c['frozen_s0'], c['smart'], 'final_average_accuracy')[:3]))
    print(f"  tuned controller {mean([r['stage_average_accuracy'] for r in c['smart_tuned'].values()]):.2f}"
          f" vs published setting {mean([r['stage_average_accuracy'] for r in c['smart'].values()]):.2f} (5 seeds)")
    sel = sorted((r for r in rs if r['arm'].startswith('sel_')), key=lambda r: -r['stage_average_accuracy'])
    print(f"  selection over {len(sel)} configurations on one seed: best {sel[0]['arm']} ({sel[0]['stage_average_accuracy']:.2f})")

    print('\nTable 4 (at scale). Ramp minus constant ratio, final accuracy')
    diffs = []
    for cell in ('cifar100-t5-lim-th0', 'cifar100-t5-lim-th0.2', 'tiny-t10-lim-th0'):
        a = by(rs, cell)
        for k in ('fixed0.5', 'fixed0.6', 'fixed0.7', 'fixed0.8'):
            m = paired(a['ramp'], a[k], 'final_average_accuracy')
            diffs.append(m[0])
            print(f'  {cell:22s} ramp - {k}: {fmt(*m[:3])} (n = {m[3]})')
    print(f'  range: {min(diffs):+.2f} to {max(diffs):+.2f}')
    m = paired(c['win9'], c['base0.3'], 'final_average_accuracy')
    print(f'  CIFAR-100, +0.3 in the last tenth of each task minus base 0.3: {fmt(*m[:3])}')

    print('\nTable 6. CIFAR-100 response curve: window w minus base 0.3, final accuracy')
    print('  earlier seeds:', ' '.join(f'{paired(c[f"win{w}"], c["base0.3"], "final_average_accuracy")[0]:+.2f}' for w in range(10)))
    rep = defaultdict(dict)
    for r in runs(ROOT / 'experiments/section4/C/runs.tsv.gz'):
        if r['run_id'].startswith('s4-C-'):
            rep[r['run_id'].split('-')[2]][r['seed']] = r
    row = [paired(rep[f'win{w}'], rep['base0.3'], 'final_average_accuracy') for w in range(10)]
    print('  replication:  ', ' '.join(f'{m[0]:+.2f}' for m in row))
    print('    95% lower:  ', ' '.join(f'{m[1]:+.2f}' for m in row))
    print('    95% upper:  ', ' '.join(f'{m[2]:+.2f}' for m in row))

    print('\nTable 7. Ramp (0.2 to 0.8) minus the best Smart Replay variant, stage-averaged accuracy')
    cells = sorted({r['cell'] for r in rs})
    for cell in cells:
        a = by(rs, cell)
        if 'ramp' not in a:
            continue
        variants = [v for v in ('smart', 'smart_d3', 'smart_tuned') if v in a]
        if not variants:
            continue
        best = max(variants, key=lambda v: mean([a[v][s]['stage_average_accuracy'] for s in set(a[v]) & set(a['ramp'])]))
        m = paired(a['ramp'], a[best])
        print(f'  {cell:24s} n = {m[3]}  {fmt(*m[:3])}  (vs {best})')

    print('\nTable 13. Tiny-ImageNet stage-averaged accuracy by budget (ours)')
    for th, label in (('0', 'base'), ('0.1', '+10%'), ('0.2', '+20%')):
        a = by(rs, f'tiny-t10-lim-th{th}')
        print(f'  {label:5s}', '  '.join(f"{arm} {mean([r['stage_average_accuracy'] for r in a[arm].values()]):.2f}" for arm in ('smart', 'ramp', 'union')))

    print('\nTable 16. Ramp end points: alternative minus 0.2-to-0.8 ramp, stage-averaged accuracy')
    for k in ('ramp0.3-0.7', 'ramp0.1-0.7', 'ramp0.3-0.9', 'ramp0.1-0.9'):
        if k in c:
            print(f'  {k}: {fmt(*paired(c[k], c["ramp"])[:3])}')

    print('\nTable 14. Live controller minus frozen schedule across batch size (as recorded by experiments/section4/judge_f.py)')
    j = json.loads((ROOT / 'experiments/section4/F/judgement.json').read_text())
    for b in ('b50', 'b200', 'b800'):
        print(f"  batch {b[1:]:>3s}  R = {j[b]['R']:4d}  stage {fmt(*j[b]['d_stage'])}  final {fmt(*j[b]['d_final'])}")


if __name__ == '__main__':
    main()
