#!/usr/bin/env python3
"""Stage 3 analysis per registration: decision rules, diagnostics, headroom share."""
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
from build_test import FRESH
from build_sweep import CELLS

T = 2.7764451051977987
METRICS = ['final_average_accuracy', 'stage_average_accuracy']
CONTRASTS = [('two_timescale', 'ramp'), ('smart_plus', 'smart'), ('two_timescale', 'data_share'),
             ('withheld_ramp', 'ramp'), ('oracle', 'ramp'), ('smart', 'ramp'), ('data_share', 'ramp')]


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = statistics.fmean(d)
    h = T * statistics.stdev(d) / math.sqrt(len(d)) if any(x != d[0] for x in d) else 0.0
    return {'mean_pp': m, 'ci95_pp': [m - h, m + h], 'per_seed_diff': d}


def where(ci):
    return 'above' if ci[0] > 0 else 'below' if ci[1] < 0 else 'spans'


def rule(cells, name):
    sides = [where(c['metrics']['final_average_accuracy']['contrasts'][name]['ci95_pp']) for c in cells]
    return sides.count('above') >= 2 and 'below' not in sides


def main():
    queue = json.loads((HERE / 'queue.json').read_text())
    runs = {}
    for path in queue['test']:
        s = json.loads((HERE / 'summaries' / (Path(path).stem + '.json')).read_text())
        assert s['audit_verdict'] == 'PASS'
        runs[(s['arm_label'], s['benchmark'], s['buffer'], s['seed'])] = s
    arms = sorted({k[0] for k in runs})
    out = {'seeds': FRESH, 'cells': []}
    for b, buf in CELLS:
        cell = {'benchmark': b, 'buffer': buf, 'metrics': {}}
        for m in METRICS:
            vals = {a: [runs[(a, b, buf, s)][m] for s in FRESH] for a in arms}
            cell['metrics'][m] = {'arm_means': {a: {'mean': statistics.fmean(v), 'per_seed': v,
                                                    'replay_mean': statistics.fmean(runs[(a, b, buf, s)]['replay_total'] for s in FRESH)}
                                                for a, v in vals.items()},
                                  'contrasts': {f'{x}-minus-{y}': paired(vals[x], vals[y]) for x, y in CONTRASTS}}
        f = cell['metrics']['final_average_accuracy']['contrasts']
        head = f['oracle-minus-ramp']['mean_pp']
        no_headroom = head <= 0 or all(abs(x) == 0 for x in f['oracle-minus-ramp']['per_seed_diff'])
        cell['oracle_headroom_share'] = None if no_headroom else f['two_timescale-minus-ramp']['mean_pp'] / head
        cell['oracle_headroom_note'] = 'no headroom' if no_headroom else f'headroom {head:+.3f}'
        out['cells'].append(cell)
    out['RAMP_WIN'] = rule(out['cells'], 'two_timescale-minus-ramp')
    out['SMART_WIN'] = rule(out['cells'], 'smart_plus-minus-smart')
    (HERE / 'test-analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    report(out)


def fmt(c):
    return f"{c['mean_pp']:+.3f} [{c['ci95_pp'][0]:+.3f}, {c['ci95_pp'][1]:+.3f}]"


def report(out):
    name = {'final_average_accuracy': 'final', 'stage_average_accuracy': 'stage'}
    lines = ['# Held-out-amount stage 3 results', '',
             f"RAMP WIN: **{'yes' if out['RAMP_WIN'] else 'no, REFUTED'}**. SMART WIN: **{'yes' if out['SMART_WIN'] else 'no, REFUTED'}**.",
             'Registration: registrations/held-out-amount.md. Percentage points, paired 95% t over five fresh seeds.', '',
             '| Cell | Metric | 2−1 two-timescale − ramp | 4−3 Smart+ − Smart | 2−5 signal − data share | 6−1 slice cost | 7−1 oracle headroom | headroom share |',
             '|---|---|---|---|---|---|---|---|']
    for c in out['cells']:
        for m, v in c['metrics'].items():
            k = v['contrasts']
            share = '' if m != 'final_average_accuracy' else (c['oracle_headroom_note'] if c['oracle_headroom_share'] is None else f"{c['oracle_headroom_share']:+.2f}")
            lines.append(f"| {c['benchmark']} {c['buffer']:.0%} | {name[m]} | {fmt(k['two_timescale-minus-ramp'])} | {fmt(k['smart_plus-minus-smart'])} | "
                         f"{fmt(k['two_timescale-minus-data_share'])} | {fmt(k['withheld_ramp-minus-ramp'])} | {fmt(k['oracle-minus-ramp'])} | {share} |")
    lines += ['', '## Arm means and replay per run', '', '| Cell | Metric | ' + ' | '.join(['ramp', 'two_timescale', 'smart', 'smart_plus', 'data_share', 'withheld_ramp', 'oracle']) + ' |', '|---|---|' + '---|' * 7]
    for c in out['cells']:
        for m, v in c['metrics'].items():
            a = v['arm_means']
            lines.append(f"| {c['benchmark']} {c['buffer']:.0%} | {name[m]} | " + ' | '.join(f"{a[x]['mean']:.3f}" for x in ['ramp', 'two_timescale', 'smart', 'smart_plus', 'data_share', 'withheld_ramp', 'oracle']) + ' |')
        a = c['metrics']['final_average_accuracy']['arm_means']
        lines.append(f"| {c['benchmark']} {c['buffer']:.0%} | replay | " + ' | '.join(f"{a[x]['replay_mean']:.0f}" for x in ['ramp', 'two_timescale', 'smart', 'smart_plus', 'data_share', 'withheld_ramp', 'oracle']) + ' |')
    (HERE / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:4 + 2 * len(out['cells']) + 4]))


if __name__ == '__main__':
    main()
