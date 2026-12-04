#!/usr/bin/env python3
"""Stage 2 development tables from summaries (validation accuracy, design seeds)."""
import json
import statistics
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUE = json.loads((HERE / 'queue.json').read_text())
DESIGN = [2896159176, 1144656215, 4233995951, 123551664, 3826667111]
CELLS = [('rot5', 0.02), ('rot5', 0.1), ('fashion5', 0.02), ('fashion5', 0.1), ('hetero10', 0.02), ('perm5', 0.02)]


def load(key):
    out = {}
    for path in QUEUE[key]:
        s = json.loads((HERE / 'summaries' / (Path(path).stem + '.json')).read_text())
        out[(s['arm_label'], s['benchmark'], s['buffer'], s['seed'])] = s
    return out


def mean(xs):
    return statistics.fmean(xs)


def cell_means(runs, label, metric='final_average_accuracy'):
    return {(b, buf): mean(s[metric] for (l, bb, bf, _), s in runs.items() if l == label and (bb, bf) == (b, buf)) for b, buf in CELLS}


def signal_scale():
    runs = load('dev_withheld')
    print('signal (pp forgetting on withheld slice per task), withheld ramp c=1/2:')
    for b, buf in CELLS:
        sig = [float(Fraction(t['signal'])) for (_, bb, bf, _), s in runs.items() if (bb, bf) == (b, buf) for t in s['held_out_trace']]
        by_task = {}
        for (_, bb, bf, _), s in runs.items():
            if (bb, bf) == (b, buf):
                for t in s['held_out_trace']:
                    by_task.setdefault(t['domain'], []).append(float(Fraction(t['signal'])))
        print(f'  {b} {buf}: mean {mean(sig):6.2f} sd {statistics.stdev(sig):5.2f} min {min(sig):6.2f} max {max(sig):6.2f}  by task',
              ' '.join(f'{d}:{mean(v):.1f}' for d, v in sorted(by_task.items())))


def smart_selection():
    runs = load('dev_smart_tune')
    chosen = {}
    for buf in (0.02, 0.1):
        scores = {}
        for (label, b, bf, _), s in runs.items():
            if b == 'fashion5' and bf == buf:
                scores.setdefault(tuple(s['parameter']), []).append(s['final_average_accuracy'])
        table = sorted(((mean(v), g, r) for (g, r), v in scores.items()), key=lambda x: (-x[0], x[1], x[2]))
        assert all(len(v) == 5 for v in scores.values()) and len(scores) == 20
        chosen[('fashion5', buf)] = [table[0][1], table[0][2]]
        print(f'Fashion {buf}: best {table[0][1:]} mean val final {table[0][0]:.3f}; next', [(round(m, 3), g, r) for m, g, r in table[1:4]])
    return chosen


def references():
    ramp, withheld, share, smart = load('dev_ramp'), load('dev_withheld'), load('dev_datashare'), load('dev_smart_tune')
    rm = cell_means(ramp, 'ramp')
    print('cell            ramp   withheld-ramp  datashare-ramp  (validation final)')
    for c in CELLS:
        print(f'  {c[0]:9}{c[1]:<5} {rm[c]:6.2f} {cell_means(withheld, "withheld")[c]-rm[c]:+8.3f} {cell_means(share, "datashare")[c]-rm[c]:+10.3f}')


SMART_BASE = {('rot5', 0.02): [1000.0, 4.0], ('rot5', 0.1): [1000.0, 0.0], ('perm5', 0.02): [100.0, 4.0],
              ('hetero10', 0.02): [10.0, 4.0], ('fashion5', 0.02): [1.0, 0.0], ('fashion5', 0.1): [10.0, 0.0]}


def grid_scores(key, reference):
    """Per configuration: per-cell mean paired difference against reference[(cell, seed)], and its mean over cells."""
    runs = load(key)
    rows = []
    for label in sorted({k[0] for k in runs}):
        per_cell = {f'{b} {buf}': mean(runs[(label, b, buf, s)]['final_average_accuracy'] - reference[(b, buf, s)]
                                       for s in DESIGN) for b, buf in CELLS}
        rows.append({'label': label, 'method_parameters': runs[(label, *CELLS[0], DESIGN[0])]['method_parameters'],
                     'mean_over_cells': mean(per_cell.values()), 'per_cell': per_cell})
    rows.sort(key=lambda r: -r['mean_over_cells'])
    return rows


def everything():
    ramp, smart = load('dev_ramp'), load('dev_smart_tune')
    ramp_ref = {(b, f, s): v['final_average_accuracy'] for (_, b, f, s), v in ramp.items()}
    smart_ref = {(b, f, s): v['final_average_accuracy'] for (_, b, f, s), v in smart.items()
                 if [float(x) for x in v['parameter']] == SMART_BASE[(b, f)]}
    assert len(ramp_ref) == len(smart_ref) == 30
    fashion = {}
    for (_, b, f, s), v in smart.items():
        if b == 'fashion5':
            fashion.setdefault(f, {}).setdefault(str(v['parameter']), []).append(v['final_average_accuracy'])
    out = {'selection': 'validation final accuracy, design seeds, highest mean over the six cells of the paired mean difference against the base',
           'B_against_published_ramp': grid_scores('dev_B', ramp_ref),
           'C_against_tuned_smart': grid_scores('dev_C', smart_ref),
           'controls_against_published_ramp': {k: grid_scores(k, ramp_ref)[0] for k in ('dev_withheld', 'dev_datashare')},
           'fashion_smart_grid_validation_final': {str(f): {p: mean(v) for p, v in sorted(g.items(), key=lambda x: -mean(x[1]))} for f, g in fashion.items()},
           'smart_base': {f'{b} {f}': v for (b, f), v in SMART_BASE.items()}}
    out['frozen'] = {'two_timescale': out['B_against_published_ramp'][0]['method_parameters'],
                     'smart_plus': {k: out['C_against_tuned_smart'][0]['method_parameters'][k] for k in ('k_rho', 'tol')}}
    out['configurations_tried'] = {'B': len(out['B_against_published_ramp']), 'C': len(out['C_against_tuned_smart']),
                                   'smart_fashion': sum(len(g) for g in out['fashion_smart_grid_validation_final'].values())}
    (HERE / 'dev-analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out['frozen']), out['configurations_tried'])


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'refs':
        signal_scale(); references(); smart_selection()
    else:
        everything()
