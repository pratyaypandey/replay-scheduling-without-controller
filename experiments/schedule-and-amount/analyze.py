#!/usr/bin/env python3
"""Paired analysis of schedule-and-amount summaries; writes analysis.json and report.md."""
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
queue = json.loads((HERE / 'queue.json').read_text())
SEEDS = [3782244435, 936550369, 1118981020, 1690402163, 725674767]
CELLS = [('rot5', 0.02), ('rot5', 0.1), ('fashion5', 0.1)]
LRS = ['cosine', 'step', 'warmup_cosine', 'constant', 'reversed_cosine']
METRICS = ['final_average_accuracy', 'stage_average_accuracy']
T = 2.7764451051977987  # Student t 0.975, df 4
CONTRASTS = [('h04_matched', 'linear'), ('h04_matched', 'constant_ramp'), ('h04', 'linear'),
             ('constant_ramp', 'linear'), ('h04_matched', 'h04')]
SENS = ['h04_share0.1', 'h04_share0.3', 'h04_cap0.5', 'h04_cap0.7']


def load():
    runs = {}
    for path in [p for v in queue['main'].values() for p in v] + queue['sensitivity']:
        s = json.loads((HERE / 'summaries' / (Path(path).stem + '.json')).read_text())
        assert s['audit_verdict'] == 'PASS'
        runs[(s['benchmark'], s['buffer'], s['lr_schedule'], s['arm_label'], s['seed'])] = s
    return runs


def paired(a, b):
    d = [x - y for x, y in zip(a, b)]
    m = statistics.fmean(d)
    h = T * statistics.stdev(d) / math.sqrt(len(d))
    return {'mean_pp': m, 'ci95_pp': [m - h, m + h], 'per_seed_diff': d}


def sign(ci):
    return 'above' if ci[0] > 0 else 'below' if ci[1] < 0 else 'spans'


def main():
    runs = load()
    out = {'seeds': SEEDS, 'cells': [], 'sensitivity': [], 'decision': None}
    for bench, buf in CELLS:
        for lr in LRS:
            arms = ('h04', 'h04_matched', 'linear', 'constant_ramp')
            entry = {'benchmark': bench, 'buffer': buf, 'lr_schedule': lr, 'metrics': {}}
            for metric in METRICS:
                vals = {a: [runs[(bench, buf, lr, a, s)][metric] for s in SEEDS] for a in arms}
                entry['metrics'][metric] = {
                    'arm_means': {a: {'mean': statistics.fmean(v), 'per_seed': v,
                                      'replay_total': [runs[(bench, buf, lr, a, s)]['replay_total'] for s in SEEDS]}
                                  for a, v in vals.items()},
                    'contrasts': {f'{x}-minus-{y}': paired(vals[x], vals[y]) for x, y in CONTRASTS}}
                if lr != 'cosine':
                    cos = {a: [runs[(bench, buf, 'cosine', a, s)][metric] for s in SEEDS] for a in ('h04_matched', 'linear')}
                    here = [x - y for x, y in zip(vals['h04_matched'], vals['linear'])]
                    base = [x - y for x, y in zip(cos['h04_matched'], cos['linear'])]
                    entry['metrics'][metric]['q2_change_vs_cosine'] = paired(here, base)
            out['cells'].append(entry)
    for bench, buf in (('rot5', 0.02), ('fashion5', 0.1)):
        for metric in METRICS:
            default = [runs[(bench, buf, 'cosine', 'h04', s)][metric] for s in SEEDS]
            rows = {'h04 (share 0.2, cap 0.6)': {'mean': statistics.fmean(default),
                                                 'replay_total': runs[(bench, buf, 'cosine', 'h04', SEEDS[0])]['replay_total']}}
            for label in SENS:
                v = [runs[(bench, buf, 'cosine', label, s)][metric] for s in SEEDS]
                rows[label] = {'mean': statistics.fmean(v), 'per_seed': v, 'minus_default': paired(v, default),
                               'replay_total': runs[(bench, buf, 'cosine', label, SEEDS[0])]['replay_total']}
            means = [r['mean'] for r in rows.values()]
            share = [rows[k]['mean'] for k in ('h04_share0.1', 'h04 (share 0.2, cap 0.6)', 'h04_share0.3')]
            cap = [rows[k]['mean'] for k in ('h04_cap0.5', 'h04 (share 0.2, cap 0.6)', 'h04_cap0.7')]
            out['sensitivity'].append({'benchmark': bench, 'buffer': buf, 'metric': metric, 'variants': rows,
                                       'spread_all': max(means) - min(means), 'spread_share': max(share) - min(share),
                                       'spread_cap': max(cap) - min(cap)})
    decisive = []
    for c in out['cells']:
        if c['lr_schedule'] in ('step', 'warmup_cosine'):
            ci = c['metrics']['final_average_accuracy']['contrasts']['h04_matched-minus-linear']['ci95_pp']
            decisive.append({'benchmark': c['benchmark'], 'buffer': c['buffer'], 'lr_schedule': c['lr_schedule'],
                             'mean_pp': c['metrics']['final_average_accuracy']['contrasts']['h04_matched-minus-linear']['mean_pp'],
                             'ci95_pp': ci, 'interval': sign(ci)})
    keep = any(d['interval'] == 'above' for d in decisive) and not any(d['interval'] == 'below' for d in decisive)
    out['decision'] = {'verdict': 'KEEP' if keep else 'RETIRE', 'rows': decisive,
                       'rule': 'KEEP iff some step/warmup_cosine final H04-matched minus ramp interval is above zero and none is below zero'}
    q2 = []
    for c in out['cells']:
        m = c['metrics']['final_average_accuracy']
        if c['lr_schedule'] != 'cosine':
            cos = next(x for x in out['cells'] if x['benchmark'] == c['benchmark'] and x['buffer'] == c['buffer'] and x['lr_schedule'] == 'cosine')
            larger = m['contrasts']['h04_matched-minus-linear']['mean_pp'] > cos['metrics']['final_average_accuracy']['contrasts']['h04_matched-minus-linear']['mean_pp']
            q2.append({'benchmark': c['benchmark'], 'buffer': c['buffer'], 'lr_schedule': c['lr_schedule'], 'larger_than_cosine': larger,
                       'interval': sign(m['contrasts']['h04_matched-minus-linear']['ci95_pp'])})
    out['q2_prediction'] = {'rows': [r for r in q2 if r['lr_schedule'] != 'constant'],
                            'holds': all(r['larger_than_cosine'] for r in q2 if r['lr_schedule'] in ('step', 'warmup_cosine', 'reversed_cosine'))
                            and all(r['interval'] == 'above' for r in q2 if r['lr_schedule'] == 'reversed_cosine')}
    (HERE / 'analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    report(out)


def fmt(c):
    return f"{c['mean_pp']:+.3f} [{c['ci95_pp'][0]:+.3f}, {c['ci95_pp'][1]:+.3f}]"


def report(out):
    name = {'final_average_accuracy': 'final', 'stage_average_accuracy': 'stage'}
    lines = ['# Schedule-and-amount results', '',
             f"Decision: **{out['decision']['verdict']}**. Registered rule: {out['decision']['rule']}.", '',
             'All entries are percentage points, paired 95% t intervals over five fresh seeds.', '',
             '## H04-matched minus ramp (Q1 cosine, Q2 others) and other contrasts', '',
             '| Cell | LR | Metric | H04-matched − ramp | H04-matched − constant | H04-default − ramp | constant − ramp | Q2 change vs cosine |',
             '|---|---|---|---|---|---|---|---|']
    for c in out['cells']:
        for metric, m in c['metrics'].items():
            k = m['contrasts']
            q2 = fmt(m['q2_change_vs_cosine']) if 'q2_change_vs_cosine' in m else ''
            lines.append(f"| {c['benchmark']} {c['buffer']:.0%} | {c['lr_schedule']} | {name[metric]} | {fmt(k['h04_matched-minus-linear'])} | "
                         f"{fmt(k['h04_matched-minus-constant_ramp'])} | {fmt(k['h04-minus-linear'])} | {fmt(k['constant_ramp-minus-linear'])} | {q2} |")
    lines += ['', '## Arm means', '', '| Cell | LR | Metric | H04-default | H04-matched | ramp | constant |', '|---|---|---|---|---|---|---|']
    for c in out['cells']:
        for metric, m in c['metrics'].items():
            a = m['arm_means']
            lines.append(f"| {c['benchmark']} {c['buffer']:.0%} | {c['lr_schedule']} | {name[metric]} | " +
                         ' | '.join(f"{a[x]['mean']:.3f}" for x in ('h04', 'h04_matched', 'linear', 'constant_ramp')) + ' |')
    lines += ['', '## Sensitivity (cosine, descriptive)', '', '| Cell | Metric | Variant | Replay/run | Mean | Minus default |', '|---|---|---|---:|---:|---|']
    for s in out['sensitivity']:
        for label, v in s['variants'].items():
            lines.append(f"| {s['benchmark']} {s['buffer']:.0%} | {name[s['metric']]} | {label} | {v['replay_total']} | {v['mean']:.3f} | {fmt(v['minus_default']) if 'minus_default' in v else ''} |")
        lines.append(f"| {s['benchmark']} {s['buffer']:.0%} | {name[s['metric']]} | spread share / cap / all | | {s['spread_share']:.3f} / {s['spread_cap']:.3f} / {s['spread_all']:.3f} | |")
    (HERE / 'report.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
