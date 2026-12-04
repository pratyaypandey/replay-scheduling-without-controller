#!/usr/bin/env python3
"""Stage 1 gate: best center per cell against c = 1/2, paired 95% t over design seeds."""
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = 2.7764451051977987
CENTERS = ['3/10', '2/5', '1/2', '3/5', '7/10']
METRICS = ['final_average_accuracy', 'stage_average_accuracy']


def main():
    runs = {}
    for path in json.loads((HERE / 'queue.json').read_text())['sweep']:
        s = json.loads((HERE / 'summaries' / (Path(path).stem + '.json')).read_text())
        runs[(s['benchmark'], s['buffer'], s['center'], s['seed'])] = s
    # c = 1/2 must reproduce confirm-h04 linear exactly where it exists
    repro = 0
    for (b, buf, c, seed), s in runs.items():
        old = ROOT / f'experiments/confirm-h04/summaries/{b}_b{buf:.2f}_s{seed}_linear.json'
        if c == '1/2' and old.exists():
            o = json.loads(old.read_text())
            for m in METRICS:
                assert abs(o[m] - s[m]) <= 1e-9, (b, buf, seed, m)
            repro += 1
    seeds = sorted({k[3] for k in runs})
    cells = sorted({(k[0], k[1]) for k in runs})
    out = {'reproduced_linear_runs': repro, 'cells': []}
    for b, buf in cells:
        cell = {'benchmark': b, 'buffer': buf}
        for m in METRICS:
            means = {c: statistics.fmean(runs[(b, buf, c, s)][m] for s in seeds) for c in CENTERS}
            cell[m] = {'means': means}
        best = max(CENTERS, key=lambda c: cell['final_average_accuracy']['means'][c])
        cell['best_center'] = best
        for m in METRICS:
            d = [runs[(b, buf, best, s)][m] - runs[(b, buf, '1/2', s)][m] for s in seeds]
            mean = statistics.fmean(d)
            h = T * statistics.stdev(d) / math.sqrt(len(d)) if best != '1/2' else 0.0
            cell[m]['best_minus_half'] = {'mean_pp': mean, 'ci95_pp': [mean - h, mean + h], 'per_seed': d}
        out['cells'].append(cell)
    passing = [c for c in out['cells'] if c['final_average_accuracy']['best_minus_half']['mean_pp'] >= 0.3]
    out['gate'] = {'cells_with_lead_ge_0.3': [f"{c['benchmark']} {c['buffer']}" for c in passing], 'passes': len(passing) >= 2}
    (HERE / 'sweep-analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    print('reproduced c=1/2 vs confirm-h04 linear:', repro)
    print(f"{'cell':<14}{'best':>6}  {'final best-0.5':<30}{'stage best-0.5':<30} means final by c")
    for c in out['cells']:
        f, s = c['final_average_accuracy'], c['stage_average_accuracy']
        fm = lambda x: f"{x['mean_pp']:+.3f} [{x['ci95_pp'][0]:+.3f}, {x['ci95_pp'][1]:+.3f}]"
        print(f"{c['benchmark']+' '+str(c['buffer']):<14}{c['best_center']:>6}  {fm(f['best_minus_half']):<30}{fm(s['best_minus_half']):<30}",
              ' '.join(f"{k}:{v:.2f}" for k, v in f['means'].items()))
    print('GATE', 'PASS' if out['gate']['passes'] else 'FAIL', out['gate']['cells_with_lead_ge_0.3'])


if __name__ == '__main__':
    main()
