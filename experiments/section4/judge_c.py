#!/usr/bin/env python3
"""Judge a CIFAR-100 response curve against the 4.9 prediction (b9d3daf PREDICTION.md criteria).

  python3 experiments/section4/judge_c.py RUNS_DIR OUT_JSON

RUNS_DIR holds one result JSON per run (any depth); arms: schedule kind 'fixed' (baseline) and 'window'
(w = 0..9 -> window w+1). Response = paired difference vs baseline on the same seed, final average
accuracy (the registered metric); stage-averaged reported alongside. 95% t intervals over seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - h), float(m + h)]


def main(runs, out):
    d = {}
    for f in Path(runs).rglob('*.json'):
        r = json.loads(f.read_text())
        if 'config' not in r or 'final_average_accuracy' not in r:
            continue
        s = r['config']['schedule']
        arm = 'base' if s['kind'] == 'fixed' else int(s['window']) + 1
        d.setdefault(arm, {})[r['config']['seed']] = (r['final_average_accuracy'], r['stage_average_accuracy'])
    seeds = sorted(d['base'])
    W = sorted(k for k in d if k != 'base')
    assert W == list(range(1, 11)), W
    assert all(sorted(d[w]) == seeds for w in W), 'unpaired seeds'
    res = dict(seeds=seeds, windows={})
    for w in W:
        fin = [d[w][s][0] - d['base'][s][0] for s in seeds]; stg = [d[w][s][1] - d['base'][s][1] for s in seeds]
        res['windows'][w] = dict(final=ci(fin), stage=ci(stg), final_per_seed=fin)
    m = np.array([res['windows'][w]['final'][0] for w in W])
    peak = int(np.argmax(m)) + 1; pk = m[peak - 1]
    order = np.argsort(m)[::-1]; top2 = [int(order[0]) + 1, int(order[1]) + 1]
    a, b = res['windows'][top2[0]]['final'], res['windows'][top2[1]]['final']
    overlap = not (a[1] > b[2] or b[1] > a[2])
    crit = {
        'peak_not_in_1_6_and_not_10': bool(7 <= peak <= 9),
        'window10_le_half_peak': bool(m[9] <= .5 * pk),
        'windows1_4_le_30pct_peak': bool(np.all(m[:4] <= .3 * pk)),
    }
    res.update(baseline_final=ci([d['base'][s][0] for s in seeds]), mean_final_response=m.tolist(), peak_window=peak,
               peak_value=float(pk), window10_over_peak=float(m[9] / pk), max_w1_4_over_peak=float(m[:4].max() / pk),
               top_two=top2, top_two_intervals_overlap=overlap, criteria=crit,
               verdict='FAIL' if not all(crit.values()) else ('PASS (peak unresolved: top-two intervals overlap)' if overlap else
                                                              {9: 'PASS', 8: 'PASS (point wrong, band right)', 7: 'PARTIAL'}[peak]),
               stage_peak_window=int(np.argmax([res['windows'][w]['stage'][0] for w in W])) + 1)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ('mean_final_response', 'peak_window', 'window10_over_peak', 'max_w1_4_over_peak',
                                          'top_two', 'top_two_intervals_overlap', 'criteria', 'verdict', 'stage_peak_window')}, indent=0))


if __name__ == '__main__':
    main(*sys.argv[1:])
