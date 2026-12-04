#!/usr/bin/env python3
"""Judge F per registrations/section4/F.md.  python3 experiments/section4/judge_f.py RUNS_DIR OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

TEST = [34534708, 2484000051, 602697291, 1161245057, 3753680926]


def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - h), float(m + h)]


def main(runs, out):
    g = lambda rid: json.loads((Path(runs) / rid / 'result.json').read_text())
    res = {}; d = {}
    for b in (50, 200, 800):
        L = [g(f's4-F-b{b}-smart-s{s}') for s in TEST]; F = [g(f's4-F-b{b}-frozen-s{s}') for s in TEST]
        src = g(f's4-F-b{b}-smart-source-s3919008099')
        d[b] = np.array([l['stage_average_accuracy'] - f['stage_average_accuracy'] for l, f in zip(L, F)])
        df = [l['final_average_accuracy'] - f['final_average_accuracy'] for l, f in zip(L, F)]
        res[f'b{b}'] = dict(R=src['trace'][0]['updates'], live_stage=ci([l['stage_average_accuracy'] for l in L]),
                            frozen_stage=ci([f['stage_average_accuracy'] for f in F]), live_final=ci([l['final_average_accuracy'] for l in L]),
                            d_stage=ci(d[b]), d_final=ci(df), source_stage=src['stage_average_accuracy'], source_final=src['final_average_accuracy'],
                            replay_share_source=float(np.mean([t['replay_total'] / (t['updates'] * b) for t in src['trace'] if t['pool']])))
    res['d800_minus_d50'] = ci(d[800] - d[50])
    res['pred1_pass'] = not (res['d800_minus_d50'][1] > 0)
    res['pred2_pass'] = res['b800']['d_stage'][1] <= 0 <= res['b800']['d_stage'][2]
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
