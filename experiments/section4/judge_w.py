#!/usr/bin/env python3
"""Judge W per registrations/section4/W.md.  python3 experiments/section4/judge_w.py RUNS_DIR PREDICTIONS_JSON OUT_JSON [RESNET_RUNS_DIR]"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats


def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - h), float(m + h)]


def curves(runs, prefix):
    d = {}
    for f in Path(runs).glob(f'{prefix}-*/result.json'):
        m = re.match(rf'{re.escape(prefix)}-(base0\.3|win(\d+))-s(\d+)$', f.parent.name)
        if not m:
            continue
        r = json.loads(f.read_text()); arm = 'base' if m.group(1) == 'base0.3' else int(m.group(2)) + 1
        d.setdefault(arm, {})[int(m.group(3))] = (r['final_average_accuracy'], r['stage_average_accuracy'])
    if 'base' not in d:
        return None
    seeds = sorted(d['base']); W = sorted(k for k in d if k != 'base')
    assert all(sorted(d[w]) == seeds for w in W), prefix
    resp = {w: dict(final=ci([d[w][s][0] - d['base'][s][0] for s in seeds]), stage=ci([d[w][s][1] - d['base'][s][1] for s in seeds])) for w in W}
    m = np.array([resp[w]['final'][0] for w in W]); o = np.argsort(m)[::-1]
    a, b = resp[W[o[0]]]['final'], resp[W[o[1]]]['final']
    return dict(seeds=seeds, windows=len(W), baseline_final=ci([d['base'][s][0] for s in seeds]), response=resp,
                mean_final=m.tolist(), peak=int(W[o[0]]), unresolved=bool(not (a[1] > b[2] or b[1] > a[2])),
                stage_peak=int(W[int(np.argmax([resp[w]['stage'][0] for w in W]))]))


def main(runs, predf, out, resnet_runs=None):
    P = json.loads(Path(predf).read_text()); res = dict(rot5={}, perm5={}, resnet={})
    for name, p in P['settings'].items():
        c = curves(runs, f's4-W-rot5-{name}')
        res['rot5'][name] = dict(predicted=p['predicted_peak'], **c, pass_peak=abs(c['peak'] - p['predicted_peak']) <= 1)
    for name in ['base'] + P['perm5_settings']:
        c = curves(runs, f's4-W-perm5-{name}'); p = P['settings'][name]['predicted_peak']
        res['perm5'][name] = dict(predicted=p, **c, pass_peak=abs(c['peak'] - p) <= 1)
    for name, p in P['resnet_anchors'].items():
        c = curves(resnet_runs, f's4-W-{name}') if resnet_runs else None
        if c:
            res['resnet'][name] = dict(predicted=p['predicted_peak'], **c, pass_peak=abs(c['peak'] - p['predicted_peak']) <= 1)
    R = res['rot5']; pk = {n: R[n]['peak'] for n in R}
    res['pred2_momentum_eta_fixed'] = dict(peak_beta0=pk['beta0_eta'], peak_beta0_9=pk['base'], pass_=pk['base'] > pk['beta0_eta'])
    eff = {n: pk[n] for n in ('beta0_eff', 'beta0.5_eff', 'beta0.99_eff')}
    res['pred3_momentum_eff_fixed'] = dict(peaks=eff, base=pk['base'], pass_=all(abs(v - pk['base']) <= 1 for v in eff.values()))
    mb = R['base']['mean_final']
    res['pred4_floor_last_window'] = dict(w11=mb[10], w12=mb[11], pass_=mb[11] > mb[10])
    for g in ('rot5', 'perm5', 'resnet'):
        v = [x['pass_peak'] for x in res[g].values()]
        res[f'pass_rate_{g}'] = [int(sum(v)), len(v)]
    v = [x['pass_peak'] for g in ('rot5', 'perm5', 'resnet') for x in res[g].values()]
    res['pass_rate_pooled'] = [int(sum(v)), len(v)]
    Path(out).write_text(json.dumps(res, indent=1))
    for g in ('rot5', 'perm5', 'resnet'):
        for n, x in res[g].items():
            r = x['response'][x['peak']]['final']
            print(f"{g:6s} {n:24s} pred={x['predicted']:2d} meas={x['peak']:2d} {'PASS' if x['pass_peak'] else 'fail'} {'(unres)' if x['unresolved'] else '       '} "
                  f"peak resp {r[0]:+.2f} [{r[1]:+.2f},{r[2]:+.2f}] stage-peak={x['stage_peak']}")
    print({k: res[k] for k in res if k.startswith('pass_rate') or k.startswith('pred')})


if __name__ == '__main__':
    main(*sys.argv[1:])
