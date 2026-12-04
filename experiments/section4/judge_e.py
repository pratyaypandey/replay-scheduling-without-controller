#!/usr/bin/env python3
"""Judge E per registrations/section4/E.md.  python3 experiments/section4/judge_e.py RUNS_DIR EPS_JSON OUT_JSON"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

SEEDS = [3669384878, 125691057, 2563388028, 3096478700, 4010023618]


def ci(x):
    x = np.asarray(x); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(m), float(m - h), float(m + h)]


def main(runs, epsf, out):
    eps = json.loads(Path(epsf).read_text()); res = {}
    get = lambda rid, k: json.loads((Path(runs) / rid / 'result.json').read_text())[k]
    for tag in ('rot5', 'perm5'):
        names = [k.split('/')[1] for k in eps if k.startswith(tag + '/')]
        ref = {s: (get(f's4-E-{tag}-ref-s{s}', 'final_average_accuracy'), get(f's4-E-{tag}-ref-s{s}', 'stage_average_accuracy')) for s in SEEDS}
        D = np.array([[get(f's4-E-{tag}-{n}-s{s}', 'final_average_accuracy') - ref[s][0] for s in SEEDS] for n in names])   # (16, 5)
        Ds = np.array([[get(f's4-E-{tag}-{n}-s{s}', 'stage_average_accuracy') - ref[s][1] for s in SEEDS] for n in names])
        e = np.array([eps[f'{tag}/{n}']['eps'] for n in names])
        G = np.abs(D.mean(1)); rho = float(stats.spearmanr(G, e).statistic)
        rng = np.random.default_rng(3716357879); boots = []
        for _ in range(10000):
            idx = rng.integers(0, 5, 5); boots.append(stats.spearmanr(np.abs(D[:, idx].mean(1)), e).statistic)
        boots = np.array(boots); lo = float(np.nanpercentile(boots, 2.5))
        small = [i for i in range(len(names)) if e[i] <= .02]
        band = {names[i]: dict(eps=float(e[i]), gap=ci(D[i]), inside=bool(-.3 <= ci(D[i])[1] and ci(D[i])[2] <= .3)) for i in small}
        res[tag] = dict(
            ref_final=ci([ref[s][0] for s in SEEDS]),
            perturbations={names[i]: dict(eps=float(e[i]), gap_final=ci(D[i]), gap_stage=ci(Ds[i]),
                                          clip_share_max=max(eps[f'{tag}/{names[i]}']['clip_share'])) for i in range(len(names))},
            spearman=rho, spearman_boot_2_5=lo, spearman_boot_nan=int(np.isnan(boots).sum()),
            pred1_pass=bool(rho >= .5 and lo > 0),
            small_eps=band, small_eps_inside_share=float(np.mean([b['inside'] for b in band.values()])),
            pred2_pass=bool(all(b['inside'] for b in band.values())),
            spearman_stage=float(stats.spearmanr(np.abs(Ds.mean(1)), e).statistic))
        print(tag, f'rho={rho:.3f} boot2.5={lo:.3f} P1={res[tag]["pred1_pass"]} | small-eps n={len(small)} inside={res[tag]["small_eps_inside_share"]:.2f} P2={res[tag]["pred2_pass"]} | stage rho={res[tag]["spearman_stage"]:.3f}')
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
