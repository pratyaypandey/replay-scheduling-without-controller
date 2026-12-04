#!/usr/bin/env python3
"""W: calibrate h on the existing Rot-5 base curve (peak position only), predict every setting's peak
window from the exact kernel, pick the Perm-5 repeats, and write run configs.

  python3 experiments/section4/w_build.py OUT_DIR     # writes predictions.json, rot5.json, perm5.json, resnet.json

Response in window w is modeled as proportional to the window sum of G (first order, one effective
direction, positive weight), so the predicted peak is argmax_w sum_{s in w} G(s).
The learning rates come from sr_train.lr_schedule itself, so the model and the runs use identical eta_t.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src' / 'scale'), str(ROOT / 'theory' / 'numerics')]
import sr_train as S
from kernel import kernel

W = 12                                   # windows, as in Table 6
BASE_PEAK = 10                           # Table 6 (Rot-5, 2%, base 0.3): peak at window 10 of 12
SEEDS = [3419877453, 2354937578, 3459816274, 3599262228, 2898149723]        # fresh 75..79
RESNET_SEEDS = [3590188665, 2779546320, 3069716599]                         # fresh 80..82
N_ROT5 = 12000                           # examples per Rot-5 task (60000 / 5)

BASE = dict(beta=.9, lr=.01, lr_sched=dict(kind='cosine', min=1e-4), epochs=20, batch=200)
SETTINGS = {                              # one axis at a time; name -> overrides of BASE
    'base': {},
    'beta0_eta': dict(beta=0.), 'beta0.5_eta': dict(beta=.5), 'beta0.95_eta': dict(beta=.95), 'beta0.99_eta': dict(beta=.99),
    'beta0_eff': dict(beta=0., lr=.1, lr_sched=dict(kind='cosine', min=1e-3)),
    'beta0.5_eff': dict(beta=.5, lr=.05, lr_sched=dict(kind='cosine', min=5e-4)),
    'beta0.99_eff': dict(beta=.99, lr=.001, lr_sched=dict(kind='cosine', min=1e-5)),
    'cos0': dict(lr_sched=dict(kind='cosine', min=0.)),
    'floor1e-4': dict(lr_sched=dict(kind='cosine', min=1e-6)),          # eps = 1e-4 relative to lr 0.01
    'step': dict(lr_sched=dict(kind='step', steps=[.5, .75], gamma=.1)),
    'constant': dict(lr_sched=dict(kind='constant')),
    'warmup': dict(lr_sched=dict(kind='warmup', warm=.1, min=1e-4)),
    'R0.5': dict(epochs=10), 'R2': dict(epochs=40), 'R4': dict(epochs=80),
    'batch50': dict(batch=50), 'batch800': dict(batch=800),
    'corner_beta0.99_step': dict(beta=.99, lr_sched=dict(kind='step', steps=[.5, .75], gamma=.1)),
    'corner_beta0_constant': dict(beta=0., lr_sched=dict(kind='constant')),
}
# Aliases (identical runs, not repeated): floor 1e-2 == base (base eps = 1e-4/1e-2 = 1e-2);
# corner 'floor 1e-2 with 4x R' == R4.
ALIASES = {'floor1e-2': 'base', 'corner_floor1e-2_R4': 'R4', 'beta0.9_eta': 'base', 'beta0.9_eff': 'base'}


def full(over, base=BASE):
    c = dict(base); c.update(over); return c


def etas(c, n=N_ROT5, bench='rmnist'):
    R = round(c['epochs'] * n / c['batch'])
    f = S.lr_schedule(c, S.BENCH[bench], R)
    return np.array([f(r) for r in range(R)])


def window_sums(G, Wn=W):
    R = len(G); w = (np.arange(R) * Wn) // R           # the trainer's window rule: (r * W) // R
    return np.array([G[w == k].sum() for k in range(Wn)])


def predict(c, h, Wn=W, n=N_ROT5):
    e = etas(c, n)
    G = kernel(h * e, c['beta'])[0]
    ws = window_sums(G, Wn)
    stable = bool(np.all(h * e < 2 * (1 + c['beta'])))
    return int(np.argmax(ws)) + 1, (ws / np.abs(ws).max()).tolist(), stable


def calibrate():
    hs = np.geomspace(1e-2, 1e3, 4001)
    ok = [h for h in hs if predict(BASE, h)[0] == BASE_PEAK and predict(BASE, h)[2]]
    assert ok, 'no h reproduces the base peak'
    lo, hi = min(ok), max(ok)
    contiguous = all(predict(BASE, h)[0] == BASE_PEAK for h in hs[(hs >= lo) & (hs <= hi)])
    return float(np.sqrt(lo * hi)), float(lo), float(hi), contiguous


def cfg(run_id, bench, seed, over, sched, delta=.02):
    c = full(over)
    return dict(run_id=run_id, benchmark=bench, tasks=5, seed=seed, theta=0.0, memory=dict(kind='fraction', delta=delta),
                schedule=sched, beta=c['beta'], lr=c['lr'], lr_sched=c['lr_sched'], epochs=c['epochs'], batch=c['batch'])


def arms(prefix, bench, over, seeds, Wn=W, delta=.02):
    out = []
    for s in seeds:
        out.append(cfg(f'{prefix}-base0.3-s{s}', bench, s, over, dict(kind='fixed', ratio=.3), delta))
        for w in range(Wn):
            out.append(cfg(f'{prefix}-win{w}-s{s}', bench, s, over, dict(kind='window', base=.3, bump=.3, window=w, windows=Wn), delta))
    return out


def main(outdir):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    h, lo, hi, contig = calibrate()
    pred = {}
    for name, over in SETTINGS.items():
        pk, curve, st = predict(full(over), h)
        pk_lo, pk_hi = predict(full(over), lo)[0], predict(full(over), hi)[0]
        R = round(full(over)['epochs'] * N_ROT5 / full(over)['batch'])
        pred[name] = dict(overrides=over, R=R, predicted_peak=pk, predicted_curve=curve, stable=st,
                          peak_at_h_lo=pk_lo, peak_at_h_hi=pk_hi)
    base_pk, base_curve = pred['base']['predicted_peak'], np.array(pred['base']['predicted_curve'])
    effect = {n: (abs(p['predicted_peak'] - base_pk), float(np.abs(np.array(p['predicted_curve']) - base_curve).sum()))
              for n, p in pred.items() if n != 'base'}
    perm4 = sorted(effect, key=lambda n: (-effect[n][0], -effect[n][1], n))[:4]
    # ResNet anchors (CIFAR-100 paper setting, 10 windows as in item H): beta 0 with eta/(1-beta) fixed, beta 0.9, floor 1e-2
    rbase = dict(beta=.9, lr=.1, lr_sched=dict(kind='cosine', min=1e-4), epochs=20, batch=200)
    ranchor = {'resnet_beta0_eff': dict(beta=0., lr=1.0, lr_sched=dict(kind='cosine', min=1e-3)),
               'resnet_beta0.9': {},
               'resnet_floor1e-2': dict(lr_sched=dict(kind='cosine', min=1e-3))}
    kappa_cal = h * BASE['lr'] * round(BASE['epochs'] * N_ROT5 / BASE['batch'])          # kappa = h eta_0 R (no 1/(1-beta))
    h_res = kappa_cal / (rbase['lr'] * 1000)                                                 # CIFAR-100: R = 20 * 10000 / 200
    for n, over in ranchor.items():
        c0 = dict(rbase); c0.update(over)
        e = etas(c0, n=10000, bench='cifar100'); G = kernel(h_res * e, c0['beta'])[0]; ws = window_sums(G, 10)
        ranchor[n] = dict(overrides=over, predicted_peak=int(np.argmax(ws)) + 1, predicted_curve=(ws / np.abs(ws).max()).tolist(),
                          stable=bool(np.all(h_res * e < 2 * (1 + c0['beta']))))
        print(n, ranchor[n]['predicted_peak'], np.round(ranchor[n]['predicted_curve'], 2))
    res = dict(calibration=dict(h=h, kappa=kappa_cal, h_resnet=h_res, h_range=[lo, hi], contiguous=contig, base_peak=BASE_PEAK, windows=W,
                                source='Table 5 / records/results.tsv response_curve/main, Rot-5 2%, base 0.3, peak window 10 of 12'),
               aliases=ALIASES, settings=pred, perm5_settings=perm4, perm5_effects={n: effect[n] for n in perm4},
               resnet_anchors=ranchor)
    (out / 'predictions.json').write_text(json.dumps(res, indent=1))
    rot = [c for n, over in SETTINGS.items() for c in arms(f's4-W-rot5-{n}', 'rmnist', over, SEEDS)]
    perm = [c for n in ['base'] + perm4 for c in arms(f's4-W-perm5-{n}', 'pmnist', SETTINGS[n], SEEDS)]
    rn = []
    for n, rv in ranchor.items():
        over = rv['overrides']
        for s in RESNET_SEEDS:
            c0 = dict(rbase); c0.update(over)
            mk = lambda rid, sched: dict(run_id=rid, benchmark='cifar100', tasks=5, seed=s, theta=0.0, memory=dict(kind='fraction', delta=.1),
                                         schedule=sched, beta=c0['beta'], lr=c0['lr'], lr_sched=c0['lr_sched'])
            rn.append(mk(f's4-W-{n}-base0.3-s{s}', dict(kind='fixed', ratio=.3)))
            rn += [mk(f's4-W-{n}-win{w}-s{s}', dict(kind='window', base=.3, bump=.3, window=w, windows=10)) for w in range(10)]
    (out / 'rot5.json').write_text(json.dumps(rot)); (out / 'perm5.json').write_text(json.dumps(perm))
    (out / 'resnet.json').write_text(json.dumps([rn[i:i + 4] for i in range(0, len(rn), 4)]))
    print(json.dumps(dict(calibration=res['calibration'], perm5=perm4, n_rot5=len(rot), n_perm5=len(perm), n_resnet=len(rn))))
    for n, p in pred.items():
        print(f"{n:24s} R={p['R']:5d} peak={p['predicted_peak']:2d} (h range: {p['peak_at_h_lo']}-{p['peak_at_h_hi']}) stable={p['stable']} ",
              np.round(p['predicted_curve'], 2))


if __name__ == '__main__':
    main(sys.argv[1])
