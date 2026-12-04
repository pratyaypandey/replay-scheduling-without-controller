#!/usr/bin/env python3
"""Uncalibrated C prediction from H (literal model): exact kernel at the measured CIFAR-100 curvatures.

  python3 experiments/section4/c_predict.py HESSIAN_DIR OUT_JSON

Per direction i (all 6 checkpoints x top-20 L_mix eigenvalues, plus weight decay): x_t = (h_i + wd) eta_t with the
paper schedule (R = 1000, lr 0.1 cosine to 1e-4, beta 0.9). G_i is the exact kernel of Theorem 4.2(a), computed in
log scale (the backward row vector is renormalized each step; its log norm is accumulated), because the directions
are unstable at the peak lr and plain floating point overflows. Window response (10 windows, rule (10 r)//R):
resp(w) = sum_i h_i sum_{s in w} G_i(s), evaluated as a signed log-sum-exp. Predicted peak = argmax_w resp(w).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src' / 'scale'), str(ROOT / 'theory' / 'numerics')]
import sr_train as S

R, W, BETA = 1000, 10, .9


def log_kernel(x, beta):
    """Returns (sign, log|G|) for each s, exact up to float rounding of the normalized recursion."""
    sg = np.zeros(len(x)); lg = np.full(len(x), -np.inf)
    w1, w2, L = 1.0, 0.0, 0.0
    for s in range(len(x) - 1, -1, -1):
        g = w1 * x[s] - w2
        sg[s] = np.sign(g); lg[s] = (np.log(abs(g)) + L) if g != 0 else -np.inf
        w1, w2 = w1 * (1 - x[s]) + w2, (w2 - w1 * x[s]) * beta
        n = max(abs(w1), abs(w2)); w1, w2, L = w1 / n, w2 / n, L + np.log(n)
    return sg, lg


def signed_lse(signs, logs):
    """log|sum sign*exp(log)| and its sign."""
    m = np.max(logs[np.isfinite(logs)]) if np.isfinite(logs).any() else -np.inf
    v = np.sum(signs * np.exp(logs - m))
    return (np.sign(v), np.log(abs(v)) + m) if v != 0 else (0.0, -np.inf)


def main(hdir, out):
    lr = S.lr_schedule({}, S.BENCH['cifar100'], R); eta = np.array([lr(r) for r in range(R)])
    win = (np.arange(R) * W) // R
    dirs = []
    for f in sorted(glob.glob(f'{hdir}/cifar100-*.json')):
        r = json.load(open(f))
        dirs += [(h + r['weight_decay'], f) for h in r['mix']['eigenvalues']]
    terms = [[] for _ in range(W)]
    for h, _ in dirs:
        sg, lg = log_kernel(h * eta, BETA)
        for w in range(W):
            s, l = signed_lse(sg[win == w], lg[win == w])
            terms[w].append((s, l + np.log(h)))
    resp = [signed_lse(np.array([t[0] for t in terms[w]]), np.array([t[1] for t in terms[w]])) for w in range(W)]
    val = [s * np.exp(l - max(r[1] for r in resp)) for s, l in resp]      # normalized by the largest magnitude
    pos = [i for i in range(W) if resp[i][0] > 0]
    peak = (max(pos, key=lambda i: resp[i][1]) + 1) if pos else None
    stable_frac = float(np.mean([np.all(h * eta < 2 * (1 + BETA)) for h, _ in dirs]))
    res = dict(n_directions=len(dirs), eta0_h_range=[float(min(h for h, _ in dirs) * .1), float(max(h for h, _ in dirs) * .1)],
               stable_share=stable_frac, window_sign=[float(s) for s, _ in resp], window_log10_abs=[float(l / np.log(10)) for _, l in resp],
               normalized=val, predicted_peak=peak)
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:])
