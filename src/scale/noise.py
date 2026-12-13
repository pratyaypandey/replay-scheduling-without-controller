#!/usr/bin/env python3
"""N: minibatch gradient covariance vs replay ratio at a checkpoint inside a task (descriptive).

  python3 src/scale/noise.py CKPT DATA_ROOT [--vecs H_vecs.npz] [--nb 200] OUT_JSON

For each lambda in {0, .2, .4, .6, .8, 1}: draw nb minibatches of size B (the run's batch), with
round(lambda B) examples from the replay pool (memory of finished tasks, as at that point of training)
and the rest from the current task, exactly as the trainer composes them (augmentation on, train-mode
BatchNorm on a deep copy, so the checkpoint is unchanged). The loss is the training loss (mean CE over
all logits). Reported per lambda: tr Cov(g) = mean ||g - gbar||^2 (unbiased), ||gbar||^2, and, if eigenvectors
are given, the variance of u_i^T g for each eigenvector u_i (old/new/mix sets from src/scale/hessian.py).
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import sr_train as S

LAMS = [0, .2, .4, .6, .8, 1.]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('data_root'); ap.add_argument('out')
    ap.add_argument('--vecs', default=None); ap.add_argument('--nb', type=int, default=200)
    a = ap.parse_args()
    if Path(a.out).exists():
        print('exists, skipping'); return
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck['config']; name = cfg['benchmark']; b = S.BENCH[name]; t = ck['task']
    B = cfg.get('batch', 200)
    X, Y, TX, TY, tasks = S.load(cfg, dev, a.data_root)
    assert ck['memory'], 'checkpoint must be inside a task that has a replay pool'
    pool = np.concatenate(ck['memory']); cur = tasks[t][0]
    body0, head0 = S.body_and_head(name, b['classes'])
    body0.load_state_dict(ck['body']); head0.load_state_dict(ck['head'])
    U = None
    if a.vecs:
        z = np.load(a.vecs); U = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
    rng = np.random.default_rng([cfg['seed'], 77, t, ck['update']])
    gen = torch.Generator(device=dev); gen.manual_seed(int(cfg['seed']) % 2**31)
    res = dict(ckpt=str(a.ckpt), run_id=cfg.get('run_id'), benchmark=name, task=t, update=ck['update'], R=ck['R'],
               lr=ck['lr'], batch=B, nb=a.nb, pool=int(len(pool)), lambdas={})
    for lam in LAMS:
        body = copy.deepcopy(body0).to(dev).to(memory_format=torch.channels_last); head = copy.deepcopy(head0).to(dev)
        body.train(); head.train()
        params = list(body.parameters()) + list(head.parameters())
        nm = int(np.floor(B * lam + .5))
        s1 = None; s2 = 0.0; proj = {k: [] for k in (U or {})}
        for j in range(a.nb):
            idx = np.concatenate([rng.choice(pool, nm, replace=False), rng.choice(cur, B - nm, replace=False)])
            it = torch.from_numpy(idx).to(dev)
            loss = F.cross_entropy(head(body(S.prepare(name, X[it], True, gen, 'basic')).float()), Y[it])
            g = torch.cat([q.reshape(-1) for q in torch.autograd.grad(loss, params)]).double()
            s1 = g if s1 is None else s1 + g; s2 += float(g @ g)
            for k in proj:
                proj[k].append((U[k].double().T @ g).cpu().numpy())
        n = a.nb; mean = s1 / n
        tr = (s2 - n * float(mean @ mean)) / (n - 1)
        out = dict(n_memory=nm, trace_cov=tr, mean_grad_sq=float(mean @ mean))
        for k, v in proj.items():
            v = np.array(v); out[f'proj_var_{k}'] = v.var(axis=0, ddof=1).tolist()
        res['lambdas'][str(lam)] = out
        print(lam, f'tr={tr:.4g}', flush=True)
    t0 = res['lambdas']['0']['trace_cov']
    res['trace_ratio_to_lambda0'] = {k: v['trace_cov'] / t0 for k, v in res['lambdas'].items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
