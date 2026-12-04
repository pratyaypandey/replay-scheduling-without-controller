#!/usr/bin/env python3
"""H: top-k Hessian eigenpairs of L_old, L_new and L_mix at a saved task boundary (Lanczos on HVPs).

  python3 src/scale/hessian.py CKPT DATA_ROOT OUT_JSON [--n 5000] [--k 20] [--mix 0.3]

L_old: mean cross-entropy over a fixed random subsample of all previous tasks' training data
(tasks 0..t, t = the checkpoint's finished task). L_new: same over task t+1's training data.
L_mix = mix * L_old + (1 - mix) * L_new (HVPs are linear, so this is mix * Hv_old + (1-mix) * Hv_new).
The network is in eval mode (BatchNorm running statistics), inputs are not augmented, the loss is
over all logits (frozen pipeline: loss_mask 'all'), weight decay is excluded (reported separately),
fp32 with TF32 off. Eigenpairs: scipy eigsh (implicitly restarted Lanczos), which='LA'.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, str(Path(__file__).parent))
import sr_train as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('data_root'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=5000); ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--mix', type=float, default=0.3); ap.add_argument('--tol', type=float, default=1e-3)
    a = ap.parse_args()
    if Path(a.out).exists():
        print('exists, skipping'); return
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck['config']; name = cfg['benchmark']; b = S.BENCH[name]; t = ck['task']
    X, Y, TX, TY, tasks = S.load(cfg, dev, a.data_root)
    assert t + 1 < len(tasks), 'boundary needs a next task'
    body, head = S.body_and_head(name, b['classes'])
    body.load_state_dict(ck['body']); head.load_state_dict(ck['head'])
    body = body.to(dev).to(memory_format=torch.channels_last); head = head.to(dev)
    body.eval(); head.eval()
    params = [p for p in list(body.parameters()) + list(head.parameters()) if p.requires_grad]
    P = sum(p.numel() for p in params)
    rng = np.random.default_rng([cfg['seed'], 99, t])
    old_ids = np.concatenate([tasks[j][0] for j in range(t + 1)])
    new_ids = tasks[t + 1][0]
    sub = lambda ids: np.sort(rng.choice(ids, min(a.n, len(ids)), replace=False))
    sets = dict(old=sub(old_ids), new=sub(new_ids))
    gen = torch.Generator(device=dev); gen.manual_seed(0)

    def hvp_set(ids, v):
        out = torch.zeros(P, device=dev, dtype=torch.float32)
        vs = []; off = 0
        for p in params:
            vs.append(v[off:off + p.numel()].view_as(p)); off += p.numel()
        for k in range(0, len(ids), 1000):
            it = torch.from_numpy(ids[k:k + 1000]).to(dev)
            x = S.prepare(name, X[it], False, gen, 'basic')
            loss = F.cross_entropy(head(body(x).float()), Y[it], reduction='sum') / len(ids)
            g = torch.autograd.grad(loss, params, create_graph=True)
            hv = torch.autograd.grad(sum((gi * vi).sum() for gi, vi in zip(g, vs)), params)
            out += torch.cat([h.reshape(-1) for h in hv])
        return out

    calls = dict(n=0)
    res = dict(ckpt=str(a.ckpt), run_id=cfg.get('run_id'), benchmark=name, seed=cfg['seed'], task=t, R=ck['R'],
               lr_at_save=ck['lr'], params=P, n_old=len(sets['old']), n_new=len(sets['new']), mix=a.mix, k=a.k,
               weight_decay=b['wd'], lr0=cfg.get('lr', b['lr']), beta=cfg.get('beta', .9))
    vecs = {}
    for which in ('old', 'new', 'mix'):
        def mv(v, which=which):
            calls['n'] += 1
            v = torch.from_numpy(np.asarray(v, np.float32).reshape(-1)).to(dev)
            if which == 'mix':
                h = a.mix * hvp_set(sets['old'], v) + (1 - a.mix) * hvp_set(sets['new'], v)
            else:
                h = hvp_set(sets[which], v)
            return h.double().cpu().numpy()
        t0 = time.time(); calls['n'] = 0
        op = LinearOperator((P, P), matvec=mv, dtype=np.float64)
        w, U = eigsh(op, k=a.k, which='LA', tol=a.tol, v0=np.random.default_rng(0).standard_normal(P))
        o = np.argsort(w)[::-1]; w, U = w[o], U[:, o]
        vecs[which] = U
        # residual check on the top pair
        r = np.linalg.norm(mv(U[:, 0]) - w[0] * U[:, 0]) / abs(w[0])
        res[which] = dict(eigenvalues=w.tolist(), hvps=calls['n'], seconds=time.time() - t0, top_residual=float(r))
        print(which, np.round(w[:5], 3), calls['n'], f'{time.time() - t0:.0f}s', flush=True)
    k = a.k
    res['overlap_old_new'] = float(np.linalg.norm(vecs['old'].T @ vecs['new']) ** 2 / k)
    res['overlap_old_mix'] = float(np.linalg.norm(vecs['old'].T @ vecs['mix']) ** 2 / k)
    res['overlap_new_mix'] = float(np.linalg.norm(vecs['new'].T @ vecs['mix']) ** 2 / k)
    res['ratio_new_over_old'] = (np.array(res['new']['eigenvalues']) / np.array(res['old']['eigenvalues'])).tolist()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(a.out).replace('.json', '_vecs.npz'), **{w: v.astype(np.float32) for w, v in vecs.items()})
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
