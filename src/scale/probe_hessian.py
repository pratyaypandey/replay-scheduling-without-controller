#!/usr/bin/env python3
"""Hessian, Edge-of-Stability, and Boundary-Delta Mechanism Probes.

Computes on saved checkpoints (from sr_train.py `save` hook):
  1. Edge-of-stability sharpness trajectory: top-k Hessian eigenvalues of L_old, L_new, L_mix
     and stability product eta_r * h_max(r) across updates r inside a task.
  2. Task disagreement Delta = theta_old - theta_new (comparing a task-boundary checkpoint with
     a lambda=0 new-task endpoint):
       - Effective Rayleigh curvature h_eff = (Delta^T H Delta) / ||Delta||^2 (exact via 1 HVP)
       - Interference energy E_old = 0.5 * Delta^T H_old Delta (explains Perm-5 vs Rot-5 vs CIFAR-100)
       - Exact per-eigendirection projections Delta_i = u_i^T Delta and weights c_i = h_i Delta_i^2
       - Subspace energy fraction sum_{i<=k} Delta_i^2 / ||Delta||^2
  3. Layer-group Hessian overlap & curvature ratio (early / mid / late / head parameter blocks).

Usage:
  python3 src/scale/probe_m4.py CKPT_PATH DATA_ROOT OUT_JSON [--k 10] [--n 4000] [--delta-ckpt PATH] [--layerwise]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.linalg import LinearOperator, eigsh

sys.path.insert(0, str(Path(__file__).parent))
import sr_train as S


def flat_params(body, head):
    return [p for p in list(body.parameters()) + list(head.parameters()) if p.requires_grad]


def group_masks(body, head):
    """Split named parameters into coarse groups: early, mid, late, head."""
    named = [(f'body.{k}', p) for k, p in body.named_parameters() if p.requires_grad] + \
            [(f'head.{k}', p) for k, p in head.named_parameters() if p.requires_grad]
    P = sum(p.numel() for _, p in named)
    groups = {'early': [], 'mid': [], 'late': [], 'head': []}
    body_named = [(k, p) for k, p in named if k.startswith('body.')]
    nb = max(1, len(body_named))
    off = 0
    for idx, (k, p) in enumerate(named):
        sz = p.numel()
        if k.startswith('head.'):
            g = 'head'
        else:
            frac = idx / nb
            g = 'early' if frac < 0.34 else ('mid' if frac < 0.67 else 'late')
        groups[g].append((off, off + sz))
        off += sz
    return P, groups


def make_mask_vec(P, spans, dev):
    m = torch.zeros(P, device=dev, dtype=torch.float32)
    for a, b in spans:
        m[a:b] = 1.0
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('data_root')
    ap.add_argument('out')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--n', type=int, default=4000)
    ap.add_argument('--mix', type=float, default=0.3)
    ap.add_argument('--tol', type=float, default=2e-3)
    ap.add_argument('--delta-ckpt', default=None, help='Checkpoint after lambda=0 new-task training for Delta=theta_old-theta_new')
    ap.add_argument('--layerwise', action='store_true')
    ap.add_argument('--force-in-task', action='store_true', help='Keep (old=0..t-1, new=t) even at upd==R')
    a = ap.parse_args()

    out_p = Path(a.out)
    if out_p.exists():
        print('exists, skipping:', out_p)
        return

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if dev.type == 'cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck['config']
    name = cfg['benchmark']
    b = S.BENCH[name]
    t_ck = int(ck['task'])
    upd = int(ck['update'])
    R = int(ck['R'])
    X, Y, TX, TY, tasks = S.load(cfg, dev, a.data_root)

    # Determine which tasks are "old" vs "new":
    # - At boundary save (end of task t_ck, upd == R): old = 0..t_ck, new = t_ck + 1
    # - Inside a task (upd < R, t_ck >= 1): old = 0..t_ck-1, new = t_ck
    if a.force_in_task:
        assert t_ck >= 1, 'Need at least 1 prior task for old/new Hessian'
        old_tasks = list(range(t_ck))
        new_task = t_ck
        phase = 'in_task'
    elif upd >= R and t_ck + 1 < len(tasks):
        old_tasks = list(range(t_ck + 1))
        new_task = t_ck + 1
        phase = 'boundary'
    else:
        assert t_ck >= 1, 'Need at least 1 prior task for old/new Hessian'
        old_tasks = list(range(t_ck))
        new_task = t_ck
        phase = 'in_task'

    body, head, use_cl = S.body_and_head(name, b['classes'], cfg)
    body.load_state_dict(ck['body']); head.load_state_dict(ck['head'])
    body = body.to(dev)
    if use_cl:
        body = body.to(memory_format=torch.channels_last)
    head = head.to(dev)
    body.eval(); head.eval()

    params = flat_params(body, head)
    P, groups = group_masks(body, head)
    rng = np.random.default_rng([cfg['seed'], 99, new_task])
    old_ids = np.concatenate([tasks[j][0] for j in old_tasks])
    new_ids = tasks[new_task][0]
    sub = lambda ids: np.sort(rng.choice(ids, min(a.n, len(ids)), replace=False))
    sets = dict(old=sub(old_ids), new=sub(new_ids))
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    img_size = cfg.get('img_size')
    pipe = dict(S.PIPELINE, **cfg.get('pipeline', {}))
    seen = tasks[new_task][2]
    loss_mask = pipe['loss_mask'] == 'seen' and b['kind'] == 'class'
    chunk = 250 if (img_size == 224 or name in ('tiny', 'imagenet100')) else 1000

    def fetch_x(idx_np):
        if X.device == dev:
            return X[torch.from_numpy(idx_np).to(dev)]
        return X[torch.from_numpy(idx_np)].to(dev, non_blocking=True)

    arch_str = cfg.get('arch') or ''
    norm_stats = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) if 'augreg' in arch_str else None
    def hvp_set(ids, v_t):
        out = torch.zeros(P, device=dev, dtype=torch.float32)
        vs = []; off = 0
        for p in params:
            vs.append(v_t[off:off + p.numel()].view_as(p)); off += p.numel()
        for k in range(0, len(ids), chunk):
            sl = ids[k:k + chunk]
            it_dev = torch.from_numpy(sl).to(dev)
            x = S.prepare(name, fetch_x(sl), False, gen, 'basic', img_size=img_size, use_channels_last=use_cl, norm_stats=norm_stats)
            o = head(body(x).float())
            if loss_mask:
                o = o[:, :seen]
            loss = F.cross_entropy(o, Y[it_dev], reduction='sum') / len(ids)
            g = torch.autograd.grad(loss, params, create_graph=True)
            hv = torch.autograd.grad(sum((gi * vi).sum() for gi, vi in zip(g, vs)), params)
            out += torch.cat([h.reshape(-1) for h in hv])
        return out

    lr0 = float(cfg.get('lr', b['lr']))
    beta = float(cfg.get('beta', 0.9))
    lr_cur = float(ck['lr'])
    res = dict(
        ckpt=str(a.ckpt), run_id=cfg.get('run_id'), benchmark=name, arch=cfg.get('arch'),
        seed=cfg['seed'], task=t_ck, new_task=new_task, update=upd, R=R, frac=upd / max(1, R),
        phase=phase, lr_cur=lr_cur, lr0=lr0, beta=beta, params=P,
        n_old=len(sets['old']), n_new=len(sets['new']), mix=a.mix, k=a.k,
    )

    vecs = {}
    for which in ('old', 'new', 'mix'):
        calls = [0]
        def mv(v_np, which=which):
            calls[0] += 1
            vt = torch.from_numpy(np.asarray(v_np, np.float32).reshape(-1)).to(dev)
            if which == 'mix':
                h = a.mix * hvp_set(sets['old'], vt) + (1.0 - a.mix) * hvp_set(sets['new'], vt)
            else:
                h = hvp_set(sets[which], vt)
            return h.double().cpu().numpy()
        t0 = time.time()
        op = LinearOperator((P, P), matvec=mv, dtype=np.float64)
        w, U = eigsh(op, k=a.k, which='LA', tol=a.tol, v0=np.random.default_rng(0).standard_normal(P))
        o = np.argsort(w)[::-1]; w, U = w[o], U[:, o]
        vecs[which] = U
        r_err = np.linalg.norm(mv(U[:, 0]) - w[0] * U[:, 0]) / max(abs(w[0]), 1e-12)
        res[which] = dict(
            eigenvalues=w.tolist(),
            eta_cur_h=(lr_cur * w).tolist(),
            eta0_h=(lr0 * w).tolist(),
            hvps=calls[0], seconds=time.time() - t0, top_residual=float(r_err),
        )
        print(f'[{which}] top3={np.round(w[:3], 2)} eta_cur*h_max={lr_cur*w[0]:.3f} ({time.time()-t0:.1f}s)', flush=True)

    k = a.k
    res['overlap_old_new'] = float(np.linalg.norm(vecs['old'].T @ vecs['new']) ** 2 / k)
    res['overlap_old_mix'] = float(np.linalg.norm(vecs['old'].T @ vecs['mix']) ** 2 / k)
    res['overlap_new_mix'] = float(np.linalg.norm(vecs['new'].T @ vecs['mix']) ** 2 / k)
    res['ratio_new_over_old'] = (np.array(res['new']['eigenvalues']) / np.maximum(np.array(res['old']['eigenvalues']), 1e-12)).tolist()
    res['median_ratio_new_over_old'] = float(np.median(res['ratio_new_over_old']))

    # --- Task disagreement Delta = theta_old - theta_new ---
    if a.delta_ckpt:
        ck2 = torch.load(a.delta_ckpt, map_location=dev, weights_only=False)
        body2, head2, _ = S.body_and_head(name, b['classes'], cfg)
        body2.load_state_dict(ck2['body']); head2.load_state_dict(ck2['head'])
        body2 = body2.to(dev); head2 = head2.to(dev)
        p1 = torch.cat([p.detach().reshape(-1) for p in params]).float()
        p2 = torch.cat([p.detach().reshape(-1) for p in flat_params(body2, head2)]).float()
        delta = p1 - p2
        delta_norm_sq = float(delta @ delta)
        hv_old = hvp_set(sets['old'], delta)
        hv_new = hvp_set(sets['new'], delta)
        hv_mix = a.mix * hv_old + (1.0 - a.mix) * hv_new
        q_old = float(delta @ hv_old)
        q_new = float(delta @ hv_new)
        q_mix = float(delta @ hv_mix)
        h_eff_old = q_old / max(delta_norm_sq, 1e-12)
        h_eff_new = q_new / max(delta_norm_sq, 1e-12)
        h_eff_mix = q_mix / max(delta_norm_sq, 1e-12)
        d_np = delta.double().cpu().numpy()
        proj_mix = vecs['mix'].T @ d_np
        eigs_mix = np.array(res['mix']['eigenvalues'])
        c_top = (eigs_mix * (proj_mix ** 2)).tolist()
        top_disp_frac = float(np.sum(proj_mix ** 2) / max(delta_norm_sq, 1e-12))
        top_energy_frac = float(np.sum(c_top) / max(abs(q_mix), 1e-12))
        eff_scale = lr0 * R / max(1.0 - beta, 1e-6)
        res['delta_analysis'] = dict(
            delta_ckpt=str(a.delta_ckpt),
            delta_norm=float(math.sqrt(delta_norm_sq)),
            delta_norm_sq=delta_norm_sq,
            quad_old=q_old, quad_new=q_new, quad_mix=q_mix,
            h_eff_old=h_eff_old, h_eff_new=h_eff_new, h_eff_mix=h_eff_mix,
            kappa_eff_mix=float(h_eff_mix * eff_scale),
            kappa_eff_old=float(h_eff_old * eff_scale),
            kappa_top1=float(eigs_mix[0] * eff_scale),
            delta_proj_mix=proj_mix.tolist(),
            c_top_mix=c_top,
            top_k_displacement_frac=top_disp_frac,
            top_k_energy_frac=top_energy_frac,
        )
        print(f"[delta] ||Delta||={math.sqrt(delta_norm_sq):.3f} h_eff_mix={h_eff_mix:.3f} "
              f"kappa_eff={h_eff_mix*eff_scale:.1f} vs kappa_top1={eigs_mix[0]*eff_scale:.1f} "
              f"top_k_disp={top_disp_frac:.4f} top_k_energy={top_energy_frac:.4f}", flush=True)

    # --- Optional layerwise top-5 Hessian overlap ---
    if a.layerwise:
        lw = {}
        k_lw = min(5, a.k)
        for gname, spans in groups.items():
            if not spans:
                continue
            mask_t = make_mask_vec(P, spans, dev)
            g_vecs = {}
            g_eigs = {}
            for which in ('old', 'new'):
                def mv_g(v_np, which=which, mask_t=mask_t):
                    vt = torch.from_numpy(np.asarray(v_np, np.float32).reshape(-1)).to(dev) * mask_t
                    h = hvp_set(sets[which], vt) * mask_t
                    return h.double().cpu().numpy()
                op_g = LinearOperator((P, P), matvec=mv_g, dtype=np.float64)
                wg, Ug = eigsh(op_g, k=k_lw, which='LA', tol=5e-3, v0=np.random.default_rng(1).standard_normal(P))
                og = np.argsort(wg)[::-1]
                g_eigs[which] = wg[og].tolist()
                g_vecs[which] = Ug[:, og]
            ov = float(np.linalg.norm(g_vecs['old'].T @ g_vecs['new']) ** 2 / k_lw)
            lw[gname] = dict(
                n_params=sum(b - a for a, b in spans),
                overlap_old_new=ov,
                old_top=g_eigs['old'],
                new_top=g_eigs['new'],
                top1_ratio=float(g_eigs['new'][0] / max(g_eigs['old'][0], 1e-12)),
            )
            print(f"[layer:{gname}] overlap={ov:.3f} old_top1={g_eigs['old'][0]:.2f} new_top1={g_eigs['new'][0]:.2f}", flush=True)
        res['layerwise'] = lw

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=1))
    print('Wrote', out_p, flush=True)


if __name__ == '__main__':
    main()
