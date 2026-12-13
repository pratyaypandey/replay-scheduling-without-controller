#!/usr/bin/env python3
"""Build mechanism Assumption Validation & MNIST-vs-CIFAR-100 Mechanism Suite.

Three sub-experiments:
  1. Edge-of-Stability Sharpness Trajectory (`m4_eos`):
     Save checkpoints across updates frac in {0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0}
     during Task 2 (t=1) and Task 4 (t=3) on CIFAR-100 ResNet-18, Rot-5 MLP, and ViT-S/16 (3 seeds each).
  2. Task Disagreement Delta = theta_old - theta_new & Layer-wise Hessian Overlap (`m4_delta`):
     Run lambda=0 pure-new-task endpoints on Task 2 (stop_after_task=2) from same seeds on
     Rot-5 MLP, Perm-5 MLP, CIFAR-100 ResNet-18, and ViT-S/16 (3 seeds each).
  3. BatchNorm vs GroupNorm / Frozen-BN Window-10 Response Curve (`m4_bn`):
     - GroupNorm ResNet-18 (`norm='gn'`): full 10-window response curve on CIFAR-100 (5 seeds T0..T4)
     - BatchNorm ResNet-18 with BN frozen in window 10 (`freeze_bn_last_window=True`):
       base0.3 + windows 6,7,8,9 (5 seeds T0..T4)

Usage:
  python3 src/experiments/mechanism/build.py [--pipeline-json PIPE.json]
"""
import argparse
import json
from pathlib import Path

SEEDS3 = [104729001, 209458003, 314187007]   # T0..T2
SEEDS5 = [104729001, 209458003, 314187007, 418916011, 523645013]   # T0..T4
LIM = dict(kind='fraction', delta=0.1)
EOS_FRACS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pipeline-json', default=None)
    ap.add_argument('--out-dir', default=str(Path(__file__).parent))
    a = ap.parse_args()
    c100_pipe = (json.loads(Path(a.pipeline_json).read_text()).get('cifar100', dict(init='kaiming_normal'))
                 if a.pipeline_json else dict(init='kaiming_normal'))

    train_cfgs = []
    probe_jobs = []

    # --- 1 & 2: EOS trajectory + Delta=theta_old-theta_new runs ---
    specs = [
        ('c100_res18', 'cifar100', 5, LIM, dict(**c100_pipe)),
        ('rot5_mlp',   'rmnist',   5, dict(kind='fraction', delta=0.02), dict()),
        ('perm5_mlp',  'pmnist',   5, dict(kind='fraction', delta=0.02), dict()),
        ('c100_vit',   'cifar100', 5, LIM, dict(
            arch='timm:vit_small_patch16_224.augreg_in21k', pretrained=True, img_size=224,
            opt='adamw', lr=1e-4, wd=0.01, epochs=10, batch=200,
            lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
            pipeline=dict(precision='bf16', aug='basic'))),
    ]

    for tag, bench, tasks, mem, kw in specs:
        pts_eos = [[0, 1.0]] + [[1, f] for f in EOS_FRACS] + ([[3, f] for f in [0.0, 0.1, 0.5, 0.9, 1.0]] if tag == 'c100_res18' else [])
        for s in SEEDS3:
            rid_main = f'm4-eos-{tag}-s{s}'
            train_cfgs.append(dict(
                run_id=rid_main, cell=f'm4_eos_{tag}', arm='base0.3', benchmark=bench, tasks=tasks,
                seed=s, theta=0.0, memory=mem, schedule=dict(kind='fixed', ratio=0.3),
                stop_after_task=(4 if tag == 'c100_res18' else 2),
                save=dict(points=pts_eos), **kw
            ))
            rid_lam0 = f'm4-lam0-{tag}-s{s}'
            train_cfgs.append(dict(
                run_id=rid_lam0, cell=f'm4_lam0_{tag}', arm='lam0', benchmark=bench, tasks=tasks,
                seed=s, theta=0.0, memory=mem, schedule=dict(kind='fixed', ratio=0.0),
                stop_after_task=2, save=dict(points=[[1, 1.0]]), **kw
            ))
            # Boundary probe (task 0 end -> task 1) with Delta & layerwise overlap
            probe_jobs.append(dict(
                id=f'probe-{tag}-s{s}-t0_end', tag=tag, seed=s, kind='boundary_delta',
                ckpt_run=rid_main, ckpt_file='t0_r*', delta_run=rid_lam0, delta_file='t1_r*',
                layerwise=True, k=10, n=3000 if tag == 'c100_vit' else 4000
            ))
            # EOS trajectory probes during Task 2 (skip perm5 to save time; focus on c100_res18, rot5_mlp, c100_vit)
            if tag in ('c100_res18', 'rot5_mlp', 'c100_vit'):
                fracs = EOS_FRACS if (s == SEEDS3[0] or tag == 'c100_res18') else [0.0, 0.2, 0.6, 0.9, 1.0]
                for f in fracs:
                    probe_jobs.append(dict(
                        id=f'probe-{tag}-s{s}-t1_f{f:g}', tag=tag, seed=s, kind='eos_traj',
                        ckpt_run=rid_main, task=1, frac=f, layerwise=False,
                        k=8, n=2000 if tag == 'c100_vit' else 3000
                    ))

    # --- 3: BatchNorm vs GroupNorm & Frozen-BN Window-10 Response Curve ---
    for s in SEEDS5:
        # GroupNorm ResNet-18 (lr=0.03 + warmup, verified in M1b) 10-window response curve
        gn_kw = dict(init='kaiming_normal', zero_init_residual=True, norm='gn', lr=0.03,
                     lr_sched=dict(kind='warmup', warm=0.05, min=1e-4), pipeline=dict(loss_mask='seen'))
        train_cfgs.append(dict(
            run_id=f'm4-gn-base0.3-s{s}', cell='m4_gn_rc', arm='rc_base0.3', benchmark='cifar100', tasks=5,
            seed=s, theta=0.0, memory=LIM, schedule=dict(kind='fixed', ratio=0.3), **gn_kw
        ))
        for w in (0, 2, 4, 6, 7, 8, 9):
            train_cfgs.append(dict(
                run_id=f'm4-gn-win{w}-s{s}', cell='m4_gn_rc', arm=f'rc_win{w}', benchmark='cifar100', tasks=5,
                seed=s, theta=0.0, memory=LIM, schedule=dict(kind='window', base=0.3, bump=0.3, window=w, windows=10),
                **gn_kw
            ))
        # BatchNorm frozen in window 10 (exact same model, isolates BN running-stat recalibration)
        train_cfgs.append(dict(
            run_id=f'm4-bnfrz-base0.3-s{s}', cell='m4_bnfrz_rc', arm='rc_base0.3', benchmark='cifar100', tasks=5,
            seed=s, theta=0.0, memory=LIM, schedule=dict(kind='fixed', ratio=0.3),
            freeze_bn_last_window=True, **c100_pipe
        ))
        for w in (6, 7, 8, 9):
            train_cfgs.append(dict(
                run_id=f'm4-bnfrz-win{w}-s{s}', cell='m4_bnfrz_rc', arm=f'rc_win{w}', benchmark='cifar100', tasks=5,
                seed=s, theta=0.0, memory=LIM, schedule=dict(kind='window', base=0.3, bump=0.3, window=w, windows=10),
                freeze_bn_last_window=True, **c100_pipe
            ))

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'configs_m4_train.json').write_text(json.dumps(train_cfgs, indent=1))
    (out_dir / 'jobs_m4_probes.json').write_text(json.dumps(probe_jobs, indent=1))
    print(f'Mechanism suite wrote {len(train_cfgs)} train configs + {len(probe_jobs)} probe jobs to {out_dir}')


if __name__ == '__main__':
    main()
