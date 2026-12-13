#!/usr/bin/env python3
"""M1b: Test combined standard-convention fix (kaiming_normal + zero_init_residual + loss_mask='seen')
on BOTH CIFAR-100 (3 seeds) AND Tiny-ImageNet from scratch (2 seeds, bf16 for speed)."""
import json
from pathlib import Path

SEEDS = [1548469598, 4117124958, 3031821267]
LIM = dict(kind='fraction', delta=0.1)
SMART = dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=50)
RAMP = dict(kind='linear', lo=0.2, hi=0.8)
UNION = dict(kind='union')

cfgs = []
for vname, kw in [
    ('c100_k_zr_seen', dict(init='kaiming_normal', zero_init_residual=True, pipeline=dict(loss_mask='seen'))),
    ('c100_k_zr_seen_ra', dict(init='kaiming_normal', zero_init_residual=True, pipeline=dict(loss_mask='seen', aug='randaug'))),
]:
    for arm, sc in (('smart', SMART), ('ramp', RAMP), ('union', UNION)):
        for s in SEEDS:
            cfgs.append(dict(
                run_id=f'm1b-{vname}-{arm}-s{s}', cell=vname, arm=arm, benchmark='cifar100',
                tasks=5, seed=s, theta=0.0, memory=LIM, schedule=sc, **kw
            ))

# Also test Tiny-ImageNet from scratch with zero_init_residual + loss_mask='seen' (+ bf16 for 2.5x speed)
for arm, sc in (('smart', SMART), ('ramp', RAMP), ('union', UNION)):
    for s in SEEDS[:2]:
        cfgs.append(dict(
            run_id=f'm1b-tiny_zr_seen-{arm}-s{s}', cell='tiny_zr_seen', arm=arm, benchmark='tiny',
            tasks=10, seed=s, theta=0.0, memory=LIM, schedule=sc,
            pretrained=False, zero_init_residual=True, pipeline=dict(precision='bf16', loss_mask='seen')
        ))

# Quick 2-run smoke verification for fixed DER++ (der_alpha=0.1 + seen) and GroupNorm (lr=0.03 + warmup + zerores + seen)
cfgs.append(dict(
    run_id=f'm1b-smoke-derpp-a01-s{SEEDS[0]}', cell='smoke_derpp_fix', arm='smart', benchmark='cifar100',
    tasks=5, seed=SEEDS[0], theta=0.0, memory=LIM, schedule=SMART,
    init='kaiming_normal', zero_init_residual=True, cl_method='derpp', der_alpha=0.1,
    pipeline=dict(loss_mask='seen')
))
cfgs.append(dict(
    run_id=f'm1b-smoke-gn-lr003-s{SEEDS[0]}', cell='smoke_gn_fix', arm='ramp', benchmark='cifar100',
    tasks=5, seed=SEEDS[0], theta=0.0, memory=LIM, schedule=RAMP,
    init='kaiming_normal', zero_init_residual=True, norm='gn', lr=0.03,
    lr_sched=dict(kind='warmup', warm=0.05, min=1e-4), pipeline=dict(loss_mask='seen')
))

out = Path(__file__).parent / 'configs_m1b.json'
out.write_text(json.dumps(cfgs, indent=1))
print(f'Wrote {len(cfgs)} configs to {out}')
