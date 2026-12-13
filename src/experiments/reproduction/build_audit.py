#!/usr/bin/env python3
"""Build reproduction audit and pilot check configs."""
import json
from pathlib import Path

SEEDS = [1548469598, 4117124958, 3031821267]   # S0..S2 (exact Table 2 seeds)
LIM = dict(kind='fraction', delta=0.1)
SMART = dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=50)
RAMP = dict(kind='linear', lo=0.2, hi=0.8)
UNION = dict(kind='union')


def mk(rid, cell, arm, bench, seed, sched, tasks=5, **kw):
    c = dict(run_id=rid, cell=cell, arm=arm, benchmark=bench, tasks=tasks,
             seed=seed, theta=0.0, memory=LIM, schedule=sched)
    c.update(kw)
    return c


def main():
    cfgs = []
    # --- Part A: CIFAR-100 Reproduction Audit (3 seeds S0..S2, Smart + Ramp + Union) ---
    variants = [
        ('c100_orig', dict(init='default')),
        ('c100_kaiming', dict(init='kaiming_normal')),
        ('c100_kaiming_zerores', dict(init='kaiming_normal', zero_init_residual=True)),
        ('c100_kaiming_seen', dict(init='kaiming_normal', pipeline=dict(loss_mask='seen'))),
        ('c100_kaiming_persist', dict(init='kaiming_normal', persist_opt=True)),
        ('c100_kaiming_nobnwd', dict(init='kaiming_normal', pipeline=dict(wd_bn_bias=False))),
        ('c100_kaiming_randaug', dict(init='kaiming_normal', pipeline=dict(aug='randaug'))),
        ('c100_kaiming_e60', dict(init='kaiming_normal', epochs=60)),
    ]
    for vname, kw in variants:
        arms = (('smart', SMART), ('ramp', RAMP), ('union', UNION)) if vname in ('c100_orig', 'c100_kaiming', 'c100_kaiming_e60') else (('smart', SMART), ('ramp', RAMP))
        for arm, sc in arms:
            for s in SEEDS:
                cfgs.append(mk(f'm1-{vname}-{arm}-s{s}', vname, arm, 'cifar100', s, sc,
                               log_every=100 if s == SEEDS[0] else None, **kw))

    # --- Part B: Tiny-ImageNet Reproduction Audit (S0 first, plus S1-S2 for scratch & pretrained) ---
    for vname, kw in [
        ('tiny_scratch', dict(pretrained=False, lr=0.1)),
        ('tiny_pre_lr001', dict(pretrained=True, lr=0.01)),
        ('tiny_pre_lr01', dict(pretrained=True, lr=0.1)),
    ]:
        for arm, sc in (('smart', SMART), ('ramp', RAMP), ('union', UNION)):
            for s in SEEDS[:2]:
                cfgs.append(mk(f'm1-{vname}-{arm}-s{s}', vname, arm, 'tiny', s, sc, tasks=10, **kw))

    # --- Part C: Single-seed architecture & method pilot checks ---
    s0 = SEEDS[0]
    # GroupNorm ResNet-18 + freeze_bn_last_window
    cfgs.append(mk(f'smoke-gn-ramp-s{s0}', 'smoke_gn', 'ramp', 'cifar100', s0, RAMP,
                   init='kaiming_normal', norm='gn'))
    cfgs.append(mk(f'smoke-bnfreeze-ramp-s{s0}', 'smoke_bnfreeze', 'ramp', 'cifar100', s0, RAMP,
                   init='kaiming_normal', freeze_bn_last_window=True))
    # iCaRL, DER++, and 2nd controller (loss_ratio)
    cfgs.append(mk(f'smoke-icarl-smart-s{s0}', 'smoke_icarl', 'smart', 'cifar100', s0, SMART,
                   init='kaiming_normal', cl_method='icarl', kd_weight=1.0))
    cfgs.append(mk(f'smoke-derpp-smart-s{s0}', 'smoke_derpp', 'smart', 'cifar100', s0, SMART,
                   init='kaiming_normal', cl_method='derpp', der_alpha=0.5))
    cfgs.append(mk(f'smoke-lossratio-s{s0}', 'smoke_lossratio', 'loss_ratio', 'cifar100', s0,
                   dict(kind='loss_ratio', tau=0.2, z=50, alpha=0.3, power=1.0), init='kaiming_normal'))
    # From-scratch ViT-S/4 on CIFAR-100 (AdamW, warmup+cosine, randaug, 50 epochs)
    cfgs.append(mk(f'smoke-vit-s4-scratch-smart-s{s0}', 'smoke_vit_s4', 'smart', 'cifar100', s0,
                   dict(kind='smart', tau=0.2, drho=2.0, gamma=100.0, z=50),
                   arch='vit_s4_cifar', opt='adamw', lr=1e-3, wd=0.05, epochs=50, batch=200,
                   lr_sched=dict(kind='warmup', warm=0.1, min=1e-5), grad_clip=1.0,
                   pipeline=dict(precision='bf16', aug='randaug')))
    cfgs.append(mk(f'smoke-vit-s4-scratch-ramp-s{s0}', 'smoke_vit_s4', 'ramp', 'cifar100', s0, RAMP,
                   arch='vit_s4_cifar', opt='adamw', lr=1e-3, wd=0.05, epochs=50, batch=200,
                   lr_sched=dict(kind='warmup', warm=0.1, min=1e-5), grad_clip=1.0,
                   pipeline=dict(precision='bf16', aug='randaug')))
    # Pretrained ViT-S/16 (IN21k augreg) on CIFAR-100 224x224
    cfgs.append(mk(f'smoke-vit-s16-pre-smart-s{s0}', 'smoke_vit_pre', 'smart', 'cifar100', s0,
                   dict(kind='smart', tau=0.2, drho=2.0, gamma=1000.0, z=50),
                   arch='timm:vit_small_patch16_224.augreg_in21k', pretrained=True, img_size=224,
                   opt='adamw', lr=1e-4, wd=0.01, epochs=10, batch=200,
                   lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                   pipeline=dict(precision='bf16', aug='basic')))
    cfgs.append(mk(f'smoke-vit-s16-pre-ramp-s{s0}', 'smoke_vit_pre', 'ramp', 'cifar100', s0, RAMP,
                   arch='timm:vit_small_patch16_224.augreg_in21k', pretrained=True, img_size=224,
                   opt='adamw', lr=1e-4, wd=0.01, epochs=10, batch=200,
                   lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                   pipeline=dict(precision='bf16', aug='basic')))
    # Pretrained ConvNeXt-Tiny on CIFAR-100 224x224
    cfgs.append(mk(f'smoke-convnext-pre-ramp-s{s0}', 'smoke_convnext_pre', 'ramp', 'cifar100', s0, RAMP,
                   arch='timm:convnext_tiny.fb_in22k', pretrained=True, img_size=224,
                   opt='adamw', lr=2e-4, wd=0.01, epochs=10, batch=200,
                   lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                   pipeline=dict(precision='bf16', aug='basic')))

    out = Path(__file__).parent / 'configs_m1.json'
    out.write_text(json.dumps(cfgs, indent=1))
    print(f'Wrote {len(cfgs)} configs to {out}')


if __name__ == '__main__':
    main()
