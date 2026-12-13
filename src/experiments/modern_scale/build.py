#!/usr/bin/env python3
"""Build modern-scale suite (ViT-S/16, ViT-S/4, ConvNeXt-Tiny, ImageNet-R, ER+KD [cell id: icarl-c100], DER++, Loss-Ratio).

Zero-leakage design:
  - Pretrained ViT-S/16 (IN-21k augreg) & ConvNeXt-Tiny (IN-22k): Split CIFAR-100 (5 tasks, 224x224)
    AND Split ImageNet-R (10 tasks, 200 classes, 224x224, out-of-distribution unseen rendition images).
  - From-scratch ViT-S/4 (10.9M params, AdamW): Split CIFAR-100 (5 tasks, 32x32, 50 epochs, randaug).
  - CL Method & 2nd Controller Generalization on Split CIFAR-100 (ResNet-18 Kaiming):
    iCaRL (KD + ER), DER++ (logit MSE + ER), and Loss-Ratio EMA adaptive controller.

Usage:
  python3 src/experiments/modern_scale/build.py wave3a [--pipeline-json PIPE.json]
  python3 src/experiments/modern_scale/build.py wave3b WAVE3A_OUT_DIR [--pipeline-json PIPE.json]
"""
import argparse
import json
from pathlib import Path

VAL_SEEDS = [3741291401, 2190448123, 885124903]
TEST_SEEDS = [104729001, 209458003, 314187007, 418916011, 523645013,
              628374019, 733103021, 837832027, 942561031, 1047290033]
SRC_SEEDS = [190011223, 290022337, 390033449]

LIM = dict(kind='fraction', delta=0.1)
RAMP = dict(kind='linear', lo=0.2, hi=0.8)
UNION = dict(kind='union')


def make_specs(c100_pipe):
    """Return list of modern-scale cell definitions."""
    return [
        # 1. Pretrained ViT-S/16 on Split CIFAR-100 (n=10 primary)
        dict(
            cell='vit-pre-c100', bench='cifar100', tasks=5, n_test=10, n_src=3, rc_seeds=5,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=3000.0, z=50),
            kw=dict(arch='timm:vit_small_patch16_224.augreg_in21k', pretrained=True, img_size=224,
                    opt='adamw', lr=1e-4, wd=0.01, epochs=10, batch=200,
                    lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                    pipeline=dict(precision='bf16', loss_mask='seen', aug='basic')),
        ),
        # 2. Pretrained ViT-S/16 on Split ImageNet-R (10 tasks, 200 classes, 224x224, out-of-distribution unseen images, n=5)
        dict(
            cell='vit-pre-imr', bench='imagenetr', tasks=10, n_test=5, n_src=2, rc_seeds=3,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=3000.0, z=25),
            kw=dict(arch='timm:vit_small_patch16_224.augreg_in21k', pretrained=True, img_size=224,
                    opt='adamw', lr=1e-4, wd=0.01, epochs=15, batch=100,
                    lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                    pipeline=dict(precision='bf16', loss_mask='seen', aug='basic')),
        ),
        # 3. From-scratch ViT-S/4 on Split CIFAR-100 (32x32, AdamW, e=50, randaug, n=5)
        dict(
            cell='vit-scr-c100', bench='cifar100', tasks=5, n_test=5, n_src=2, rc_seeds=3,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=200.0, z=50),
            kw=dict(arch='vit_s4_cifar', opt='adamw', lr=1e-3, wd=0.05, epochs=50, batch=200,
                    lr_sched=dict(kind='warmup', warm=0.1, min=1e-5), grad_clip=1.0,
                    pipeline=dict(precision='bf16', loss_mask='seen', aug='randaug')),
        ),
        # 4. Pretrained ConvNeXt-Tiny (LayerNorm CNN) on Split CIFAR-100 (n=5)
        dict(
            cell='convnext-pre-c100', bench='cifar100', tasks=5, n_test=5, n_src=2, rc_seeds=0,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=1500.0, z=50),
            kw=dict(arch='timm:convnext_tiny.fb_in22k', pretrained=True, img_size=224,
                    opt='adamw', lr=2e-4, wd=0.01, epochs=10, batch=200,
                    lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                    pipeline=dict(precision='bf16', loss_mask='seen', aug='basic')),
        ),
        # 5. Pretrained ConvNeXt-Tiny on Split ImageNet-R (10 tasks, n=5)
        dict(
            cell='convnext-pre-imr', bench='imagenetr', tasks=10, n_test=5, n_src=2, rc_seeds=0,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=1500.0, z=25),
            kw=dict(arch='timm:convnext_tiny.fb_in22k', pretrained=True, img_size=224,
                    opt='adamw', lr=2e-4, wd=0.01, epochs=15, batch=100,
                    lr_sched=dict(kind='warmup', warm=0.1, min=1e-6), grad_clip=1.0,
                    pipeline=dict(precision='bf16', loss_mask='seen', aug='basic')),
        ),
        # 6. ER+KD (softmax KL distillation + ER; cell id: icarl-c100) on Split CIFAR-100 (ResNet-18, n=5)
        dict(
            cell='icarl-c100', bench='cifar100', tasks=5, n_test=5, n_src=2, rc_seeds=0,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=50),
            kw=dict(cl_method='icarl', kd_weight=1.0, kd_temp=2.0, **c100_pipe),
        ),
        # 7. DER++ (Dark Experience Replay++) on Split CIFAR-100 (ResNet-18, n=5)
        dict(
            cell='derpp-c100', bench='cifar100', tasks=5, n_test=5, n_src=2, rc_seeds=0,
            ctrl_kind='smart', ctrl_sched=dict(kind='smart', tau=0.2, drho=2.0, gamma=1.0, z=50),
            kw=dict(cl_method='derpp', der_alpha=0.1, **c100_pipe),
        ),
        # 8. Second Adaptive Controller (Loss-Ratio EMA) on Split CIFAR-100 (ResNet-18, n=5)
        dict(
            cell='lossratio-c100', bench='cifar100', tasks=5, n_test=5, n_src=2, rc_seeds=0,
            ctrl_kind='loss_ratio', ctrl_sched=dict(kind='loss_ratio', tau=0.2, z=50, alpha=0.3, power=1.0),
            kw=dict(**c100_pipe),
        ),
    ]


def mk(sp, arm, seed, sched, **extra):
    kw = dict(sp['kw']); kw.update(extra)
    return dict(
        run_id=f"m3-{sp['cell']}-{arm}-s{seed}", cell=sp['cell'], arm=arm,
        benchmark=sp['bench'], tasks=sp['tasks'], seed=seed, theta=0.0,
        memory=LIM, schedule=sched, **kw
    )


def build_wave3a(specs, out_dir):
    cfgs = []
    for sp in specs:
        # Source seeds for frozen schedules
        for idx, s in enumerate(SRC_SEEDS[:sp['n_src']]):
            cfgs.append(mk(sp, f'ctrl_src{idx}', s, sp['ctrl_sched']))
        # Live controller + Ramp 0.2-0.8 + Union on test seeds
        for i, s in enumerate(TEST_SEEDS[:sp['n_test']]):
            log_kw = dict(log_every=25, val_log_every=50) if (sp['cell'] == 'vit-pre-c100' and i < 2) else {}
            cfgs.append(mk(sp, 'live', s, sp['ctrl_sched'], **log_kw))
            cfgs.append(mk(sp, 'ramp_02_08', s, RAMP, **log_kw))
            cfgs.append(mk(sp, 'union', s, UNION))
        # 10-window Response Curves on ViT cells
        if sp['rc_seeds'] > 0:
            for s in TEST_SEEDS[:sp['rc_seeds']]:
                cfgs.append(mk(sp, 'rc_base0.3', s, dict(kind='fixed', ratio=0.3)))
                for w in range(10):
                    cfgs.append(mk(sp, f'rc_win{w}', s,
                                   dict(kind='window', base=0.3, bump=0.3, window=w, windows=10)))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'wave3a.json').write_text(json.dumps(cfgs, indent=1))
    print(f'Wave 3A wrote {len(cfgs)} configs to {out_dir / "wave3a.json"}')


def _extract_counts(res):
    return {str(tr['task']): tr['replay'] for tr in res['trace'] if tr['pool'] > 0}


def build_wave3b(specs, wave3a_dir, out_dir):
    wdir = Path(wave3a_dir)
    cfgs = []
    src_counts = {}
    for sp in specs:
        cell = sp['cell']
        src_counts[cell] = {}
        for idx, s in enumerate(SRC_SEEDS[:sp['n_src']]):
            p = wdir / f'm3-{cell}-ctrl_src{idx}-s{s}' / 'result.json'
            if p.exists():
                src_counts[cell][idx] = _extract_counts(json.loads(p.read_text()))
        if 0 not in src_counts[cell]:
            print(f'WARNING: missing src0 for {cell}')
            continue
        c0 = src_counts[cell][0]
        for i, s in enumerate(TEST_SEEDS[:sp['n_test']]):
            log_kw = dict(log_every=25, val_log_every=50) if (cell == 'vit-pre-c100' and i < 2) else {}
            cfgs.append(mk(sp, 'frozen_src0', s, dict(kind='frozen', counts=c0, source=f'{cell}:src0'), **log_kw))
            if 1 in src_counts[cell] and i < min(5, sp['n_test']):
                cfgs.append(mk(sp, 'frozen_src1', s, dict(kind='frozen', counts=src_counts[cell][1], source=f'{cell}:src1')))
            if 2 in src_counts[cell] and i >= 5:
                cfgs.append(mk(sp, 'frozen_src2', s, dict(kind='frozen', counts=src_counts[cell][2], source=f'{cell}:src2')))
            cfgs.append(mk(sp, 'matched_ramp', s, dict(kind='matched_ramp', counts=c0, span=0.6), **log_kw))
            cfgs.append(mk(sp, 'matched_const', s, dict(kind='matched_constant', counts=c0), **log_kw))
            cfgs.append(mk(sp, 'frozen_rev', s, dict(kind='frozen_reversed', counts=c0), **log_kw))
            if sp['n_test'] >= 10:
                cfgs.append(mk(sp, 'frozen_shuf', s, dict(kind='frozen_shuffled', counts=c0)))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'src_counts.json').write_text(json.dumps(src_counts))
    (out_dir / 'wave3b.json').write_text(json.dumps(cfgs, indent=1))
    print(f'Wave 3B wrote {len(cfgs)} configs to {out_dir / "wave3b.json"}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wave', choices=['wave3a', 'wave3b'])
    ap.add_argument('wave3a_dir', nargs='?', default=None)
    ap.add_argument('--pipeline-json', default=None)
    ap.add_argument('--out-dir', default=str(Path(__file__).parent))
    a = ap.parse_args()
    c100_pipe = json.loads(Path(a.pipeline_json).read_text()).get('cifar100', dict(init='kaiming_normal')) if a.pipeline_json else dict(init='kaiming_normal')
    specs = make_specs(c100_pipe)
    if a.wave == 'wave3a':
        build_wave3a(specs, a.out_dir)
    else:
        assert a.wave3a_dir
        build_wave3b(specs, a.wave3a_dir, a.out_dir)


if __name__ == '__main__':
    main()
