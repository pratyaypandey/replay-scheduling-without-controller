#!/usr/bin/env python3
"""Analyze sensitivity suite: Scaled-LR Batch Sweep (Thm 4.3), LR-Schedule Sweep, and e=60 Budget Check."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src' / 'experiments' / 'resnet_core'))
from stats_utils import load_results_dir, paired_contrast, fmt_ci

SEEDS5 = {104729001, 209458003, 314187007, 418916011, 523645013}


def main():
    dirs = [Path(p) for p in sys.argv[1:-1]]
    out_md = Path(sys.argv[-1])
    res = {}
    for d in dirs:
        res.update(load_results_dir(d))

    by = defaultdict(lambda: defaultdict(dict))
    for rid, r in res.items():
        cfg = r['config']
        if cfg['seed'] in SEEDS5:
            by[cfg['cell']][cfg['arm']][cfg['seed']] = r

    lines = ["# Sensitivity Analyses: Batch-Size Scaling, LR Schedules, and e=60 Budget\n"]
    summary = dict(batch=[], lr=[], e60=[])

    # 1. Batch-size sweep (Unified sign: Frozen - Live)
    lines.append("## 1. Batch-Size Sweep with Scaled LR (Theorem 4.3 N ∝ 1/B; Unified Sign: Frozen − Live)\n")
    lines.append("| Batch B | LR | Live Stage-Avg | Frozen Stage-Avg | Frozen − Live (Stage) [95% CI] | Frozen − Live (Final) [95% CI] |")
    lines.append("|---:|---:|---:|---:|---|---|")
    for B in (50, 100, 200, 400, 800):
        cell = f'm5-batch-{B}'
        if cell in by and 'frozen_src0' in by[cell] and 'live' in by[cell]:
            cs = paired_contrast(by[cell]['frozen_src0'], by[cell]['live'], 'stage_average_accuracy')
            cf = paired_contrast(by[cell]['frozen_src0'], by[cell]['live'], 'final_average_accuracy')
            lr = next(iter(by[cell]['live'].values()))['config'].get('lr', 0.1)
            lines.append(f"| {B} | {lr:.4f} | {cs['mean_b']:.2f} | {cs['mean_a']:.2f} | {fmt_ci(cs)} | {fmt_ci(cf)} |")
            summary['batch'].append(dict(batch=B, lr=lr, stage=cs, final=cf))

    # 2. LR-schedule sweep at scale
    lines.append("\n## 2. Learning-Rate Schedule Sensitivity on CIFAR-100 (n=5)\n")
    lines.append("| LR Schedule | Ramp − Fixed 0.5 (Stage) [95% CI] | Ramp − Fixed 0.5 (Final) [95% CI] | Win 9 − Base 0.3 (Final) | Win 10 − Base 0.3 (Final) | Win 10 − Win 9 (Final) |")
    lines.append("|---|---|---|---|---|---|")
    for lrname in ('cosine', 'linear0', 'wsd', 'constant', 'step'):
        cell = f'm5-lr-{lrname}'
        if cell not in by:
            continue
        a = by[cell]
        if 'ramp_02_08' in a and 'fixed0.5' in a:
            rs = paired_contrast(a['ramp_02_08'], a['fixed0.5'], 'stage_average_accuracy')
            rf = paired_contrast(a['ramp_02_08'], a['fixed0.5'], 'final_average_accuracy')
            w8 = paired_contrast(a['win8'], a['base0.3'], 'final_average_accuracy') if ('win8' in a and 'base0.3' in a) else {'n': 0}
            w9 = paired_contrast(a['win9'], a['base0.3'], 'final_average_accuracy') if ('win9' in a and 'base0.3' in a) else {'n': 0}
            w98 = paired_contrast(a['win9'], a['win8'], 'final_average_accuracy') if ('win9' in a and 'win8' in a) else {'n': 0}
            lines.append(f"| {lrname} | {fmt_ci(rs)} | {fmt_ci(rf)} | {fmt_ci(w8)} | {fmt_ci(w9)} | {fmt_ci(w98)} |")
            summary['lr'].append(dict(lr_sched=lrname, ramp_vs_fixed_stage=rs, ramp_vs_fixed_final=rf, win9=w8, win10=w9, win10_minus_9=w98))

    # 3. Longer budget e=60 epochs
    if 'm5-e60' in by:
        a = by['m5-e60']
        lines.append("\n## 3. Extended Budget (e = 60 epochs, CIFAR-100 Limited Memory, n=5)\n")
        lines.append("| Contrast (Candidate − Control) | Stage-Avg Diff [95% CI] | Final Diff [95% CI] |")
        lines.append("|---|---|---|")
        for ak, bk in [('frozen_src0', 'live'), ('matched_ramp', 'live'), ('matched_ramp', 'matched_const'),
                       ('frozen_src0', 'frozen_rev'), ('ramp_02_08', 'live')]:
            if ak in a and bk in a:
                cs = paired_contrast(a[ak], a[bk], 'stage_average_accuracy')
                cf = paired_contrast(a[ak], a[bk], 'final_average_accuracy')
                lines.append(f"| {ak} − {bk} | {fmt_ci(cs)} | {fmt_ci(cf)} |")
                summary['e60'].append(dict(contrast=f'{ak}-{bk}', stage=cs, final=cf))

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('\n'.join(lines) + '\n')
    out_md.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(f'Wrote {out_md}')


if __name__ == '__main__':
    main()
