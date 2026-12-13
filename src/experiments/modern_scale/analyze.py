#!/usr/bin/env python3
"""Analyze modern-scale suite (ViT-S/16, ViT-S/4, ConvNeXt-Tiny, ImageNet-R, ER+KD [cell id: icarl-c100], DER++, Loss-Ratio)."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src' / 'experiments' / 'resnet_core'))
from stats_utils import (
    load_results_dir, paired_contrast, holm_bonferroni,
    mean_replay_ratio, last_forgetting, mean_diag_acc, fmt_ci
)

TEST_SEEDS = {104729001, 209458003, 314187007, 418916011, 523645013,
              628374019, 733103021, 837832027, 942561031, 1047290033}


def main():
    dirs = [Path(p) for p in sys.argv[1:-1]]
    out_md = Path(sys.argv[-1])
    res = {}
    for d in dirs:
        res.update(load_results_dir(d))

    by = defaultdict(lambda: defaultdict(dict))
    for rid, r in res.items():
        cfg = r['config']
        if cfg['seed'] in TEST_SEEDS:
            by[cfg['cell']][cfg['arm']][cfg['seed']] = r

    # Exact replay-count audit
    audit_ok, audit_bad = 0, 0
    for cell, arms in sorted(by.items()):
        if 'frozen_src0' not in arms:
            continue
        for s, ref in arms['frozen_src0'].items():
            ref_tot = [tr['replay_total'] for tr in ref['trace'] if tr['pool'] > 0]
            for a_name in ('matched_ramp', 'matched_const', 'frozen_rev', 'frozen_shuf'):
                if a_name in arms and s in arms[a_name]:
                    got = [tr['replay_total'] for tr in arms[a_name][s]['trace'] if tr['pool'] > 0]
                    if got == ref_tot:
                        audit_ok += 1
                    else:
                        audit_bad += 1

    lines = [
        "# Modern Scale, Architecture & CL-Method Generalization Analysis\n",
        f"Loaded {len(res)} PASS runs. Exact integer replay-count audit: **{audit_ok} PASS, {audit_bad} FAIL**.\n",
        "Unified sign convention: **Candidate minus Control** (positive = static / frozen / back-loaded ahead).\n",
    ]

    lines.append("## 1. Per-Cell Arm Means (Test Seeds)\n")
    lines.append("| Cell | Arm | n | Stage-Avg | Final | Mean-Diag | Forgetting | Mean λ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cell in sorted(by):
        for arm in sorted(by[cell]):
            if arm.startswith('rc_'):
                continue
            rs = list(by[cell][arm].values())
            lines.append(
                f"| {cell} | {arm} | {len(rs)} | "
                f"{np.mean([r['stage_average_accuracy'] for r in rs]):.2f} | "
                f"{np.mean([r['final_average_accuracy'] for r in rs]):.2f} | "
                f"{np.mean([mean_diag_acc(r) for r in rs]):.2f} | "
                f"{np.mean([last_forgetting(r) for r in rs]):.2f} | "
                f"{np.mean([mean_replay_ratio(r) for r in rs]):.3f} |"
            )

    families = [
        ("Family A: Schedule Freezing (Frozen SRC0 − Live Controller)", 'frozen_src0', 'live', 'ni'),
        ("Family B: Timing at Matched Amount (Matched Ramp − Matched Constant)", 'matched_ramp', 'matched_const', 'two'),
        ("Family C: Ordering at Matched Amount (Frozen − Reversed Frozen)", 'frozen_src0', 'frozen_rev', 'two'),
        ("Family D: Matched-Amount Ramp vs Live Controller (Matched Ramp − Live)", 'matched_ramp', 'live', 'ni'),
        ("Family E: Standard 0.2–0.8 Ramp vs Live Controller (Ramp 0.2–0.8 − Live)", 'ramp_02_08', 'live', 'ni'),
    ]

    summary_json = {'audit_ok': audit_ok, 'audit_bad': audit_bad, 'families': {}, 'response_curves': {}}
    for fname, ak, bk, pmode in families:
        rows = []
        for cell in sorted(by):
            arms = by[cell]
            if ak not in arms or bk not in arms:
                continue
            cs = paired_contrast(arms[ak], arms[bk], 'stage_average_accuracy', margin=-1.0)
            cf = paired_contrast(arms[ak], arms[bk], 'final_average_accuracy', margin=-1.0)
            if cs['n'] >= 2:
                rows.append((cell, cs, cf))
        if not rows:
            continue
        raw_p = [r[1]['p_ni'] if pmode == 'ni' else r[1]['p_two'] for r in rows]
        adj_p = holm_bonferroni(raw_p)
        lines.append(f"\n## {fname}\n")
        lines.append("| Cell | n | Stage-Avg Diff [95% CI] | Final Diff [95% CI] | p_raw | p_Holm | Call |")
        lines.append("|---|---:|---|---|---:|---:|---|")
        summary_json['families'][fname] = []
        for (cell, cs, cf), pr, pa in zip(rows, raw_p, adj_p):
            if pmode == 'ni':
                call = ('EQUIV ±1' if (cs['equiv_1pp'] and pa < 0.05) else
                        ('SUFFICES' if (cs['ni_1pp'] and pa < 0.05) else
                         ('LIVE WINS' if cs['hi'] < 0 else 'UNDECIDED')))
            else:
                call = ('SIG > 0' if (cs['lo'] > 0 and pa < 0.05) else
                        ('SIG < 0' if (cs['hi'] < 0 and pa < 0.05) else
                         ('RAW > 0 (NS Holm)' if cs['lo'] > 0 else
                          ('RAW < 0 (NS Holm)' if cs['hi'] < 0 else 'SPANS 0'))))
            lines.append(f"| {cell} | {cs['n']} | {fmt_ci(cs)} | {fmt_ci(cf)} | {pr:.4f} | {pa:.4f} | **{call}** |")
            summary_json['families'][fname].append(dict(cell=cell, n=cs['n'], stage=cs, final=cf, p_raw=pr, p_holm=pa, call=call))

    # Multi-source check
    lines.append("\n## Multi-Source Frozen Consistency\n")
    lines.append("| Cell | Source | n | Stage-Avg Diff [95% CI] | Final Diff [95% CI] |")
    lines.append("|---|---|---:|---|---|")
    for cell in sorted(by):
        arms = by[cell]
        if 'live' not in arms:
            continue
        for src in ('frozen_src0', 'frozen_src1', 'frozen_src2'):
            if src in arms:
                cs = paired_contrast(arms[src], arms['live'], 'stage_average_accuracy')
                cf = paired_contrast(arms[src], arms['live'], 'final_average_accuracy')
                if cs['n'] >= 2:
                    lines.append(f"| {cell} | {src} − live | {cs['n']} | {fmt_ci(cs)} | {fmt_ci(cf)} |")

    # ViT Response curves
    for cell in sorted(by):
        arms = by[cell]
        if 'rc_base0.3' not in arms:
            continue
        lines.append(f"\n## Response Curve: {cell} (+0.3 in Window w − Base 0.3)\n")
        lines.append("| Window | n | Final Δ [95% CI] | Stage-Avg Δ [95% CI] |")
        lines.append("|---|---:|---|---|")
        rc_list = []
        for w in range(10):
            wk = f'rc_win{w}'
            if wk in arms:
                cf = paired_contrast(arms[wk], arms['rc_base0.3'], 'final_average_accuracy')
                cs = paired_contrast(arms[wk], arms['rc_base0.3'], 'stage_average_accuracy')
                lines.append(f"| {w+1} | {cf['n']} | {fmt_ci(cf)} | {fmt_ci(cs)} |")
                rc_list.append(dict(window=w+1, final=cf, stage=cs))
        summary_json['response_curves'][cell] = rc_list

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('\n'.join(lines) + '\n')
    out_md.with_suffix('.json').write_text(json.dumps(summary_json, indent=2))
    print(f'Wrote {out_md}')


if __name__ == '__main__':
    main()
