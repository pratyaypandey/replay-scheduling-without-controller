#!/usr/bin/env python3
"""Analyze ResNet core 10-Seed Deconfounded Suite with Holm-Bonferroni & Exact Replay-Count Audits."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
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

    # 1. Exact replay-count audit for matched-amount arms
    audit_ok, audit_bad = 0, []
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
                        audit_bad.append((cell, a_name, s, got, ref_tot))

    lines = [
        "# ResNet Core 10-Seed Deconfounded Analysis\n",
        f"Loaded {len(res)} PASS runs. Exact integer replay-count audit: **{audit_ok} PASS, {len(audit_bad)} FAIL**.\n",
        "Unified sign convention: **Candidate minus Control** (positive = static / frozen / back-loaded ahead).\n",
    ]

    # 2. Primary arm summary per cell
    lines.append("## 1. Per-Cell Arm Means (Test Seeds Only)\n")
    lines.append("| Cell | Arm | n | Stage-Avg | Final | Mean-Diag | Forgetting | Mean λ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cell in sorted(by):
        for arm in sorted(by[cell]):
            if arm.startswith('rc_') or arm.startswith('val_'):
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

    # 3. Primary Paired Contrasts with Holm-Bonferroni per Family
    families = [
        ("Family 1: Within-Setting Feedback (Frozen SRC0 − Live Smart)", 'frozen_src0', 'smart', 'ni'),
        ("Family 2: Cross-Setting Feedback (Cross-Setting Frozen − Live Smart)", 'xset', 'smart', 'ni'),
        ("Family 3: Timing at Exact Matched Amount (Matched Ramp − Matched Constant)", 'matched_ramp', 'matched_const', 'two'),
        ("Family 4: Timing Ordering at Exact Matched Amount (Frozen − Reversed Frozen)", 'frozen_src0', 'frozen_rev', 'two'),
        ("Family 5: Ordering vs Shuffled at Exact Matched Amount (Frozen − Shuffled Frozen)", 'frozen_src0', 'frozen_shuf', 'two'),
        ("Family 6: Matched-Amount Ramp vs Live Smart (Matched Ramp − Live Smart)", 'matched_ramp', 'smart', 'ni'),
        ("Family 7: Matched-Budget Val-Tuned Static vs Val-Tuned Smart (Ramp_val − Smart_val)", 'ramp_val', 'smart_val', 'ni'),
        ("Family 8: Standard 0.2–0.8 Ramp vs Live Smart (Ramp 0.2–0.8 − Live Smart)", 'ramp_02_08', 'smart', 'ni'),
    ]

    summary_json = {'audit_ok': audit_ok, 'audit_bad': len(audit_bad), 'families': {}}
    for fname, a_key, b_key, pmode in families:
        rows = []
        for cell in sorted(by):
            arms = by[cell]
            ak = a_key
            if a_key == 'xset':
                cands = [k for k in arms if k.startswith('frozen_xset_')]
                if not cands:
                    continue
                ak = cands[0]
            if ak not in arms or b_key not in arms:
                continue
            cs = paired_contrast(arms[ak], arms[b_key], 'stage_average_accuracy', margin=-1.0)
            cf = paired_contrast(arms[ak], arms[b_key], 'final_average_accuracy', margin=-1.0)
            if cs['n'] >= 2:
                rows.append((cell, ak, cs, cf))
        if not rows:
            continue
        raw_p = [r[2]['p_ni'] if pmode == 'ni' else r[2]['p_two'] for r in rows]
        adj_p = holm_bonferroni(raw_p)
        lines.append(f"\n## {fname}\n")
        lines.append("| Cell | Contrast | n | Stage-Avg Diff [95% CI] | Final Diff [95% CI] | p_raw | p_Holm | Call (Δ=-1.0) |")
        lines.append("|---|---|---:|---|---|---:|---:|---|")
        summary_json['families'][fname] = []
        for (cell, ak, cs, cf), pr, pa in zip(rows, raw_p, adj_p):
            if pmode == 'ni':
                call = ('EQUIV ±1' if (cs['equiv_1pp'] and pa < 0.05) else
                        ('SUFFICES' if (cs['ni_1pp'] and pa < 0.05) else
                         ('LIVE WINS' if cs['hi'] < 0 else 'UNDECIDED')))
            else:
                call = ('SIG > 0' if (cs['lo'] > 0 and pa < 0.05) else
                        ('SIG < 0' if (cs['hi'] < 0 and pa < 0.05) else
                         ('RAW > 0 (NS Holm)' if cs['lo'] > 0 else
                          ('RAW < 0 (NS Holm)' if cs['hi'] < 0 else 'SPANS 0'))))
            lines.append(
                f"| {cell} | {ak} − {b_key} | {cs['n']} | {fmt_ci(cs)} | {fmt_ci(cf)} | {pr:.4f} | {pa:.4f} | **{call}** |"
            )
            summary_json['families'][fname].append(dict(
                cell=cell, contrast=f'{ak}-{b_key}', n=cs['n'], stage=cs, final=cf, p_raw=pr, p_holm=pa, call=call
            ))

    # 4. Multi-source Frozen Consistency Check (SRC0 vs SRC1 vs SRC2)
    lines.append("\n## Multi-Source Frozen Schedule Consistency (SRC0, SRC1, SRC2 vs Live Smart)\n")
    lines.append("| Cell | Source | n | Stage-Avg Diff [95% CI] | Final Diff [95% CI] |")
    lines.append("|---|---|---:|---|---|")
    for cell in sorted(by):
        arms = by[cell]
        if 'smart' not in arms:
            continue
        for src in ('frozen_src0', 'frozen_src1', 'frozen_src2'):
            if src in arms:
                cs = paired_contrast(arms[src], arms['smart'], 'stage_average_accuracy')
                cf = paired_contrast(arms[src], arms['smart'], 'final_average_accuracy')
                if cs['n'] >= 2:
                    lines.append(f"| {cell} | {src} − smart | {cs['n']} | {fmt_ci(cs)} | {fmt_ci(cf)} |")

    # 5. 10-Seed CIFAR-100 Response Curve
    if 'c100-lim-base' in by and 'rc_base0.3' in by['c100-lim-base']:
        arms = by['c100-lim-base']
        lines.append("\n## 10-Seed CIFAR-100 Response Curve (Kaiming Pipeline, +0.3 in Window w − Base 0.3)\n")
        lines.append("| Window | n | Final Δ [95% CI] | Stage-Avg Δ [95% CI] |")
        lines.append("|---|---:|---|---|")
        rc_json = []
        for w in range(10):
            wk = f'rc_win{w}'
            if wk in arms:
                cf = paired_contrast(arms[wk], arms['rc_base0.3'], 'final_average_accuracy')
                cs = paired_contrast(arms[wk], arms['rc_base0.3'], 'stage_average_accuracy')
                lines.append(f"| {w+1} | {cf['n']} | {fmt_ci(cf)} | {fmt_ci(cs)} |")
                rc_json.append(dict(window=w+1, final=cf, stage=cs))
        summary_json['c100_response_curve'] = rc_json

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('\n'.join(lines) + '\n')
    out_md.with_suffix('.json').write_text(json.dumps(summary_json, indent=2))
    print(f'Wrote {out_md} and {out_md.with_suffix(".json")}')


if __name__ == '__main__':
    main()
