#!/usr/bin/env python3
"""Analyze mechanism Assumption Validation: EOS Sharpness Trajectories, Delta_i / c_i, Layerwise Overlap, and GN/BN-Freeze."""
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src' / 'experiments' / 'resnet_core'))
from stats_utils import load_results_dir, paired_contrast, fmt_ci


def main():
    train_dir = Path(sys.argv[1])
    probe_dir = Path(sys.argv[2])
    out_md = Path(sys.argv[3])

    probes = [json.loads(p.read_text()) for p in sorted(probe_dir.glob('*.json'))]
    lines = ["# Mechanism Probes & Cross-Benchmark Assumption Analysis\n"]
    summary = dict(boundary_delta={}, eos_traj={}, layerwise={}, gn_rc=[], bnfrz_rc=[])

    # 1. Boundary Delta & Interference Energy (explaining Perm-5 flatness & calibrated kappa)
    by_tag_b = defaultdict(list)
    for pr in probes:
        if 'delta_analysis' in pr:
            by_tag_b[pr['run_id'].split('-')[2]].append(pr)

    if by_tag_b:
        lines.append("## 1. Task Disagreement Δ = θ_old − θ_new, Rayleigh Effective Curvature & Interference\n")
        lines.append("| Benchmark | n | Old/New Overlap | Median h_new/h_old | Top h_mix | h_eff (Rayleigh) | κ_eff (Rayleigh) | κ_top1 | Quad Old (ΔᵀH_oldΔ) | Top-10 Disp % | Top-10 Energy % |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for tag, xs in sorted(by_tag_b.items()):
            ov = np.mean([x['overlap_old_new'] for x in xs])
            rat = np.mean([x['median_ratio_new_over_old'] for x in xs])
            top_h = np.mean([x['mix']['eigenvalues'][0] for x in xs])
            heff = np.mean([x['delta_analysis']['h_eff_mix'] for x in xs])
            keff = np.mean([x['delta_analysis']['kappa_eff_mix'] for x in xs])
            ktop = np.mean([x['delta_analysis']['kappa_top1'] for x in xs])
            qold = np.mean([x['delta_analysis']['quad_old'] for x in xs])
            disp = 100 * np.mean([x['delta_analysis']['top_k_displacement_frac'] for x in xs])
            ener = 100 * np.mean([x['delta_analysis']['top_k_energy_frac'] for x in xs])
            lines.append(f"| {tag} | {len(xs)} | {ov:.3f} | {rat:.2f}x | {top_h:.1f} | {heff:.3f} | {keff:.1f} | {ktop:.0f} | {qold:.2f} | {disp:.2f}% | {ener:.2f}% |")
            summary['boundary_delta'][tag] = dict(
                n=len(xs), overlap=ov, ratio_new_old=rat, top_h=top_h, h_eff=heff,
                kappa_eff=keff, kappa_top1=ktop, quad_old=qold, top_disp_pct=disp, top_energy_pct=ener
            )

        # Layerwise overlap table
        lines.append("\n## 2. Layer-Group Shared-Hessian Overlap (Early / Mid / Late / Head)\n")
        lines.append("| Benchmark | Group | Params | Old/New Top-5 Overlap | Old Top-1 h | New Top-1 h | Ratio h_new/h_old |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for tag, xs in sorted(by_tag_b.items()):
            lws = [x['layerwise'] for x in xs if 'layerwise' in x]
            if not lws:
                continue
            summary['layerwise'][tag] = {}
            for g in ('early', 'mid', 'late', 'head'):
                gs = [lw[g] for lw in lws if g in lw]
                if not gs:
                    continue
                ov = np.mean([z['overlap_old_new'] for z in gs])
                oh = np.mean([z['old_top'][0] for z in gs])
                nh = np.mean([z['new_top'][0] for z in gs])
                rt = np.mean([z['top1_ratio'] for z in gs])
                np_cnt = gs[0]['n_params']
                lines.append(f"| {tag} | {g} | {np_cnt:,} | {ov:.3f} | {oh:.2f} | {nh:.2f} | {rt:.2f}x |")
                summary['layerwise'][tag][g] = dict(n_params=np_cnt, overlap=ov, old_top1=oh, new_top1=nh, ratio=rt)

    # 3. Edge-of-Stability Sharpness Trajectory during Task 2 (in_task checkpoints only; exclude phase='boundary' frac=1.00 which evaluates unseen Task 3)
    traj = defaultdict(lambda: defaultdict(list))
    for pr in probes:
        if pr.get('phase') == 'in_task':
            tag = pr['run_id'].split('-')[2]
            frac = round(pr['frac'], 2)
            traj[tag][frac].append(pr)

    if traj:
        lines.append("\n## 3. Edge-of-Stability Trajectory: η_r · h_max(r) vs Stability Limit 2(1+β) = 3.8\n")
        lines.append("| Benchmark | Task Frac | n | lr(r) | Top h_mix(r) | η_r · h_max(r) | Stable (<3.8)? | Old/New Overlap |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---:|")
        for tag in sorted(traj):
            summary['eos_traj'][tag] = []
            for frac in sorted(traj[tag]):
                xs = traj[tag][frac]
                lr_c = np.mean([x['lr_cur'] for x in xs])
                hmax = np.mean([x['mix']['eigenvalues'][0] for x in xs])
                eh = np.mean([x['mix']['eta_cur_h'][0] for x in xs])
                ov = np.mean([x['overlap_old_new'] for x in xs])
                stab = 'YES' if eh < 3.8 else 'NO (EOS)'
                lines.append(f"| {tag} | {frac:.2f} | {len(xs)} | {lr_c:.5f} | {hmax:.1f} | {eh:.2f} | {stab} | {ov:.3f} |")
                summary['eos_traj'][tag].append(dict(frac=frac, n=len(xs), lr=lr_c, h_max=hmax, eta_h=eh, overlap=ov))

    # 4. GroupNorm & Frozen-BN Response Curves
    res = load_results_dir(train_dir)
    by = defaultdict(lambda: defaultdict(dict))
    for rid, r in res.items():
        by[r['config']['cell']][r['config']['arm']][r['config']['seed']] = r

    for cell, label, skey in [('m4_gn_rc', 'GroupNorm ResNet-18 (No BatchNorm)', 'gn_rc'),
                              ('m4_bnfrz_rc', 'BatchNorm ResNet-18 (BN Frozen in Window 10)', 'bnfrz_rc')]:
        if cell not in by or 'rc_base0.3' not in by[cell]:
            continue
        lines.append(f"\n## 4. Window Response Curve: {label}\n")
        lines.append("| Window | n | Final Δ [95% CI] | Stage-Avg Δ [95% CI] |")
        lines.append("|---|---:|---|---|")
        for w in range(10):
            wk = f'rc_win{w}'
            if wk in by[cell]:
                cf = paired_contrast(by[cell][wk], by[cell]['rc_base0.3'], 'final_average_accuracy')
                cs = paired_contrast(by[cell][wk], by[cell]['rc_base0.3'], 'stage_average_accuracy')
                lines.append(f"| {w+1} | {cf['n']} | {fmt_ci(cf)} | {fmt_ci(cs)} |")
                summary[skey].append(dict(window=w+1, final=cf, stage=cs))

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text('\n'.join(lines) + '\n')
    out_md.with_suffix('.json').write_text(json.dumps(summary, indent=2))
    print(f'Wrote {out_md}')


if __name__ == '__main__':
    main()
