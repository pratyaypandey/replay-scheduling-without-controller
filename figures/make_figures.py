#!/usr/bin/env python3
"""Generate all publication-quality figures (300-DPI PNG + vector PDF)
directly from verified JSON/CSV experimental & theoretical archives.

Usage:
  python3 figures/make_figures.py [OUT_DIR]
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'figures' / 'out'

# Colorblind-safe palette
C_SAGE = '#2d6a4f'
C_TERRA = '#b53a2a'
C_NAVY = '#1f4e79'
C_AMBER = '#b86e14'
C_SLATE = '#5c6670'
C_LIGHT = '#d6d2c9'
C_BG = '#ffffff'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Helvetica', 'Arial'],
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8.0,
    'legend.frameon': False,
    'figure.dpi': 200,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})


def load_json(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'Required results file not found: {p}')
    return json.loads(p.read_text())


def csv_stage_mean(csv_rel, cell, arm, seeds=None):
    p = ROOT / csv_rel
    if not p.exists():
        raise FileNotFoundError(f'Required CSV not found: {p}')
    vals = []
    with p.open() as fh:
        for row in csv.DictReader(fh):
            if row['cell'] == cell and row['arm'] == arm:
                if seeds is not None and int(row['seed']) not in seeds:
                    continue
                vals.append(float(row['stage_avg_acc']))
    if not vals:
        raise ValueError(f'No matching rows in {p} for cell={cell!r}, arm={arm!r}')
    return float(np.mean(vals)), len(vals)


def get_family_map(rep_json, substr):
    for k, v in rep_json.get('families', {}).items():
        if substr in k:
            return {row['cell']: row for row in v}
    raise KeyError(f'Missing contrast family containing {substr!r}')


# ==============================================================================
# FIGURE 1: 3-Panel Overview
#   (a) Forest Plot: Within-Setting Frozen vs Cross-Setting vs Matched-Amount Timing
#   (b) Realized Controller Trajectories vs Matched-Amount Ramp
#   (c) Normalized Window Response Curves (Rot-5, CIFAR-100, ViT-S/16)
# ==============================================================================
def make_fig1():
    m2 = load_json(ROOT / 'results/resnet_core/summary.json')
    m3 = load_json(ROOT / 'results/modern_scale/summary.json')

    fig = plt.figure(figsize=(14.2, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.15], wspace=0.38)

    # --- Panel (a): Forest Plot of Paired 95% CIs ---
    ax = fig.add_subplot(gs[0])
    f1_m2 = get_family_map(m2, 'Family 1')
    f2_m2 = get_family_map(m2, 'Family 2')
    f3_m2 = get_family_map(m2, 'Family 3')
    f6_m2 = get_family_map(m2, 'Family 6')
    fa_m3 = get_family_map(m3, 'Family A')
    fb_m3 = get_family_map(m3, 'Family B')
    fd_m3 = get_family_map(m3, 'Family D')

    rows = [
        # (label, dict_with_diff_lo_hi, color, marker, group)
        ('C100 Lim: Frozen − Live',        f1_m2.get('c100-lim-base', {}).get('stage'),   C_NAVY,  'o'),
        ('C100 Unl: Frozen − Live',        f1_m2.get('c100-unl-base', {}).get('stage'),   C_NAVY,  'o'),
        ('ViT-S/16 C100: Frozen − Live',   fa_m3.get('vit-pre-c100', {}).get('stage'),    C_NAVY,  'o'),
        ('ViT-S/16 ImR: Frozen − Live',    fa_m3.get('vit-pre-imr', {}).get('stage'),     C_NAVY,  'o'),
        ('ViT-S/4 Scr: Frozen − Live',     fa_m3.get('vit-scr-c100', {}).get('stage'),    C_NAVY,  'o'),
        ('ConvNeXt C100: Frozen − Live',   fa_m3.get('convnext-pre-c100', {}).get('stage'), C_NAVY, 'o'),
        ('C100 Unl ← Lim (Cross-Set)',     f2_m2.get('c100-unl-base', {}).get('stage'),   C_TERRA, 's'),
        ('C100 Lim ← Unl (Cross-Set)',     f2_m2.get('c100-lim-base', {}).get('stage'),   C_TERRA, 's'),
        ('C100 Lim: MatchRamp − Const',    f3_m2.get('c100-lim-base', {}).get('stage'),   C_SAGE,  'D'),
        ('ViT-S/16 C100: MatchRamp − Live', fd_m3.get('vit-pre-c100', {}).get('stage'),   C_SAGE,  'D'),
        ('ViT-S/16 ImR: MatchRamp − Live',  fd_m3.get('vit-pre-imr', {}).get('stage'),    C_SAGE,  'D'),
        ('ViT-S/4 Scr: MatchRamp − Live',   fd_m3.get('vit-scr-c100', {}).get('stage'),   C_SAGE,  'D'),
        ('ConvNeXt ImR: MatchRamp − Live',  fd_m3.get('convnext-pre-imr', {}).get('stage'), C_SAGE, 'D'),
        ('ER+KD C100: MatchRamp − Live',    fd_m3.get('icarl-c100', {}).get('stage'),     C_SAGE,  'D'),
    ]
    rows = [r for r in rows if r[1] is not None]
    ax.axvspan(-1.0, 1.0, color='#f0ece3', zorder=0, label='±1 pp equiv. band')
    ax.axvline(0.0, color='#333333', lw=0.9, ls='--', zorder=1)
    y_pos = np.arange(len(rows))[::-1]
    for y, (lbl, st, col, mk) in zip(y_pos, rows):
        m, lo, hi = st['diff'], st['lo'], st['hi']
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ecolor=col,
                    elinewidth=1.5, capsize=2.8, markersize=5, zorder=3)
    ax.axhline(len(rows) - 6.5, color='#bbbbbb', lw=0.7, ls=':')
    ax.axhline(len(rows) - 8.5, color='#bbbbbb', lw=0.7, ls=':')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.8)
    ax.set_xlabel('Paired Stage-Avg Accuracy Δ (pp, 95% t-CI)')
    ax.set_title('(a) Freezing, Cross-Setting & Back-Loading')
    ax.set_xlim(-5.5, 5.5)
    # Compact group legend
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker='o', color=C_NAVY, lw=1.4, markersize=5, label='Within-set Frozen'),
        Line2D([0], [0], marker='s', color=C_TERRA, lw=1.4, markersize=5, label='Cross-set Frozen'),
        Line2D([0], [0], marker='D', color=C_SAGE, lw=1.4, markersize=5, label='Matched Ramp'),
    ]
    ax.legend(handles=handles, loc='lower left', fontsize=7.3)

    # --- Panel (b): Why Matched Ramp Beats Smart on Pretrained ViT ---
    ax2 = fig.add_subplot(gs[1])
    # Load exact realized trajectories from archived SRC0 result.json files
    def load_src_traj(glob_pat, B_div=200.0):
        fs = sorted(ROOT.glob(glob_pat))
        if not fs:
            raise FileNotFoundError(f'No trajectory files matched {glob_pat!r}')
        r = json.loads(fs[0].read_text())
        arrs = [np.interp(u, np.linspace(0, 1, len(tr['replay'])), np.array(tr['replay']) / B_div)
                for tr in r['trace'] if tr['pool'] > 0]
        if not arrs:
            raise ValueError(f'No replay-task traces found in {fs[0]}')
        return np.mean(arrs, axis=0)

    u = np.linspace(0, 1, 100)
    c100_traj = load_src_traj('results/resnet_core/cifar100/m2-c100-lim-base-smart_src0-s*/result.json', 200.0)
    vit_traj = load_src_traj('results/modern_scale/runs/m3-vit-pre-c100-ctrl_src0-s*/result.json', 200.0)
    imr_traj = load_src_traj('results/modern_scale/runs/m3-convnext-pre-imr-ctrl_src0-s*/result.json', 100.0)

    # Equal-count matched ramp for ViT-S/16 C100 (mean = vit_traj.mean(), span=0.6)
    vmean = float(vit_traj.mean())
    matched_vit = np.clip(vmean + 0.6 * (u - 0.5), 0.0, 1.0)
    ax2.plot(u, c100_traj, color=C_NAVY, lw=2.0, label=f'ResNet-18 C100 Smart (mean {c100_traj.mean():.2f})')
    ax2.plot(u, imr_traj, color=C_AMBER, lw=1.8, ls='-.', label=f'ConvNeXt ImR Smart (mean {imr_traj.mean():.2f})')
    ax2.plot(u, vit_traj, color=C_TERRA, lw=2.0, label=f'ViT-S/16 C100 Smart (mean {vmean:.2f})')
    ax2.plot(u, matched_vit, color=C_SAGE, lw=2.0, ls='--', label='Matched-Amount Ramp (same mean)')
    ax2.set_xlabel('Task Progress (Fraction of Updates)')
    ax2.set_ylabel('Replay Ratio λ(u)')
    ax2.set_ylim(-0.03, 1.32)
    ax2.set_title('(b) Controller vs. Matched Ramp')
    ax2.legend(loc='upper center', ncol=1, fontsize=6.6, frameon=True, framealpha=0.92)

    # --- Panel (c): Response Curves (Rot-5 vs CIFAR-100 ResNet-18 vs ViT-S/16) ---
    ax3 = fig.add_subplot(gs[2])
    rot_rc = load_json(ROOT / 'results/legacy/mlp_response_curve_results.json')
    cell_r = next(c for c in rot_rc['cells'] if c['baseline'] == 0.3 and c['buffer'] == 0.02)
    rot_n = len(next(a for a in cell_r['arms'] if a['arm'].startswith('window_'))['effects']['average']['values'])
    rot_vals = np.array([np.mean(a['effects']['average']['values']) for a in cell_r['arms'] if a['arm'].startswith('window_')])
    rot_u = (np.arange(1, 13) - 0.5) / 12.0
    ax3.plot(rot_u, rot_vals / np.max(rot_vals), 'o-', color=C_NAVY, lw=1.8, ms=4.5,
             label=f'Rot-5 MLP (n={rot_n}, peak +{rot_vals.max():.2f} pp)')

    c100_rc = m2.get('c100_response_curve')
    if not c100_rc or len(c100_rc) != 10:
        raise ValueError('Missing 10-window c100_response_curve in results/resnet_core/summary.json')
    c_vals = np.array([r['final']['diff'] for r in c100_rc])
    c_u = (np.arange(1, 11) - 0.5) / 10.0
    lbl_c = f'CIFAR-100 ResNet-18 (n={c100_rc[0]["final"]["n"]}, peak +{c_vals.max():.2f} pp)'
    ax3.plot(c_u, c_vals / max(np.max(c_vals), 0.1), 's-', color=C_TERRA, lw=1.8, ms=4.5, label=lbl_c)

    vit_rc = m3.get('response_curves', {}).get('vit-pre-c100')
    if not vit_rc or len(vit_rc) != 10:
        raise ValueError('Missing 10-window vit-pre-c100 response curve in results/modern_scale/summary.json')
    v_vals = np.array([r['final']['diff'] for r in vit_rc])
    v_u = (np.arange(1, 11) - 0.5) / 10.0
    ax3.plot(v_u, v_vals / max(np.max(v_vals), 0.1), 'D-', color=C_SAGE, lw=1.8, ms=4.5,
             label=f'ViT-S/16 C100 (n={vit_rc[0]["final"]["n"]}, peak +{v_vals.max():.2f} pp)')

    ax3.axhline(0.0, color='#666666', lw=0.7, ls=':')
    ax3.set_xlabel('Window Position in Task (Fraction)')
    ax3.set_ylabel('Normalized Window Gain (Δ / Peak Δ)')
    ax3.set_title('(c) Late Peak & Terminal Drop')
    ax3.set_ylim(-1.65, 1.32)
    ax3.legend(loc='upper left', fontsize=6.8)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / 'fig1_overview.png')
    fig.savefig(OUT / 'fig1_overview.pdf')
    plt.close(fig)
    print('Wrote fig1_overview.{png,pdf}')


# ==============================================================================
# FIGURE 2: Reconciling MNIST vs CIFAR-100 & Graceful Degradation (Mechanism Probes + Theory)
#   (a) EOS Sharpness Trajectory eta_r * h_max(r) vs Stability Limit 3.8
#   (b) Ruling Out BatchNorm Recency: GroupNorm & Frozen-BN Window-10 Curves
#   (c) Graceful Degradation Heatmap under Non-Shared Hessians (overlap x ratio)
# ==============================================================================
def make_fig2():
    m4 = load_json(ROOT / 'results/mechanism/summary.json')
    m2 = load_json(ROOT / 'results/resnet_core/summary.json')
    diffh_csv = ROOT / 'results/theory/momentum_diffH_grid.csv'
    if not diffh_csv.exists():
        raise FileNotFoundError(f'Missing {diffh_csv}')

    fig = plt.figure(figsize=(13.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.1], wspace=0.30)

    # --- Panel (a): EOS Trajectory ---
    ax = fig.add_subplot(gs[0])
    for tag, lbl, col, mk in [
        ('c100_res18', 'CIFAR-100 ResNet-18 (n=3, in-task)', C_TERRA, 's'),
        ('rot5_mlp',   'Rot-5 MLP (n=1–3, in-task)',          C_NAVY,  'o'),
    ]:
        pts = [p for p in m4['eos_traj'][tag] if p['frac'] < 0.99]
        xs = [p['frac'] for p in pts]
        ys = [max(p['eta_h'], 1e-3) for p in pts]
        ax.plot(xs, ys, f'{mk}-', color=col, lw=2.0, ms=5, label=lbl)
    ax.axhline(3.8, color='#222222', lw=1.3, ls='--', label='Heavy-ball limit 2(1+β) = 3.8')
    ax.axvspan(0.65, 0.83, color='#eef6f1', alpha=0.75, zorder=0, label='Cor. 4.1b t_stab band')
    ax.set_yscale('log')
    ax.set_xlabel('Task Progress (Fraction of Updates)')
    ax.set_ylabel(r'Sharpness Product $\eta_r \cdot h_{\max}(r)$ (log scale)')
    ax.set_title('(a) EOS Crossing Marks Late-Window Onset')
    ax.set_ylim(2e-3, 100)
    ax.legend(loc='lower left', fontsize=7.4)

    # --- Panel (b): Standard BN vs Frozen-BN in W10 vs GroupNorm ---
    ax2 = fig.add_subplot(gs[1])
    bn_base_st, bn_n = csv_stage_mean('results/csv/resnet_core_runs.csv', 'c100-lim-base', 'rc_base0.3')
    bnfrz_base_st, bnfrz_n = csv_stage_mean('results/csv/mechanism_runs.csv', 'm4_bnfrz_rc', 'rc_base0.3')
    gn_base_st, gn_n = csv_stage_mean('results/csv/mechanism_runs.csv', 'm4_gn_rc', 'rc_base0.3')

    pts = m2['c100_response_curve']
    ws = np.array([p['window'] for p in pts]) - 0.14
    ms = np.array([p['final']['diff'] for p in pts])
    lo = np.array([p['final']['lo'] for p in pts])
    hi = np.array([p['final']['hi'] for p in pts])
    ax2.errorbar(ws, ms, yerr=[ms - lo, hi - ms], fmt='o-', color=C_NAVY,
                 ecolor=C_NAVY, lw=1.7, capsize=2.5, ms=4.5,
                 label=f'Standard BN (n={bn_n}, {bn_base_st:.1f}% base)')
    for key, lbl, col, mk, off in [
        ('bnfrz_rc', f'Frozen-BN in W10 (n={bnfrz_n}, {bnfrz_base_st:.1f}% base)', C_AMBER, 's', +0.02),
        ('gn_rc',    f'GroupNorm (n={gn_n}, {gn_base_st:.1f}% undertrained)',      C_SAGE,  'D', +0.16),
    ]:
        pts = m4[key]
        ws = np.array([p['window'] for p in pts]) + off
        ms = np.array([p['final']['diff'] for p in pts])
        lo = np.array([p['final']['lo'] for p in pts])
        hi = np.array([p['final']['hi'] for p in pts])
        ax2.errorbar(ws, ms, yerr=[ms - lo, hi - ms], fmt=f'{mk}-', color=col,
                     ecolor=col, lw=1.7, capsize=2.5, ms=4.5, label=lbl)
    ax2.axhline(0.0, color='#666666', lw=0.8, ls=':')
    ax2.set_xlabel('Window Index (1–10, +0.3 Replay Bump)')
    ax2.set_ylabel('Final Accuracy Gain Δ (pp, 95% t-CI)')
    ax2.set_title('(b) BN Freeze Rescues W10 vs. Standard BN')
    ax2.set_xticks(range(1, 11))
    ax2.legend(loc='upper left', fontsize=6.7)

    # --- Panel (c): Non-Shared Hessian Graceful Degradation Heatmap ---
    ax3 = fig.add_subplot(gs[2])
    if diffh_csv.exists():
        rows = [r for r in csv.DictReader(diffh_csv.open())
                if abs(float(r['beta']) - 0.9) < 1e-6 and float(r['ratio_h_new_over_old']) >= 1.0]
        ovs = sorted({float(r['overlap_target']) for r in rows}, reverse=True)
        rats = sorted({float(r['ratio_h_new_over_old']) for r in rows})
        mat = np.zeros((len(ovs), len(rats)))
        pmat = np.zeros((len(ovs), len(rats)), dtype=int)
        for r in rows:
            i = ovs.index(float(r['overlap_target']))
            j = rats.index(float(r['ratio_h_new_over_old']))
            mat[i, j] = float(r['cosine_sim_vs_shared_mean'])
            pmat[i, j] = int(round(float(r['peak_win_inf'])))
        im = ax3.imshow(mat, cmap='YlGn', vmin=0.75, vmax=1.0, aspect='auto')
        for i in range(len(ovs)):
            for j in range(len(rats)):
                ax3.text(j, i, f"W{pmat[i,j]}\n{mat[i,j]:.2f}", ha='center', va='center',
                         fontsize=7.3, color='#111111', fontweight='bold' if pmat[i,j]==10 else 'normal')
        ax3.set_xticks(range(len(rats)))
        ax3.set_xticklabels([f'{r:g}x' for r in rats])
        ax3.set_yticks(range(len(ovs)))
        ax3.set_yticklabels([f'{o:.1f}' for o in ovs])
        ax3.set_xlabel(r'Curvature Ratio $h_{\mathrm{new}} / h_{\mathrm{old}}$')
        ax3.set_ylabel('Top-Subspace Overlap (Old / New)')
        ax3.set_title(r'(c) Graceful Degradation ($H_o \neq H_n, \beta=0.9$)')
        cb = plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
        cb.set_label('Cosine Sim. vs. A1', fontsize=8)

    fig.savefig(OUT / 'fig2_mechanisms.png')
    fig.savefig(OUT / 'fig2_mechanisms.pdf')
    plt.close(fig)
    print('Wrote fig2_mechanisms.{png,pdf}')


# ==============================================================================
# FIGURE 3: Sensitivity (Batch Scaling & LR Schedules) + Reproduction Audit
# ==============================================================================
def make_fig3():
    m5 = load_json(ROOT / 'results/sensitivity/summary.json')

    fig = plt.figure(figsize=(13.5, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.1, 1.05], wspace=0.30)

    # --- Panel (a): Batch-Size Scaling (Frozen - Live) ---
    ax = fig.add_subplot(gs[0])
    pts = [p for p in m5['batch'] if p['batch'] <= 400]   # well-trained B=50..400
    bs = [p['batch'] for p in pts]
    xs = np.arange(len(bs))
    for metric, col, mk, off, lbl in [
        ('stage', C_NAVY, 'o', -0.08, 'Stage-Avg Δ (Frozen − Live)'),
        ('final', C_SAGE, 'D', +0.08, 'Final Δ (Frozen − Live)'),
    ]:
        ms = np.array([p[metric]['diff'] for p in pts])
        lo = np.array([p[metric]['lo'] for p in pts])
        hi = np.array([p[metric]['hi'] for p in pts])
        ax.errorbar(xs + off, ms, yerr=[ms - lo, hi - ms], fmt=f'{mk}-', color=col,
                    ecolor=col, lw=1.7, capsize=3, ms=5, label=lbl)
    ax.axhspan(-1.0, 1.0, color='#f0ece3', zorder=0, label='±1 pp equiv. band')
    ax.axhline(0.0, color='#333333', lw=0.8, ls='--')
    ax.set_xticks(xs)
    ax.set_xticklabels([f'B={b}\n(lr={p["lr"]:.2g})' for b, p in zip(bs, pts)], fontsize=7.8)
    ax.set_ylabel('Accuracy Difference (pp, 95% t-CI)')
    ax.set_title('(a) Batch-Size Scaling (Scaled LR, n=5)')
    ax.set_ylim(-3.8, 2.5)
    ax.text(0.98, 0.96, 'B=800 omitted (undertrained, 18%)', transform=ax.transAxes,
            ha='right', va='top', fontsize=6.6, color='#555555', style='italic')
    ax.legend(loc='lower left', fontsize=7.0)

    # --- Panel (b): LR-Schedule Sweep (Ramp - Fixed 0.5 & Win10 - Win9) ---
    ax2 = fig.add_subplot(gs[1])
    lrs = m5['lr']
    xs = np.arange(len(lrs))
    w = 0.35
    rf_m = np.array([p['ramp_vs_fixed_final']['diff'] for p in lrs])
    rf_e = np.array([p['ramp_vs_fixed_final']['hi'] - p['ramp_vs_fixed_final']['diff'] for p in lrs])
    w98_m = np.array([p['win10_minus_9']['diff'] for p in lrs])
    w98_e = np.array([p['win10_minus_9']['hi'] - p['win10_minus_9']['diff'] for p in lrs])
    ax2.bar(xs - w/2, rf_m, width=w, yerr=rf_e, color=C_SAGE, alpha=0.88, capsize=2.5, label='Ramp − Fixed 0.5 (Final)')
    ax2.bar(xs + w/2, w98_m, width=w, yerr=w98_e, color=C_NAVY, alpha=0.85, capsize=2.5, label='Win 10 − Win 9 (Final)')
    ax2.axhline(0.0, color='#333333', lw=0.8)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([p['lr_sched'] for p in lrs], fontsize=8.2)
    ax2.set_ylabel('Final Accuracy Δ (pp, 95% t-CI)')
    ax2.set_title('(b) LR-Schedule Sensitivity (CIFAR-100)')
    ax2.legend(loc='upper right', fontsize=7.3)

    # --- Panel (c): Reproduction Audit (computed dynamically from results/csv/*.csv) ---
    # Published reference benchmarks from Chen et al. (CVPR 2026), Table 1:
    PUBLISHED_C100 = (64.58, 63.84)
    PUBLISHED_TINY = (42.37, 43.09)
    specs_c = [
        ('C100\nOrig',   'results/csv/reproduction_runs.csv', 'c100_orig',         'smart', 'ramp'),
        ('C100\nK+Seen', 'results/csv/reproduction_runs.csv', 'c100_kaiming_seen', 'smart', 'ramp'),
        ('C100\nFresh',  'results/csv/resnet_core_runs.csv',  'c100-lim-base',     'smart', 'ramp_02_08'),
        ('C100\ne=60',   'results/csv/sensitivity_runs.csv',  'm5-e60',            'live',  'ramp_02_08'),
    ]
    specs_t = [
        ('Tiny\nOrig',   'results/csv/reproduction_runs.csv', 'tiny_scratch',      'smart', 'ramp'),
        ('Tiny\nFresh',  'results/csv/resnet_core_runs.csv',  'tiny-lim-base',     'smart', 'ramp_02_08'),
    ]
    cats, smart_v, ramp_v = [], [], []
    for lbl, csv_rel, cell, s_arm, r_arm in specs_c:
        sm, n_s = csv_stage_mean(csv_rel, cell, s_arm)
        rm, _ = csv_stage_mean(csv_rel, cell, r_arm)
        cats.append(f'{lbl}\n(n={n_s})'); smart_v.append(sm); ramp_v.append(rm)
    cats.append('C100\nPub.'); smart_v.append(PUBLISHED_C100[0]); ramp_v.append(PUBLISHED_C100[1])
    for lbl, csv_rel, cell, s_arm, r_arm in specs_t:
        sm, n_s = csv_stage_mean(csv_rel, cell, s_arm)
        rm, _ = csv_stage_mean(csv_rel, cell, r_arm)
        cats.append(f'{lbl}\n(n={n_s})'); smart_v.append(sm); ramp_v.append(rm)
    cats.append('Tiny\nPub.'); smart_v.append(PUBLISHED_TINY[0]); ramp_v.append(PUBLISHED_TINY[1])

    ax3 = fig.add_subplot(gs[2])
    xs = np.arange(len(cats))
    w = 0.36
    ax3.bar(xs - w/2, smart_v, width=w, color=C_TERRA, alpha=0.88, label='Smart Replay')
    ax3.bar(xs + w/2, ramp_v,  width=w, color=C_NAVY,  alpha=0.88, label='Linear Ramp')
    ax3.axvline(4.5, color='#888888', lw=0.8, ls=':')
    ax3.set_xticks(xs)
    ax3.set_xticklabels(cats, fontsize=6.2)
    ax3.set_ylabel('Stage-Averaged Accuracy (%)')
    ax3.set_title('(c) Reproduction Gap Audit')
    ax3.set_ylim(0, 75)
    ax3.legend(loc='upper right', fontsize=7.0)

    fig.savefig(OUT / 'fig3_sensitivity_repro.png')
    fig.savefig(OUT / 'fig3_sensitivity_repro.pdf')
    plt.close(fig)
    print('Wrote fig3_sensitivity_repro.{png,pdf}')


# ==============================================================================
# FIGURE 4: Per-Step Loss Curves & Shared-Seed Task Accuracy Trajectories
# ==============================================================================
def make_fig4():
    res_dir = ROOT / 'results/resnet_core/cifar100'
    if not res_dir.exists():
        raise FileNotFoundError(f'Missing CIFAR-100 results directory: {res_dir}')

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.7))
    arm_specs = [
        ('smart',         'Live Smart Replay',  C_TERRA, '-'),
        ('frozen_src0',   'Frozen Smart',       C_NAVY,  '--'),
        ('matched_ramp',  'Matched Ramp',       C_SAGE,  '-'),
        ('matched_const', 'Matched Constant',   C_AMBER, ':'),
        ('frozen_rev',    'Reversed Frozen',    C_SLATE, '-.'),
    ]
    # Panel (a): Per-step Training Loss (Task 5, n=3, +-1 SE)
    # Panel (b): Held-Out Old-Task Test Loss (Task 5, n=3, +-1 SE; diagnostic only)
    for arm, lbl, col, ls in arm_specs:
        files = sorted(res_dir.glob(f'm2-c100-lim-base-{arm}-s*/result.json'))
        tlogs, vlogs = [], []
        for f in files:
            r = json.loads(f.read_text())
            if r.get('loss_log'):
                t4_tr = [e for e in r['loss_log'] if e['task'] == 4 and e.get('train_loss') is not None]
                t4_vo = [e for e in r['loss_log'] if e['task'] == 4 and e.get('val_old_loss') is not None]
                if t4_tr:
                    tlogs.append(t4_tr)
                if t4_vo:
                    vlogs.append(t4_vo)
        if tlogs:
            xs = [e['update'] for e in tlogs[0]]
            arr = np.array([[e['train_loss'] for e in lg] for lg in tlogs], float)
            ys = arr.mean(axis=0)
            se = arr.std(axis=0, ddof=1) / math.sqrt(len(tlogs)) if len(tlogs) > 1 else np.zeros_like(ys)
            axes[0].plot(xs, ys, ls=ls, color=col, lw=1.8, label=f'{lbl} (n={len(tlogs)})')
            axes[0].fill_between(xs, ys - se, ys + se, color=col, alpha=0.12)
        if vlogs:
            xs = [e['update'] for e in vlogs[0]]
            arr = np.array([[e['val_old_loss'] for e in lg] for lg in vlogs], float)
            ys = arr.mean(axis=0)
            se = arr.std(axis=0, ddof=1) / math.sqrt(len(vlogs)) if len(vlogs) > 1 else np.zeros_like(ys)
            axes[1].plot(xs, ys, ls=ls, color=col, lw=1.8, label=f'{lbl} (n={len(vlogs)})')
            axes[1].fill_between(xs, ys - se, ys + se, color=col, alpha=0.12)
    axes[0].set_xlabel('Update Within Final Task (Task 5)')
    axes[0].set_ylabel('Training Loss (CE, ±1 SE)')
    axes[0].set_title('(a) Per-Step Training Loss (n=3)')
    axes[0].legend(loc='upper right', fontsize=7.0)

    axes[1].set_xlabel('Update Within Final Task (Task 5)')
    axes[1].set_ylabel('Old-Task Test Loss (CE, ±1 SE)')
    axes[1].set_title('(b) Held-Out Old-Task Test Loss (n=3)')
    axes[1].legend(loc='upper right', fontsize=7.0)

    # Panel (c): Shared-seed task-boundary accuracy trajectory (n=10)
    plotted_acc = False
    for arm, lbl, col, ls in arm_specs:
        files = sorted(res_dir.glob(f'm2-c100-lim-base-{arm}-s*/result.json'))
        mats = [np.array(json.loads(f.read_text())['accuracy_matrix'], float) for f in files]
        if len(mats) >= 3:
            seen = np.array([[np.nanmean(A[i, :i+1]) for i in range(5)] for A in mats])
            m = seen.mean(0)
            h = student_t.ppf(0.975, len(mats) - 1) * seen.std(0, ddof=1) / math.sqrt(len(mats))
            ts = np.arange(1, 6)
            axes[2].plot(ts, m, f'o{ls}', color=col, lw=1.8, ms=4.3, label=f'{lbl} (n={len(mats)})')
            axes[2].fill_between(ts, m - h, m + h, color=col, alpha=0.10)
            plotted_acc = True
    if plotted_acc:
        axes[2].set_xlabel('Tasks Learned (CIFAR-100, Limited Memory)')
        axes[2].set_ylabel('Mean Accuracy Across Seen Tasks (%)')
        axes[2].set_xticks(range(1, 6))
        axes[2].set_title('(c) Seen-Task Accuracy Trajectory (n=10)')
        axes[2].legend(loc='upper right', fontsize=7.0)

    fig.tight_layout()
    fig.savefig(OUT / 'fig4_loss_and_trajectory.png')
    fig.savefig(OUT / 'fig4_loss_and_trajectory.pdf')
    plt.close(fig)
    print('Wrote fig4_loss_and_trajectory.{png,pdf}')


def make_fig5():
    """All 5 empirical response curves with 95% paired t-CIs."""
    m2 = load_json(ROOT / 'results/resnet_core/summary.json')
    m3 = load_json(ROOT / 'results/modern_scale/summary.json')
    rot_rc = load_json(ROOT / 'results/legacy/mlp_response_curve_results.json')
    cell_r = next(c for c in rot_rc['cells'] if c['baseline'] == 0.3 and c['buffer'] == 0.02)

    panels = []
    # 1. Rot-5 MLP (12 windows, n=5)
    r_w, r_m, r_lo, r_hi = [], [], [], []
    for idx, a in enumerate([a for a in cell_r['arms'] if a['arm'].startswith('window_')]):
        vals = np.array(a['effects']['average']['values'], float)
        m = float(vals.mean())
        h = float(student_t.ppf(0.975, len(vals)-1) * vals.std(ddof=1) / math.sqrt(len(vals)))
        r_w.append(idx + 1); r_m.append(m); r_lo.append(m - h); r_hi.append(m + h)
    panels.append(('(a) Rot-5 MLP (n=5, 12w)', r_w, r_m, r_lo, r_hi, C_NAVY, 'Peak W10/12'))

    # 2. CIFAR-100 ResNet-18 (n=10, Kaiming+Seen)
    if m2 and m2.get('c100_response_curve'):
        rc = m2['c100_response_curve']
        panels.append((f'(b) CIFAR-100 ResNet-18 (n={rc[0]["final"]["n"]})',
                       [x['window'] for x in rc], [x['final']['diff'] for x in rc],
                       [x['final']['lo'] for x in rc], [x['final']['hi'] for x in rc], C_TERRA, 'Peak W9/10'))
    # 3-5. ViT Response Curves
    for key, title, col, note in [
        ('vit-pre-c100', '(c) ViT-S/16 Pre. C100', C_SAGE, 'Peak W9/10'),
        ('vit-pre-imr',  '(d) ViT-S/16 Pre. ImR',  C_AMBER, 'W9 +0.65 (CIs span 0)'),
        ('vit-scr-c100', '(e) ViT-S/4 Scratch C100', C_SLATE, 'Peak W10 (under-conv.)'),
    ]:
        rc = (m3.get('response_curves', {}).get(key) if m3 else None)
        if rc:
            panels.append((f'{title} (n={rc[0]["final"]["n"]})',
                           [x['window'] for x in rc], [x['final']['diff'] for x in rc],
                           [x['final']['lo'] for x in rc], [x['final']['hi'] for x in rc], col, note))

    fig, axes = plt.subplots(1, len(panels), figsize=(14.5, 3.2), sharey=False)
    for ax, (title, ws, ms, lo, hi, col, note) in zip(axes, panels):
        ws, ms, lo, hi = map(np.array, (ws, ms, lo, hi))
        ax.axhline(0.0, color='#666666', lw=0.8, ls=':')
        ax.errorbar(ws, ms, yerr=[ms - lo, hi - ms], fmt='o-', color=col, ecolor=col,
                    lw=1.7, capsize=2.5, ms=4.2)
        pk = int(np.argmax(ms))
        ax.scatter([ws[pk]], [ms[pk]], s=55, color=col, edgecolor='#111111', zorder=5)
        ax.set_title(title, fontsize=9.1)
        ax.set_xlabel('Window')
        ax.set_xticks(range(2, int(ws.max()) + 1, 2))
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_hi + 0.16 * (y_hi - y_lo))
        ax.text(0.50, 0.96, note, transform=ax.transAxes, fontsize=7.5, color=col, fontweight='bold', va='top', ha='center')
    axes[0].set_ylabel('Final Accuracy Δ (pp, 95% t-CI)')
    fig.tight_layout()
    fig.savefig(OUT / 'fig5_response_curves_all.png')
    fig.savefig(OUT / 'fig5_response_curves_all.pdf')
    plt.close(fig)
    print('Wrote fig5_response_curves_all.{png,pdf}')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print('ALL FIGURES WRITTEN TO', OUT)
