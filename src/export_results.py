#!/usr/bin/env python3
"""Export clean raw CSV & JSON result tables for every experiment suite into paper/data/.

Usage:
  python3 src/export_results.py
"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'csv'


def scan_runs(dirs, suite_name):
    rows = []
    seen = set()
    for d in dirs:
        d = Path(d)
        if not d.exists():
            continue
        for rp in sorted(d.glob('*/result.json')):
            try:
                r = json.loads(rp.read_text())
            except Exception:
                continue
            if r.get('status') != 'PASS':
                continue
            cfg = r['config']
            rid = cfg['run_id']
            if rid in seen:
                continue
            seen.add(rid)
            A = np.array(r['accuracy_matrix'], float)
            T = A.shape[0]
            B = cfg.get('batch', 200)
            rep_tot = sum(tr['replay_total'] for tr in r['trace'] if tr['pool'] > 0)
            upd_tot = sum(tr['steps_run'] for tr in r['trace'] if tr['pool'] > 0)
            lam_mean = rep_tot / max(1, upd_tot * B)
            forg = float(np.mean([A[i, i] - A[T - 1, i] for i in range(T - 1)])) if T > 1 else 0.0
            rows.append(dict(
                suite=suite_name,
                run_id=rid,
                cell=cfg.get('cell', ''),
                arm=cfg.get('arm', ''),
                benchmark=cfg.get('benchmark', ''),
                arch=cfg.get('arch') or ('resnet34' if cfg.get('benchmark') == 'tiny' else ('mlp' if cfg.get('benchmark') in ('rmnist', 'pmnist') else 'cifar_resnet18')),
                tasks=cfg.get('tasks', T),
                seed=cfg.get('seed', ''),
                batch=B,
                lr=cfg.get('lr', ''),
                epochs=cfg.get('epochs', 20),
                cl_method=cfg.get('cl_method', 'er'),
                stage_avg_acc=round(float(r['stage_average_accuracy']), 4),
                final_acc=round(float(r['final_average_accuracy']), 4),
                task1_acc=round(float(A[0, 0]), 4),
                mean_diag_acc=round(float(np.mean(np.diag(A))), 4),
                last_forgetting=round(forg, 4),
                mean_replay_ratio=round(lam_mean, 5),
                total_replay_examples=int(rep_tot),
                probe_forward=int(r['counts'].get('probe_forward', 0)),
                train_forward=int(r['counts'].get('forward', 0)),
                wall_seconds=round(float(r['wall_seconds']), 2),
                device=r.get('device', ''),
            ))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    suites = [
        ('reproduction', [ROOT / 'results/reproduction/audit', ROOT / 'results/reproduction/tiny_audit']),
        ('resnet_core',  [ROOT / 'results/resnet_core/cifar100', ROOT / 'results/resnet_core/tiny_imagenet']),
        ('modern_scale', [ROOT / 'results/modern_scale/runs']),
        ('mechanism',    [ROOT / 'results/mechanism/runs']),
        ('sensitivity',  [ROOT / 'results/sensitivity/runs']),
    ]
    all_rows = []
    counts = {}
    for sname, dirs in suites:
        rs = scan_runs(dirs, sname)
        counts[sname] = len(rs)
        all_rows.extend(rs)
        if rs:
            p = OUT / f'{sname}_runs.csv'
            with p.open('w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
                w.writeheader()
                w.writerows(rs)

    if all_rows:
        p_all = OUT / 'all_runs.csv'
        with p_all.open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

    # Also export Hessian / EOS / Delta probes to CSV
    probe_dir = ROOT / 'results/mechanism/probes'
    prows = []
    if probe_dir.exists():
        for fp in sorted(probe_dir.glob('*.json')):
            d = json.loads(fp.read_text())
            da = d.get('delta_analysis', {})
            prows.append(dict(
                probe_id=fp.stem,
                benchmark=d.get('benchmark'),
                run_id=d.get('run_id'),
                seed=d.get('seed'),
                phase=d.get('phase'),
                task=d.get('task'),
                frac=round(float(d.get('frac', 0)), 3),
                lr_cur=d.get('lr_cur'),
                top_h_mix=round(float(d['mix']['eigenvalues'][0]), 4),
                eta_cur_h_max=round(float(d['mix']['eta_cur_h'][0]), 4),
                overlap_old_new=round(float(d.get('overlap_old_new', 0)), 4),
                median_ratio_new_old=round(float(d.get('median_ratio_new_over_old', 0)), 4),
                h_eff_mix=round(float(da['h_eff_mix']), 5) if 'h_eff_mix' in da else '',
                kappa_eff_mix=round(float(da['kappa_eff_mix']), 2) if 'kappa_eff_mix' in da else '',
                quad_old=round(float(da['quad_old']), 4) if 'quad_old' in da else '',
                top10_disp_frac=round(float(da['top_k_displacement_frac']), 5) if 'top_k_displacement_frac' in da else '',
            ))
        if prows:
            with (OUT / 'hessian_eos_probes.csv').open('w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(prows[0].keys()))
                w.writeheader()
                w.writerows(prows)

    pilot_cnt = sum(1 for r in all_rows if 'smoke' in r['run_id'].lower() or 'smoke' in r['cell'].lower())
    summary = dict(
        total_training_runs=len(all_rows),
        evaluation_runs=len(all_rows) - pilot_cnt,
        single_seed_pilots=pilot_cnt,
        per_suite=counts,
        hessian_probes=len(prows),
    )
    (OUT / 'manifest.json').write_text(json.dumps(summary, indent=2))
    print('EXPORTED:', json.dumps(summary))


if __name__ == '__main__':
    main()
