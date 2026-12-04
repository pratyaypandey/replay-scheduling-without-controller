#!/usr/bin/env python3
"""Registered analysis from validated public summaries only; never opens raw paths."""
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (2896159176, 1144656215, 4233995951, 123551664, 3826667111)
BENCHMARKS = ('rot5', 'perm5', 'hetero10', 'fashion5')
ARMS = ('h04', 'fixed', 'smart', 'constant', 'linear', 'linear_matched', 'union')
METRICS = ('final_average_accuracy', 'stage_average_accuracy')
T_CRIT = 2.7764451051977987


def load_summaries():
    rows = {}
    for path in sorted((HERE / 'summaries').glob('*.json')):
        row = json.loads(path.read_text())
        key = (row['benchmark'], float(row['buffer']), row['arm'], row['seed'])
        if key in rows:
            raise ValueError(f'duplicate summary {key}')
        if key[0] not in BENCHMARKS or key[1] not in (.02, .10) or key[2] not in ARMS or key[3] not in SEEDS:
            raise ValueError(f'unregistered summary {path.name}')
        n_tasks = 10 if key[0] == 'hetero10' else 5
        assert row['audit_verdict'] == 'PASS', path.name
        assert len(row['audits']) == n_tasks, path.name
        for audit in row['audits']:
            assert audit['all_batch_hashes_reconstructed'] is True, path.name
            assert audit['matches_constant_same_exposure_ordered_streams'] is True, path.name
            assert audit['batch_hashes_checked'] == 1200, path.name
            assert audit['old_total'] + audit['new_total'] == 240000, path.name
        for kind in ('forward', 'backward'):
            assert row['logical_counts'][f'training_{kind}_examples'] == n_tasks * 240000, path.name
        for metric in METRICS:
            assert math.isfinite(row[metric]), path.name
        row['_summary'] = path.name
        rows[key] = row
    return rows


def paired(h04, comparator, metric):
    seeds = [seed for seed in SEEDS if seed in h04 and seed in comparator]
    differences = [h04[seed][metric] - comparator[seed][metric] for seed in seeds]
    result = {'n': len(seeds), 'seeds': seeds, 'missing_seeds': [seed for seed in SEEDS if seed not in seeds],
              'differences_pp': differences, 'mean_pp': statistics.mean(differences) if differences else None,
              'ci95_pp': None, 'status': 'MISSING'}
    if len(seeds) == 5:
        half_width = T_CRIT * statistics.stdev(differences) / math.sqrt(5)
        result.update(ci95_pp=[result['mean_pp'] - half_width, result['mean_pp'] + half_width], status='COMPLETE')
    return result


def checks(arms):
    source_checks, exposure_checks = [], []
    for seed in SEEDS:
        available = {arm: data[seed] for arm, data in arms.items() if seed in data}
        if available:
            reference = next(iter(available.values()))['inputs']
            # Compare hashes only. Stored raw-file path strings are never followed.
            fingerprint = lambda inputs: {k: v for k, v in inputs.items() if k == 'arrays' or k.endswith('sha256') or k == 'input_files'}
            equal = all(fingerprint(row['inputs']) == fingerprint(reference) for row in available.values())
            source_checks.append({'seed': seed, 'arms': list(available), 'status': 'PASS' if equal else 'FAIL',
                                  'complete': len(available) == len(ARMS)})
        matched = {arm: available[arm] for arm in ('h04', 'constant', 'linear_matched') if arm in available}
        if matched:
            signatures = [[(a['domain'], a['old_total'], a['new_total'], a['old_stream_sha256'], a['new_stream_sha256'])
                           for a in row['audits']] for row in matched.values()]
            equal = all(value == signatures[0] for value in signatures)
            exposure_checks.append({'seed': seed, 'arms': list(matched), 'status': 'PASS' if equal else 'FAIL',
                                    'complete': len(matched) == 3})
    assert all(x['status'] == 'PASS' for x in source_checks), 'source array mismatch'
    assert all(x['status'] == 'PASS' for x in exposure_checks), 'matched replay/source exposure mismatch'
    return {'same_source_arrays': source_checks, 'equal_replay_and_ordered_streams': exposure_checks}


def cell_analysis(rows, benchmark, buffer):
    arms = {arm: {seed: rows[(benchmark, buffer, arm, seed)] for seed in SEEDS
                  if (benchmark, buffer, arm, seed) in rows} for arm in ARMS}
    result = {'benchmark': benchmark, 'buffer': buffer, 'held_out': benchmark == 'fashion5',
              'checks': checks(arms), 'metrics': {}}
    for metric in METRICS:
        means = {arm: {'n': len(data), 'mean': statistics.mean(row[metric] for row in data.values()) if data else None,
                       'missing_seeds': [seed for seed in SEEDS if seed not in data],
                       'replay_total_mean': statistics.mean(row['replay_total'] for row in data.values()) if data else None,
                       'per_seed': [{'seed': seed, 'accuracy': row[metric], 'replay_total': row['replay_total'], 'summary': 'experiments/confirm-h04/summaries/' + row['_summary']} for seed, row in data.items()]} for arm, data in arms.items()}
        contrasts = {arm: paired(arms['h04'], arms[arm], metric) for arm in ARMS if arm != 'h04'}
        baseline_complete = all(means[arm]['n'] == 5 for arm in ('fixed', 'smart'))
        best = max(('fixed', 'smart'), key=lambda arm: means[arm]['mean']) if baseline_complete else None
        p1 = {'better_baseline': best, 'status': 'MISSING', 'contrast': contrasts[best] if best else None,
              'threshold_pp': -0.5}
        if best and contrasts[best]['status'] == 'COMPLETE':
            p1['status'] = 'CONFIRMED' if contrasts[best]['ci95_pp'][0] > -.5 else 'REFUTED'
        predicted = benchmark in ('rot5', 'hetero10') and buffer == .02
        p2 = {'registered_positive_prediction': predicted, 'contrast': contrasts['constant'], 'status': 'DESCRIPTIVE'}
        if predicted:
            p2['status'] = 'MISSING' if contrasts['constant']['status'] != 'COMPLETE' else ('CONFIRMED' if contrasts['constant']['ci95_pp'][0] > 0 else 'REFUTED')
        p3 = {'sign_prediction': None, 'contrast': contrasts['linear_matched'], 'status': 'MISSING'}
        if contrasts['linear_matched']['status'] == 'COMPLETE':
            lo, hi = contrasts['linear_matched']['ci95_pp']
            p3['status'] = 'H04_LOSS' if hi < 0 else ('H04_GAIN' if lo > 0 else 'INCONCLUSIVE')
        result['metrics'][metric] = {'arm_means': means, 'h04_minus': contrasts, 'P1': p1, 'P2': p2, 'P3': p3}
    return result


def probe_cost(rows):
    key = ('hetero10', .02, 'smart', SEEDS[0])
    if key not in rows:
        return {'status': 'MISSING'}
    row = rows[key]
    counts = row['logical_counts']
    gradients = row['gradient_call_timing']
    training_cpu = gradients['training']['cpu_seconds']
    probe_cpu = gradients['controller_boundary_probe']['cpu_seconds']
    controller_cpu = sum(x['controller_cpu_seconds'] for x in row['per_stage_controller_statistics'])
    statistics_cpu = sum(x['statistics_cpu_seconds'] for x in row['per_stage_controller_statistics'])
    total_cpu = row['cpu_seconds'] + row['checkpoint_cpu_seconds']
    intervals = 9 * 1200 / 50
    calls = counts['controller_boundary_probe_forward_calls']
    examples = counts['controller_boundary_probe_forward_examples']
    assert calls == counts['controller_boundary_probe_backward_calls']
    assert examples == counts['controller_boundary_probe_backward_examples']
    return {'status': 'MEASURED', 'summary': row['_summary'], 'runs': 1,
            'post_task_zero_updates': 10800, 'fifty_update_intervals': intervals,
            'extra_forward_calls': calls, 'extra_backward_calls': calls,
            'extra_forward_examples': examples, 'extra_backward_examples': examples,
            'extra_forward_calls_per_50_updates': calls / intervals, 'extra_backward_calls_per_50_updates': calls / intervals,
            'extra_forward_examples_per_50_updates': examples / intervals, 'extra_backward_examples_per_50_updates': examples / intervals,
            'controller_updates': sum(x['controller_calls'] for x in row['per_stage_controller_statistics']),
            'training_gradient_cpu_seconds': training_cpu, 'probe_gradient_cpu_seconds': probe_cpu,
            'controller_cpu_seconds': controller_cpu, 'statistics_cpu_seconds': statistics_cpu,
            'gradient_cpu_denominator_seconds': training_cpu + probe_cpu,
            'probe_fraction_gradient_cpu': probe_cpu / (training_cpu + probe_cpu),
            'probe_over_training_gradient_cpu': probe_cpu / training_cpu,
            'total_cpu_denominator_seconds': total_cpu,
            'probe_fraction_total_cpu': probe_cpu / total_cpu,
            'controller_fraction_total_cpu': controller_cpu / total_cpu,
            'statistics_fraction_total_cpu': statistics_cpu / total_cpu,
            'all_smart_overhead_fraction_total_cpu': (probe_cpu + controller_cpu + statistics_cpu) / total_cpu,
            'timing_scope': 'Gradient CPU includes task zero. Total CPU is post-task-zero run CPU plus checkpoint CPU, restoring task zero; excludes dataset setup and model/checkpoint restoration before run timer. Gradient counter overhead is included. No wall-time speedup inferred.',
            'limitations': 'One registered run, not a general estimate; no repeatability spread measured. Controller, statistics and probe categories are separately timed.'}


def interval_text(contrast):
    if contrast['ci95_pp'] is None:
        mean = 'unavailable' if contrast['mean_pp'] is None else f"{contrast['mean_pp']:+.4f}"
        return f"MISSING n={contrast['n']}/5; partial mean {mean}"
    lo, hi = contrast['ci95_pp']
    return f"{contrast['mean_pp']:+.4f} [{lo:+.4f}, {hi:+.4f}] n=5"


def report(data):
    lines = ['# H04 registered confirmation analysis', '',
             'Measured worker summaries only. No raw outputs are opened. Both accuracy metrics are percentage points. Paired two-sided 95% Student t intervals use the five registered fresh seeds, df=4, t=2.7764451051977987. No intervals or verdicts are manufactured from incomplete pairs. Cells and metrics are never pooled.', '',
             f"Available summaries: {data['available_summaries']}/280. Missing summaries: {280-data['available_summaries']}.", '',
             'P1 selects the larger complete five-seed mean of fixed and Smart separately in each cell/metric. Both baselines must be complete before selection. Its bar is lower bound > -0.5. P2 predicts lower bound > 0 only for original Rot-5 and Het-10 at 2%. All other constant contrasts are descriptive. P3 has no sign prediction; a loss with the entire interval below zero ends O2 as a headline for that cell/metric.', '']
    for heldout, title in ((False, 'Original benchmarks'), (True, 'Held-out FashionMNIST')):
        lines += [f'## {title}', '']
        for cell in data['cells']:
            if cell['held_out'] != heldout:
                continue
            lines += [f"### {cell['benchmark']} at {cell['buffer']:.0%}", '']
            for metric, item in cell['metrics'].items():
                lines += [f'**{metric}**', '', '| Arm | Mean accuracy | n |', '|---|---:|---:|']
                for arm, value in item['arm_means'].items():
                    mean = 'MISSING' if value['mean'] is None else f"{value['mean']:.6f}"
                    lines.append(f"| {arm} | {mean} | {value['n']}/5 |")
                lines += ['', '| H04 minus | Mean [95% CI] pp |', '|---|---|']
                for arm, contrast in item['h04_minus'].items():
                    lines.append(f'| {arm} | {interval_text(contrast)} |')
                lines += ['', f"P1 {item['P1']['status']}; better baseline {item['P1']['better_baseline'] or 'MISSING'}. P2 {item['P2']['status']}. P3 {item['P3']['status']}.", '']
    cost = data['task8']
    lines += ['## Smart Replay probe cost', '']
    if cost['status'] == 'MISSING':
        lines += ['MISSING first registered Smart summary.']
    else:
        lines += [f"Measured one Het-10 2% Smart run, seed {SEEDS[0]}. Audited full training work was 2,400,000 forward and backward examples. Over 10,800 updates after task zero ({cost['fifty_update_intervals']:.0f} intervals), probes added {cost['extra_forward_calls']} forward and {cost['extra_backward_calls']} backward calls, processing {cost['extra_forward_examples']:,} forward and {cost['extra_backward_examples']:,} backward examples in total. Per 50 updates that is {cost['extra_forward_calls_per_50_updates']:.6f} forward plus {cost['extra_backward_calls_per_50_updates']:.6f} backward calls and {cost['extra_forward_examples_per_50_updates']:.6f} examples in each direction. There were {cost['controller_updates']} controller updates.", '',
                  f"Probe gradient CPU was {cost['probe_gradient_cpu_seconds']:.6f}s, {100*cost['probe_fraction_gradient_cpu']:.4f}% of all gradient CPU ({cost['gradient_cpu_denominator_seconds']:.6f}s) or {100*cost['probe_over_training_gradient_cpu']:.4f}% additional relative to training gradient CPU. On the total CPU denominator ({cost['total_cpu_denominator_seconds']:.6f}s), probes were {100*cost['probe_fraction_total_cpu']:.4f}%, controller {100*cost['controller_fraction_total_cpu']:.4f}%, statistics {100*cost['statistics_fraction_total_cpu']:.4f}%, combined {100*cost['all_smart_overhead_fraction_total_cpu']:.4f}%.", '', cost['timing_scope'], '', cost['limitations']]
    lines += ['', '## Integrity and evidence classes', '',
              'The script checks every summary audit and exact work counts, identical source input hashes across available arms for each cell/seed, and equal replay counts plus identical ordered-stream hashes for H04, constant and matched linear. Partial checks are marked incomplete in analysis.json. Missing evidence remains unresolved. Means and intervals are measurements; registered P1/P2 claims and P3 descriptions are separate. No published benchmark bar is cleared here. Recovered historical baseline grids contain 9 fixed-ratio and 20 Smart configurations per original cell, each on two calibration seeds. Held-out settings transfer the Het-10 selections without Fashion tuning. H04 has zero new configurations tuned in this batch and a prior search of 11 completed distinct hypotheses recorded in ARCHIVE.md; these are not an equal tuning-budget comparison. Literal settings and source hashes are in baseline-transcription.json. CONFIRMED denotes a registered fresh-seed comparison only, never a published objective bar.']
    return '\n'.join(lines) + '\n'


def main():
    rows = load_summaries()
    data = {'evidence_class': 'measured public summaries', 'seeds': SEEDS, 't_critical_df4': T_CRIT,
            'available_summaries': len(rows), 'expected_summaries': 280,
            'baseline_configuration_budgets': json.loads((HERE / 'baseline-transcription.json').read_text())['historical_configuration_budgets'],
            'cells': [cell_analysis(rows, benchmark, buffer) for benchmark in BENCHMARKS for buffer in (.02, .10)],
            'task8': probe_cost(rows)}
    (HERE / 'analysis.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    (HERE / 'report.md').write_text(report(data))
    print(f"Analyzed {len(rows)}/280 public summaries; missing evidence remains unresolved.")


if __name__ == '__main__':
    main()
