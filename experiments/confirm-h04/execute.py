#!/usr/bin/env python3
"""Run immutable confirmation configurations and publish validated compact summaries."""
import concurrent.futures
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = 'python3'
SUMMARIES = ROOT / 'experiments/confirm-h04/summaries'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(cfg, raw, config_path):
    n = 10 if cfg['benchmark'] == 'hetero10' else 5
    assert raw['status'] == 'PASS' and raw['errors'] == 0
    expected = dict(cfg)
    expected['arm'] = cfg['confirmation_arm'] if cfg['confirmation_arm'] in ('fixed', 'smart') else 'candidate'
    if expected['arm'] == 'candidate':
        expected['candidate_path'] = str(ROOT / 'src/mlp/confirm_h04.py')
    assert raw['config'] == expected
    counts = raw['logical_counts']
    for kind in ('forward', 'backward'):
        assert counts[f'training_{kind}_examples'] == n * 1200 * 200
    matrix = raw['endpoint_accuracies']
    assert len(matrix) == n and all(len(row) == n for row in matrix)
    final = sum(matrix[-1]) / n
    stage = sum(sum(row[:i+1]) / (i+1) for i, row in enumerate(matrix)) / n
    assert math.isclose(final, raw['final_average_accuracy'], abs_tol=1e-10)
    assert math.isclose(stage, raw['stage_average_accuracy'], abs_tol=1e-10)
    assert len(raw['audits']) == n
    for audit in raw['audits']:
        assert audit['all_batch_hashes_reconstructed'] is True
        assert audit['matches_constant_same_exposure_ordered_streams'] is True
        assert audit['batch_hashes_checked'] == 1200
    for item in raw['stages'][1:]:
        if 'stream_audit' in item:
            audit = item['stream_audit']
            assert audit['all_batch_hashes_reconstructed'] is True
            assert audit['constant_same_total_ordered_streams_match'] is True
    probes = counts.get('controller_boundary_probe_forward_calls', 0)
    examples = counts.get('controller_boundary_probe_forward_examples', 0)
    assert counts.get('controller_boundary_probe_backward_calls', 0) == probes
    assert counts.get('controller_boundary_probe_backward_examples', 0) == examples
    per_stage = []
    for item in raw['stages'][1:]:
        boundary = [s for s in item['steps'] if s['memory_count'] in (0, 200)] if cfg['confirmation_arm'] == 'smart' else []
        per_stage.append({'domain': item['domain'], 'controller_cpu_seconds': item.get('controller_cpu_seconds', 0), 'statistics_cpu_seconds': item.get('statistics_cpu_seconds', 0), 'controller_calls': len(item.get('smart_controls', [])), 'probe_calls': len(boundary), 'probe_examples': len(boundary) * 40})
    assert sum(x['probe_calls'] for x in per_stage) == probes
    assert sum(x['probe_examples'] for x in per_stage) == examples
    intervals = (n-1) * 1200 / 50
    return {'config_path': str(config_path.relative_to(ROOT)), 'config_sha256': sha(config_path), 'output_sha256': sha(Path(cfg['output'])), 'seed': cfg['seed'], 'benchmark': cfg['benchmark'], 'buffer': cfg['buffer'], 'arm': cfg['confirmation_arm'], 'parameter': cfg.get('parameter'), 'final_average_accuracy': final, 'stage_average_accuracy': stage, 'replay_total': sum(a['old_total'] for a in raw['audits']), 'schedules': raw['schedules'], 'source_sha256': raw['source_sha256'], 'confirmation_source_sha256': raw['confirmation_source_sha256'], 'wrapper_sha256': raw['wrapper_sha256'], 'candidate_sha256': raw['candidate_sha256'], 'inputs': raw['inputs'], 'checkpoint_sha256': raw['checkpoint_sha256'], 'audits': raw['audits'], 'audit_verdict': 'PASS', 'logical_counts': counts, 'gradient_call_timing': raw['gradient_call_timing'], 'gradient_timing_note': raw['gradient_timing_note'], 'per_stage_controller_statistics': per_stage, 'probe_calls_per_50_updates': probes / intervals, 'probe_examples_per_50_updates': examples / intervals, 'wall_seconds': raw['wall_seconds'], 'cpu_seconds': raw['cpu_seconds'], 'checkpoint_wall_seconds': raw['checkpoint_wall_seconds'], 'checkpoint_cpu_seconds': raw['checkpoint_cpu_seconds']}


def run(config):
    config_path = (ROOT / config).resolve()
    cfg = json.loads(config_path.read_text())
    output = Path(cfg['output'])
    summary = SUMMARIES / (config_path.stem + '.json')
    if summary.exists():
        prior = json.loads(summary.read_text())
        assert prior['config_sha256'] == sha(config_path) and output.exists() and prior['output_sha256'] == sha(output)
        return f'{config_path.stem}: existing summary verified'
    if not output.exists():
        checkpoint = Path(cfg['checkpoint_path'])
        partial = output.with_suffix('.partial.json')
        log = output.with_suffix('.log')
        if checkpoint.exists() or partial.exists() or log.exists():
            raise RuntimeError(f'partial or prior artifacts exist for {config}; do not rerun')
        output.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x') as stream:
            result = subprocess.run([PYTHON, '-B', 'src/mlp/confirm_h04.py', str(config_path)], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{config} returned {result.returncode}; log {log}\n{log.read_text()}')
    raw = json.loads(output.read_text())
    data = summarize(cfg, raw, config_path)
    SUMMARIES.mkdir(parents=True, exist_ok=True)
    with summary.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return f'{config_path.stem}: PASS final={data["final_average_accuracy"]:.6f} stage={data["stage_average_accuracy"]:.6f}'


def main():
    if len(sys.argv) != 3 or sys.argv[2] not in ('first', 'ready'):
        raise SystemExit('usage: execute.py QUEUE.json first|ready')
    queue = json.loads(Path(sys.argv[1]).read_text())
    configs = [queue['first']] if sys.argv[2] == 'first' else queue['ready']
    assert len(configs) == len(set(configs))
    workers = queue.get('max_workers', 2) if sys.argv[2] == 'ready' else 1
    if workers not in (1, 2):
        raise ValueError('max_workers must be 1 or 2')
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for outcome in executor.map(run, configs):
            print(outcome, flush=True)


if __name__ == '__main__':
    main()
