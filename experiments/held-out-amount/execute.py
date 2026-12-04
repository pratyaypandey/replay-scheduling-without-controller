#!/usr/bin/env python3
"""Run schedule-and-amount configurations and publish validated compact summaries.

usage: execute.py QUEUE_KEY WORKERS (queue.json value: a config path or a list)
"""
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PYTHON = 'python3'
SUMMARIES = HERE / 'summaries'
_spec = importlib.util.spec_from_file_location('confirm_execute', ROOT / 'experiments/confirm-h04/execute.py')
confirm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(confirm)


def summarize_held_out(cfg, raw, config_path):
    n = 10 if cfg['benchmark'] == 'hetero10' else 5
    assert raw['status'] == 'PASS' and raw['errors'] == 0 and raw['config'] == cfg
    counts = raw['logical_counts']
    for kind in ('forward', 'backward'):
        assert counts[f'training_{kind}_examples'] == n * 1200 * 200
    matrix = raw['endpoint_accuracies']
    assert len(matrix) == n and all(len(row) == n for row in matrix)
    final = sum(matrix[-1]) / n
    stage = sum(sum(row[:i + 1]) / (i + 1) for i, row in enumerate(matrix)) / n
    assert abs(final - raw['final_average_accuracy']) < 1e-10 and abs(stage - raw['stage_average_accuracy']) < 1e-10
    assert len(raw['audits']) == n and all(a['all_batch_hashes_reconstructed'] and a['batch_hashes_checked'] == 1200 for a in raw['audits'])
    trace = raw['held_out_trace']
    assert len(trace) == n - 1
    if cfg['method'] in ('withheld_ramp', 'two_timescale', 'smart_plus'):
        assert all(t['withheld_never_replayed'] is True for t in trace)
    return {'config_path': str(config_path.relative_to(ROOT)), 'config_sha256': confirm.sha(config_path),
            'output_sha256': confirm.sha(Path(cfg['output'])), 'seed': cfg['seed'], 'benchmark': cfg['benchmark'],
            'buffer': cfg['buffer'], 'phase': cfg['phase'], 'arm': cfg['method'], 'final_average_accuracy': final,
            'stage_average_accuracy': stage, 'replay_total': sum(a['old_total'] for a in raw['audits']),
            'schedules': raw['schedules'], 'held_out_trace': trace, 'runner_sha256': raw['runner_sha256'],
            'source_sha256': raw['source_sha256'], 'audit_verdict': 'PASS', 'logical_counts': counts,
            'wall_seconds': raw['wall_seconds'], 'cpu_seconds': raw['cpu_seconds']}


def run(config):
    config_path = (ROOT / config).resolve()
    cfg = json.loads(config_path.read_text())
    output = Path(cfg['output'])
    summary = SUMMARIES / (config_path.stem + '.json')
    if summary.exists():
        prior = json.loads(summary.read_text())
        assert prior['config_sha256'] == confirm.sha(config_path) and prior['output_sha256'] == confirm.sha(output)
        return f'{config_path.stem}: existing summary verified'
    if not output.exists():
        log = output.with_suffix('.log')
        if config_path.stem in os.environ.get('INFRA_RETRY', '').split(','):
            # Infrastructure retry: the failed attempt left only its log, which is kept.
            assert log.exists() and 'BadZipFile' in log.read_text()
            log = output.with_suffix('.retry1.log')
        for artifact in (Path(cfg['checkpoint_path']), output.with_suffix('.partial.json'), log):
            if artifact.exists():
                raise RuntimeError(f'prior artifact {artifact} exists for {config}; inspect, do not rerun')
        output.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x') as stream:
            runner = 'src/mlp/held_out_amount.py' if 'method' in cfg else 'src/mlp/confirm_h04.py'
            result = subprocess.run([PYTHON, '-B', runner, str(config_path)], cwd=ROOT,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{config} returned {result.returncode}; log {log}')
    raw = json.loads(output.read_text())
    data = summarize_held_out(cfg, raw, config_path) if 'method' in cfg else confirm.summarize(cfg, raw, config_path)
    data.update({k: cfg[k] for k in ('arm_label', 'center', 'lr_schedule', 'method_parameters', 'stage', 'parameter', 'phase') if k in cfg})
    data['schedule_metadata'] = [stage.get('schedule_metadata') for stage in raw['stages'][1:]]
    SUMMARIES.mkdir(exist_ok=True)
    with summary.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return (f'{config_path.stem}: PASS final={data["final_average_accuracy"]:.6f} '
            f'stage={data["stage_average_accuracy"]:.6f} replay={data["replay_total"]} wall={data["wall_seconds"]:.1f}')


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    queue = json.loads((HERE / 'queue.json').read_text())
    which, workers = sys.argv[1], int(sys.argv[2])
    configs = queue[which] if isinstance(queue[which], list) else [queue[which]]
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run, c): c for c in configs}
        for future in concurrent.futures.as_completed(futures):
            try:
                print(future.result(), flush=True)
            except Exception as error:
                failures += 1
                print(f'FAIL {futures[future]}: {error}', flush=True)
    print(f'done {len(configs) - failures}/{len(configs)}', flush=True)
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
