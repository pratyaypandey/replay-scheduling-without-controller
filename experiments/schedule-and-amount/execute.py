#!/usr/bin/env python3
"""Run schedule-and-amount configurations and publish validated compact summaries.

usage: execute.py reproduce|first|LR_NAME|sensitivity WORKERS
"""
import concurrent.futures
import importlib.util
import json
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
        for artifact in (Path(cfg['checkpoint_path']), output.with_suffix('.partial.json'), log):
            if artifact.exists():
                raise RuntimeError(f'prior artifact {artifact} exists for {config}; inspect, do not rerun')
        output.parent.mkdir(parents=True, exist_ok=True)
        with log.open('x') as stream:
            result = subprocess.run([PYTHON, '-B', 'src/mlp/confirm_h04.py', str(config_path)], cwd=ROOT,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'{config} returned {result.returncode}; log {log}')
    raw = json.loads(output.read_text())
    data = confirm.summarize(cfg, raw, config_path)
    data.update(lr_schedule=cfg['lr_schedule'], arm_label=cfg['arm_label'],
                influence_share=cfg.get('influence_share', '1/5'), cap=cfg.get('cap', '3/5'))
    etas = [[step['eta'] for step in stage['steps']] for stage in raw['stages']]
    assert all(e == etas[0] for e in etas), 'learning-rate schedule differs across tasks'
    data['eta_first_mid_last'] = [etas[0][0], etas[0][600], etas[0][-1]]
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
    if which in ('reproduce', 'first'):
        configs = [queue[which]]
    elif which == 'sensitivity':
        configs = queue['sensitivity']
    else:
        configs = queue['main'][which]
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
