#!/usr/bin/env python3
"""Pre-training unit check: every configured run's replay count equals its target exactly.

Also checks that the cosine LR schedule is the harness's term for term and that the
parametrized H04 at default share and cap equals the committed H04 of 577ef7e.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'schedulers'), str(ROOT / 'harness')]
import confirm_h04
import f4_base
import h04
import lr_schedules

R, B, TASKS = 1200, 200, 5


def load_old_h04():
    tmp = Path(tempfile.mkdtemp())
    for name in ('h04.py', 'ramp.py'):
        (tmp / name).write_text(subprocess.check_output(['git', 'show', f'577ef7e:schedulers/{name}'], cwd=ROOT, text=True))
    spec = importlib.util.spec_from_file_location('old_h04', tmp / 'h04.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counts_for(cfg):
    os.environ['REPLAY_CONFIRMATION'] = json.dumps(cfg)
    per_task = []
    for n_old in range(TASKS):
        answer = confirm_h04.schedule(n_old, R, B, 11488, cfg['buffer'])
        counts = answer['counts']
        assert len(counts) == R and all(type(c) is int and 0 <= c <= B for c in counts)
        assert sum(counts) == answer['budget']
        if n_old == 0:
            assert sum(counts) == 0 or cfg['confirmation_arm'] in ('linear', 'constant_ramp')
        per_task.append(tuple(counts))
    return per_task


def main():
    f4_base.R = R
    assert all(lr_schedules.cosine(r, R) == f4_base.lr(r) for r in range(R)), 'cosine differs from harness'
    assert h04._profile(R, B) == load_old_h04()._profile(R, B), 'default H04 differs from 577ef7e'
    arms = json.loads((HERE / 'arms.json').read_text())['schedules']
    queue = json.loads((HERE / 'queue.json').read_text())
    paths = [queue['reproduce']] + [p for runs in queue['main'].values() for p in runs] + queue['sensitivity']
    fixed_shapes = {}
    report = {}
    for path in paths:
        cfg = json.loads((ROOT / path).read_text())
        label, lr = cfg['arm_label'], cfg['lr_schedule']
        tasks = counts_for(cfg)
        replay = [sum(c) for c in tasks[1:]]  # task zero trains without replay in every arm
        total = sum(replay)
        if label in ('h04_matched', 'linear', 'constant_ramp'):
            target = 4 * 120000
        elif label == 'h04':
            target = 4 * arms[lr]['default_budget_per_task']
        else:  # sensitivity: share or cap changed, count reported, not matched
            share, cap = F(cfg.get('influence_share', '1/5')), F(cfg.get('cap', '3/5'))
            target = 4 * h04._profile(R, B, lr, share, cap)[2]
        assert total == target, (path, total, target)
        assert len(set(replay)) == 1
        if label in ('linear', 'constant_ramp'):
            assert fixed_shapes.setdefault(label, tasks[1]) == tasks[1], f'{label} varies across schedules'
        report[f'{lr} {label}'] = total
    for key, total in sorted(report.items()):
        print(f'{key:<34}{total:>8}')
    print(f'PASS {len(paths)} configs')


if __name__ == '__main__':
    main()
