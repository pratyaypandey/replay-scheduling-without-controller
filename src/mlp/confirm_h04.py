#!/usr/bin/env python3
"""Confirmation adapter for the frozen evaluator.

Input is one evaluate_v2 configuration with confirmation_arm, R=1200, B=200,
data_root, output and checkpoint_path. Arms are h04, fixed, smart, constant,
linear, linear_matched, union, h04_matched and constant_ramp. Optional keys:
lr_schedule (src/schedulers/lr_schedules.py name, default cosine, applied to every
task including task zero) and, for h04 and h04_matched, influence_share and cap
(default 1/5 and 3/5). h04_matched must reach the specified ramp's count exactly;
constant_ramp is the constant ratio 1/2 at that same count. ramp_center takes center c and
replays clip(c + 0.6 (r/(R-1) - 1/2), 0, 1); c = 1/2 is linear. Fixed and smart take their selected values
in parameter. Each process runs one arm and uses fresh output/checkpoint paths.

Union shuffles a full cycle of old/new source labels with seed*100+10*domain+6.
The existing T1 streams supply the corresponding old and new examples in their
own shuffled cycles. Each union cycle contains every eligible example once.
"""
import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'schedulers'))
import h04
import lr_schedules
import ramp

ARMS = {'h04', 'fixed', 'smart', 'constant', 'linear', 'linear_matched', 'union', 'h04_matched', 'constant_ramp', 'ramp_center'}
RAMP_BUDGET = 120000  # specified 0.2-to-0.8 ramp: B * R / 2 replayed examples per task with old memory


def schedule(n_old, R, B, train_examples, buffer_fraction):
    """Candidate interface loaded by evaluate_v2 in the same process."""
    cfg = json.loads(os.environ['REPLAY_CONFIRMATION'])
    arm = cfg['confirmation_arm']
    if arm in ('h04', 'h04_matched'):
        answer = h04.schedule(n_old, R, B, train_examples, buffer_fraction, cfg.get('lr_schedule', 'cosine'),
                              Fraction(cfg.get('influence_share', '1/5')), Fraction(cfg.get('cap', '3/5')))
        assert arm == 'h04' or n_old == 0 or answer['budget'] == RAMP_BUDGET
        return answer
    if arm == 'ramp_center':
        center = Fraction(cfg['center'])
        clip = lambda v: min(Fraction(1), max(Fraction(0), v))
        counts = ramp._cumulative_counts([B * clip(center + Fraction(3, 5) * (Fraction(r, R - 1) - Fraction(1, 2))) for r in range(R)])
        return {'counts': counts, 'budget': sum(counts), 'metadata': {'definition': 'clip(c + 0.6(r/(R-1) - 1/2), 0, 1)', 'center': str(center)}}
    if arm == 'constant_ramp':
        counts = ramp._cumulative_counts([Fraction(RAMP_BUDGET, R)] * R)
        assert sum(counts) == RAMP_BUDGET
        return {'counts': counts, 'budget': RAMP_BUDGET, 'metadata': {'definition': 'constant 1/2, specified-ramp count'}}
    ratios, _, budget = h04._profile(R, B)
    if arm == 'constant':
        desired = [Fraction(budget, R)] * R
    elif arm in ('linear', 'linear_matched'):
        linear = [Fraction(1, 5) + Fraction(3 * r, 5 * (R - 1)) for r in range(R)]
        scale = 1 if arm == 'linear' else 2 * sum(ratios, Fraction()) / R
        desired = [B * ratio * scale for ratio in linear]
    elif arm == 'union':
        import numpy as np
        import evaluate_v2 as evaluator
        ds = evaluator.DATASETS[(cfg['benchmark'], cfg['seed'], cfg['phase'])][0]
        old_size = sum(int(len(m) * buffer_fraction) for m in ds['memory'][:n_old])
        new_size = len(ds['tr'][n_old])
        labels = np.concatenate([np.ones(old_size, dtype=int), np.zeros(new_size, dtype=int)])
        stream = evaluator.f.Stream(labels, cfg['seed'] * 100 + 10 * n_old + 6)
        counts = [int(stream.take(B).sum()) for _ in range(R)]
        return {'counts': counts, 'budget': sum(counts), 'metadata': {
            'definition': 'shuffled union source-label cycles with existing T1 ordered streams',
            'old_memory_size': old_size, 'new_training_size': new_size,
            'probability_old': old_size / (old_size + new_size), 'count_seed': cfg['seed'] * 100 + 10 * n_old + 6}}
    else:
        raise ValueError(f'unsupported candidate arm: {arm}')
    counts = ramp._cumulative_counts(desired)
    if arm in ('constant', 'linear_matched'):
        assert sum(counts) == budget
    assert all(0 <= count <= B for count in counts)
    return {'counts': counts, 'budget': sum(counts), 'metadata': {
        'definition': arm, 'h04_budget': budget,
        'h04_unrounded_mean': str(sum(ratios, Fraction()) / R)}}


def main(config_path):
    cfg = json.loads(Path(config_path).read_text())
    if not isinstance(cfg, dict):
        raise TypeError('expected one run configuration object')
    arm = cfg['confirmation_arm']
    if arm not in ARMS or cfg['R'] != 1200 or cfg['B'] != 200:
        raise ValueError('invalid confirmation arm or fixed R/B')
    if arm in ('fixed', 'smart') and cfg.get('parameter') is None:
        raise ValueError('selected baseline parameter is required')
    os.environ['REPLAY_DATA_ROOT'] = str(Path(cfg['data_root']).resolve())
    os.environ['REPLAY_CONFIRMATION'] = json.dumps(cfg)
    import evaluate_v2 as evaluator
    lr_name = cfg.get('lr_schedule', 'cosine')
    if lr_name != 'cosine':
        lr = lr_schedules.SCHEDULES[lr_name]
        evaluator.f.lr = lambda r: lr(r, evaluator.R)
    original_dataset = evaluator.dataset
    def dataset_with_fashion(benchmark, seed, phase):
        if benchmark == 'fashion5':
            import fashion_split
            return fashion_split.dataset(seed, evaluator.RAW)
        return original_dataset(benchmark, seed, phase)
    evaluator.dataset = dataset_with_fashion
    run_cfg = dict(cfg)
    run_cfg['arm'] = arm if arm in ('fixed', 'smart') else 'candidate'
    if run_cfg['arm'] == 'candidate':
        run_cfg['candidate_path'] = str(Path(__file__).resolve())

    gradient = evaluator.f.loss_grad
    timing = {}
    def timed_gradient(model, params, x, y, ids, counts, category):
        start = time.process_time()
        try:
            return gradient(model, params, x, y, ids, counts, category)
        finally:
            record = timing.setdefault(category, {'calls': 0, 'examples': 0, 'cpu_seconds': 0.0})
            record['calls'] += 1
            record['examples'] += len(ids)
            record['cpu_seconds'] += time.process_time() - start
    evaluator.f.loss_grad = timed_gradient
    original_dump = evaluator.dump
    def dump_with_timing(path, result):
        sources = [Path(__file__).resolve(), ROOT / 'schedulers' / 'h04.py', ROOT / 'schedulers' / 'lr_schedules.py']
        if cfg['benchmark'] == 'fashion5':
            sources.append(ROOT / 'mlp' / 'fashion_split.py')
        result['confirmation_source_sha256'] = {str(p): evaluator.sha(p) for p in sources}
        result['gradient_call_timing'] = timing
        result['gradient_timing_note'] = 'Process CPU time includes gradient function and counter overhead; excludes norm/cosine and controller CPU times recorded per stage.'
        original_dump(path, result)
    evaluator.dump = dump_with_timing
    evaluator.run(run_cfg)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: confirm_h04.py CONFIG.json')
    main(sys.argv[1])
