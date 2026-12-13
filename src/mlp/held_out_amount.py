#!/usr/bin/env python3
"""Held-out-slice replay-amount runner over the MLP training path (t1_runner.py, t5_runner.py).

Each old task's buffer (its first int(len*b) memory entries) splits into five parts
with numpy.array_split. During task d, part d mod 5 of every old buffer is withheld
from replay and Smart probes. Its accuracy at the start of the task minus the end,
in percentage points, averaged over old tasks, is the signal.

Methods (config key `method`, parameters in `method_parameters`):
  ramp            ramp center c0 on the full buffer; no signal (runner self-check)
  data_share      center clip(d/(d+1), 1/5, 4/5) on the full buffer; no signal
  withheld_ramp   center c0 with the slice withheld; signal recorded, not used
  two_timescale   center c, slice withheld; after task d, c <- clip(c + k(signal - tol), 1/5, 4/5).
                  variant `intra` also measures at r = 300, 600, 900 and applies the
                  same update with the forgetting since the previous measurement
  smart_plus      Smart Replay (gamma, drho0) on the reduced buffer; after task d,
                  drho <- clip(drho + k_rho(signal - tol), 0, 6)
The ramp ratio at update r is clip(c + 0.6(r/1199 - 1/2), 0, 1), counts by
cumulative half-up. Training, sampling streams, optimizer and scoring are unchanged:
the reduced buffer is passed as a memory view whose int(len*b) prefix is exactly the
kept examples, so the t1_runner/t5_runner streams, probes and audits all read the reduced pool.
"""
import copy
import json
import os
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
R, B, PARTS = 1200, 200, 5
SEGMENTS = (300, 600, 900)
METHODS = {'ramp', 'data_share', 'withheld_ramp', 'two_timescale', 'smart_plus'}
WITHHOLDS = {'withheld_ramp', 'two_timescale', 'smart_plus'}


def clip(value, lo, hi):
    return min(hi, max(lo, value))


def buffer(m, b):
    return m[:int(len(m) * b)]


def split(m, b, part):
    """(kept, withheld) for one old task's buffer."""
    parts = np.array_split(buffer(m, b), PARTS)
    return np.concatenate([p for j, p in enumerate(parts) if j != part]), parts[part]


def view(m, b, part):
    """Memory array whose int(len*b) prefix is the kept buffer. Entries past it are never read."""
    kept, _ = split(m, b, part)
    n = len(kept)
    length = next(L for L in range(n, len(m) + 1) if int(L * b) == n)
    filler = m[int(len(m) * b):][:length - n]
    out = np.concatenate([kept, filler])
    assert len(out) == length and np.array_equal(buffer(out, b), kept)
    return out


def ramp_desired(c, r):
    return B * clip(c + Fraction(3, 5) * (Fraction(r, R - 1) - Fraction(1, 2)), Fraction(0), Fraction(1))


def main(config_path):
    cfg = json.loads(Path(config_path).read_text())
    method, p = cfg['method'], cfg['method_parameters']
    assert method in METHODS and cfg['R'] == R and cfg['B'] == B
    os.environ['REPLAY_DATA_ROOT'] = str(Path(cfg['data_root']).resolve())
    sys.path.insert(0, str(ROOT / 'mlp'))
    import evaluate_v2 as ev
    f, t1, t5 = ev.f, ev.t1, ev.t5

    seed, benchmark, phase, b = cfg['seed'], cfg['benchmark'], cfg['phase'], cfg['buffer']
    output = Path(cfg['output'])
    assert output.is_relative_to(ev.RAW) and not output.exists() and b in (.02, .1)
    ev.setup(seed)
    if benchmark == 'fashion5':
        import fashion_split
        ds, inputs = fashion_split.dataset(seed, ev.RAW)
    else:
        ds, inputs = ev.dataset(benchmark, seed, phase)
    ck, ckpath, created = ev.init(benchmark, seed, phase, ds, cfg['checkpoint_path'])
    model = f.make_model(seed)
    model.load_state_dict(ck['model'])
    opt = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9, weight_decay=.0005)
    opt.load_state_dict(copy.deepcopy(ck['optimizer']))
    counts = copy.deepcopy(ck['counts'])
    stages, audits, schedules, trace = [ck['stage']], [ck['audit']], [], []
    memory = list(ds['memory'])
    n = len(ds['tr'])

    def slice_accuracy(ids):
        with torch.no_grad():
            correct = int((model(ds['x'][ids]).argmax(1) == ds['y'][ids]).sum())
        f.count(counts, 'slice_evaluation', 'forward', len(ids))
        return Fraction(100 * correct, len(ids))

    def forgetting(before, after):
        return sum((x - y for x, y in zip(before, after)), Fraction(0)) / len(before)

    c = Fraction(p.get('c0', '1/2'))
    drho = float(p['drho0']) if method == 'smart_plus' else None
    k = Fraction(p.get('k', '0'))
    tol = Fraction(p.get('tol', '0'))
    intra = p.get('variant', 'boundary') == 'intra'
    assert not intra or method == 'two_timescale'
    start, cpu = time.time(), time.process_time()
    try:
        for d in range(1, n):
            part = d % PARTS
            record = {'domain': d}
            if method in WITHHOLDS:
                pairs = [split(m, b, part) for m in memory[:d]]
                slices = [w for _, w in pairs]
                ds_d = dict(ds, memory=[view(m, b, part) for m in memory[:d]] + memory[d:])
                begin = [slice_accuracy(ids) for ids in slices]
                record.update(withheld_part=part, slice_sizes=[len(s) for s in slices],
                              kept_sizes=[len(kept) for kept, _ in pairs],
                              slice_accuracy_start=[str(x) for x in begin])
            else:
                ds_d, slices = ds, None
            if method == 'smart_plus':
                record['drho'] = drho
                stage = t5.domain(model, opt, ds_d, seed, d, b, 'smart', (p['gamma'], drho), phase, counts)
                vec = [s['memory_count'] for s in stage['steps']]
                if benchmark != 'hetero10':
                    stage['stream_audit']['per_source_note'] = ('T5 per_source labels assume 6000 examples/task; '
                                                                'T1 combined ordered-stream audit below is valid.')
                stages.append(stage)
            else:
                if method == 'data_share':
                    c = clip(Fraction(d, d + 1), Fraction(1, 5), Fraction(4, 5))
                vec, centers, segments = [], [], []

                def generate():
                    nonlocal c
                    total, previous, last = Fraction(0), 0, begin if slices else None
                    for r in range(R):
                        if intra and r in SEGMENTS:
                            now = [slice_accuracy(ids) for ids in slices]
                            seg = forgetting(last, now)
                            c = clip(c + k * (seg - tol), Fraction(1, 5), Fraction(4, 5))
                            segments.append({'r': r, 'forgetting': str(seg), 'center_after': str(c)})
                            last = now
                        total += ramp_desired(c, r)
                        current = (2 * total.numerator + total.denominator) // (2 * total.denominator)
                        vec.append(current - previous)
                        centers.append(c)
                        previous = current
                        yield vec[-1]
                    record['last_segment_start'] = [str(x) for x in last] if intra else None

                record['center_start'] = str(c)
                stage = {'domain': d, 'steps': []}
                stages.append(stage)
                t1.train_domain(model, opt, ds_d, seed, d, b, {'counts': generate()}, counts, stage)
                if phase == 'calibration':
                    stage['official_endpoint_accuracies'] = stage['endpoint_accuracies']
                    stage['endpoint_accuracies'] = f.score(model, ds, 'calibration', counts)
                record.update(center_end=str(centers[-1]), segments=segments)
                stage['schedule_metadata'] = {'method': method, 'centers_distinct': sorted({str(x) for x in centers})}
            assert len(vec) == R and all(type(x) is int and 0 <= x <= B for x in vec)
            if slices is not None:
                _, stream = t1.streams(ds_d, seed, d, b)
                replayed = stream.take(sum(vec))
                assert not np.isin(replayed, np.concatenate(slices)).any(), 'withheld example replayed'
                end = [slice_accuracy(ids) for ids in slices]
                reference = [Fraction(x) for x in record['last_segment_start']] if intra else begin
                signal = forgetting(reference, end)
                record.update(slice_accuracy_end=[str(x) for x in end], signal=str(forgetting(begin, end)),
                              update_signal=str(signal), withheld_never_replayed=True)
                if method == 'two_timescale':
                    c = clip(c + k * (signal - tol), Fraction(1, 5), Fraction(4, 5))
                    record['center_next'] = str(c)
                elif method == 'smart_plus':
                    drho = float(clip(drho + float(p['k_rho']) * (float(signal) - float(tol)), 0.0, 6.0))
                    record['drho_next'] = drho
            audits.append(t1.audit_stage(stage, ds_d, seed, b, vec))
            schedules.append({'domain': d, 'counts_sha256': t1.ahash(vec), 'old_total': sum(vec), 'new_total': R * B - sum(vec)})
            trace.append(record)
        acc = np.array([s['endpoint_accuracies'] for s in stages])
        assert acc.shape == (n, n)
        assert counts['training_forward_examples'] == n * R * B == counts['training_backward_examples']
        raw = {'status': 'PASS', 'config': cfg, 'runner_sha256': ev.sha(__file__),
               'source_sha256': {str(q): ev.sha(q) for q in (ROOT / 'mlp/t1_runner.py', ROOT / 'mlp/f4_base.py',
                                                         ROOT / 'mlp/t5_runner.py', ROOT / 'mlp/evaluate_v2.py')},
               'inputs': inputs, 'checkpoint': str(ckpath), 'checkpoint_sha256': ev.sha(ckpath),
               'checkpoint_created_here': created, 'logical_counts': counts,
               'wall_seconds': time.time() - start, 'cpu_seconds': time.process_time() - cpu,
               'final_average_accuracy': float(acc[-1].mean()),
               'stage_average_accuracy': float(np.mean([acc[d, :d + 1].mean() for d in range(n)])),
               'endpoint_accuracies': acc.tolist(), 'schedules': schedules, 'audits': audits,
               'held_out_trace': trace, 'stages': stages, 'errors': 0}
        ev.dump(output, raw)
        print('PASS', output, 'accuracy', raw['final_average_accuracy'], flush=True)
    except BaseException:
        ev.dump(output.with_suffix('.partial.json'), {'status': 'FAIL', 'config': cfg, 'traceback': traceback.format_exc(),
                                                      'counts': counts, 'held_out_trace': trace})
        raise


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: held_out_amount.py CONFIG.json')
    main(sys.argv[1])
