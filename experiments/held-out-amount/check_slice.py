#!/usr/bin/env python3
"""Unit test A: during task d no example of the withheld part d mod 5 enters a replay batch or a Smart probe.

Uses the real datasets and the runner's buffer view, then reconstructs the T1 replay
stream and the T5 Smart sources and probe pool from that view for the maximum possible
replay (every slot of every update). A negative control shows the full buffer does hit
the slice, so the check can fail.
"""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
os.environ['REPLAY_DATA_ROOT'] = str(ROOT)
sys.path.insert(0, str(ROOT / 'harness'))
import evaluate_v2 as ev
import held_out_amount as h

SEED = 2896159176
MAX = h.R * h.B


def main():
    ev.setup(SEED)
    checked = 0
    for benchmark in ('rot5', 'perm5', 'hetero10', 'fashion5'):
        if benchmark == 'fashion5':
            import fashion_split
            ds, _ = fashion_split.dataset(SEED, ev.RAW)
        else:
            ds, _ = ev.dataset(benchmark, SEED, 'evaluation')
        memory = list(ds['memory'])
        for b in (.02, .1):
            for d in range(1, len(ds['tr'])):
                part = d % h.PARTS
                ds_d = dict(ds, memory=[h.view(m, b, part) for m in memory[:d]] + memory[d:])
                withheld = []
                for i in range(d):
                    full = h.buffer(memory[i], b)
                    parts = np.array_split(full, h.PARTS)
                    kept, w = h.split(memory[i], b, part)
                    assert np.array_equal(w, parts[part]) and max(map(len, parts)) - min(map(len, parts)) <= 1
                    assert np.array_equal(np.sort(np.concatenate([kept, w])), np.sort(full)) and not np.intersect1d(kept, w).size
                    assert np.array_equal(h.buffer(ds_d['memory'][i], b), kept)
                    withheld.append(w)
                withheld = np.concatenate(withheld)
                _, stream = ev.t1.streams(ds_d, SEED, d, b)
                assert not np.isin(stream.take(MAX), withheld).any(), (benchmark, b, d, 't1 replay')
                sources = ev.t5.Sources(ds_d, SEED, d, b)
                mids, _ = sources.take(h.B)
                for _ in range(h.R - 1):
                    more, _ = sources.take(h.B)
                    assert not np.isin(more, withheld).any()
                assert not np.isin(mids, withheld).any(), (benchmark, b, d, 't5 replay')
                probe_pool = np.concatenate([m[:int(len(m) * b)] for m in ds_d['memory'][:d]])
                assert not np.isin(probe_pool, withheld).any(), (benchmark, b, d, 'smart probe pool')
                _, control = ev.t1.streams(ds, SEED, d, b)
                assert np.isin(control.take(MAX), withheld).any(), 'negative control: full buffer must hit the slice'
                checked += 1
        print(benchmark, 'ok')
    print(f'PASS {checked} (benchmark, buffer, task) cases')


if __name__ == '__main__':
    main()
