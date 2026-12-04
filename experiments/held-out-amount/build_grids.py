#!/usr/bin/env python3
"""Stage 2 development grids for B (two-timescale ramp) and C (Smart Replay plus).

Set after measuring the withheld-slice signal scale on the c = 1/2 withheld ramp
(mean per-task forgetting 2.5 to 11.9 pp by cell) and before any B or C run.
Intra-task tolerances are quarter-scale: each segment sees about a quarter of a task.
"""
import json
from pathlib import Path

from build_dev import TRANSCRIBED_SMART, grid, tag

HERE = Path(__file__).resolve().parent
FASHION_SMART = {('fashion5', 0.02): [1, 0], ('fashion5', 0.1): [10, 0]}  # validation-selected, analyze_dev.py refs

B = ([('boundary', k, t) for k in ('0.02', '0.05', '0.1') for t in ('1', '3', '5') if (k, t) != ('0.1', '1')] +
     [('intra', k, t) for k in ('0.02', '0.05', '0.1') for t in ('0.25', '0.75', '1.25') if (k, t) != ('0.1', '0.25')])
C = [(k, t) for k in ('-0.5', '-0.2', '0.2', '0.5') for t in ('2', '4')] + [('-1', '3'), ('1', '3'), ('-0.2', '1'), ('0.2', '1')]


def main():
    assert len(B) <= 20 and len(C) <= 20
    smart = {**TRANSCRIBED_SMART, **FASHION_SMART}
    grid('dev_B', 'two_timescale',
         [(f'tts_{v}_k{tag(k)}_t{tag(t)}', {'c0': '1/2', 'k': k, 'tol': t, 'variant': v}) for v, k, t in B])
    grid('dev_C', 'smart_plus', [(f'splus_k{tag(k)}_t{tag(t)}', {'k_rho': k, 'tol': t}) for k, t in C], smart)
    (HERE / 'grids.json').write_text(json.dumps({'B': B, 'C': C, 'smart_base': {f'{b} {f}': v for (b, f), v in smart.items()}}, indent=2) + '\n')
    print(len(B), len(C))


if __name__ == '__main__':
    main()
