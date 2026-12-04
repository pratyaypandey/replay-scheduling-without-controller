#!/usr/bin/env python3
"""Solve H04's influence share so its per-task replay count equals the specified ramp's.

The count is monotone in the share. Bisection brackets the interval of shares whose
count is exactly 120,000; the frozen share is the shortest decimal inside it. The cap
stays 3/5 unless that count is unreachable, then rises by 1/100 until reachable.
"""
import json
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'schedulers'))
import h04
import lr_schedules

R, B, TARGET = 1200, 200, 120000
EPS = F(1, 10**14)


def budget(lr, share, cap):
    return h04._profile(R, B, lr, share, cap)[2]


def edge(lr, cap, below):
    """Largest share with count < TARGET (below) or smallest with count > TARGET."""
    lo, hi = F(0), cap
    while hi - lo > EPS:
        mid = F(round((lo + hi) / 2 * 10**15), 10**15)
        b = budget(lr, mid, cap)
        if (b < TARGET) if below else (b <= TARGET):
            lo = mid
        else:
            hi = mid
    return lo if below else hi


def shortest_decimal(lo, hi):
    digits = 1
    while True:
        scale = 10**digits
        candidate = F(-(-lo.numerator * scale // lo.denominator) , scale)  # ceil(lo*scale)/scale
        if candidate == lo:
            candidate += F(1, scale)
        if candidate < hi:
            return candidate
        digits += 1


def solve(lr):
    cap = h04.CAP
    while budget(lr, cap - EPS, cap) < TARGET:
        cap += F(1, 100)
    lo, hi = edge(lr, cap, True), edge(lr, cap, False)
    share = shortest_decimal(lo, hi)
    assert budget(lr, share, cap) == TARGET
    return {'influence_share': str(share), 'influence_share_decimal': float(share), 'cap': str(cap),
            'cap_raised': cap != h04.CAP, 'count_interval': [float(lo), float(hi)],
            'default_budget_per_task': budget(lr, h04.SHARE, h04.CAP)}


if __name__ == '__main__':
    out = {lr: solve(lr) for lr in lr_schedules.SCHEDULES}
    for lr, row in out.items():
        print(lr, row)
    (Path(__file__).parent / 'arms.json').write_text(json.dumps({'target_per_task': TARGET, 'schedules': out}, indent=2) + '\n')
