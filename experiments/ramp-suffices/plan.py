#!/usr/bin/env python3
"""Order every run by the amended priority, assign packs to the two Modal workspaces, and
simulate wall-clock with 2 GPUs per workspace.

Priority: wave-1 rerun, A, B, K, C, D, H, L (tier 1); then E, F, G, I, J (tier 2, skipped if
/vol/STOP exists when they would start). Wave 1, K and L share one workspace because K and L read
wave-1 and selection outputs from that workspace's volume at run time.
Durations (minutes, A100 fp32, measured in the pilots, plus 1.5 min container start):
Tiny 0.106 s/update solo; CIFAR 0.05 s/update per run with 4 packed; Rotated-MNIST pack 2 min.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build as b  # noqa: E402

PACK_CIFAR = 4
ORDER1 = ['W1', 'A', 'B', 'K', 'C', 'D', 'H', 'L']
ORDER2 = ['E', 'F', 'G', 'I', 'J']
PINNED = {'W1', 'K', 'L'}
GPU_PRICE = 2.10 / 60   # A100-40GB dollars per GPU-minute


def updates(r):
    n = {'cifar100': 50000 // r['tasks'], 'cifar10': 10000, 'tiny': 10000, 'rmnist': 12000}[r['benchmark']]
    return sum(round(20 * n / 200 * (1 + r['theta'] * t)) for t in range(r['tasks']))


def minutes(pack):
    r = pack[0]
    if r['benchmark'] == 'tiny':
        return 1.5 + updates(r) * .106 / 60
    if r['benchmark'] == 'rmnist':
        return 2.
    return 1.5 + max(updates(x) for x in pack) * .05 / 60 + .05 * pack[0]['tasks']


def runs_by_item():
    w = b.items()
    runs = {}
    for r in w['wave1'] + w['wave2']:
        runs.setdefault(r['item'], []).append(r)
    src = 'cifar100-t5-lim-th0-smart-s%d-p1' % b.SEEDS[0]
    runs['K'] = [dict(b.cfg('K', 'cifar100', s, 'frozen_s0', dict(kind='frozen_from', source=src))) for s in b.SEEDS[1:]]
    sel = [r['run_id'] for r in runs['L']]
    runs['L'] = runs['L'] + [b.cfg('L', 'cifar100', s, 'smart_tuned', dict(kind='smart_selected', selection_runs=sel, base=b.SMART))
                             for s in b.SEEDS]
    return runs


def packs_for(item, rs):
    tiny = sorted([r for r in rs if r['benchmark'] == 'tiny'], key=lambda r: -r['theta'])
    out = [[r] for r in tiny]
    for bench, k in (('cifar100', PACK_CIFAR), ('cifar10', PACK_CIFAR), ('rmnist', 9)):
        x = [r for r in rs if r['benchmark'] == bench]
        if item == 'L':   # selection packs first, test runs last in their own pack
            x = [r for r in x if r['arm'] != 'smart_tuned'] + [r for r in x if r['arm'] == 'smart_tuned']
            sel = [r for r in x if r['arm'] != 'smart_tuned']; test = [r for r in x if r['arm'] == 'smart_tuned']
            out += [sel[i:i + k] for i in range(0, len(sel), k)] + [test[i:i + k] for i in range(0, len(test), k)]
            continue
        out += [x[i:i + k] for i in range(0, len(x), k)]
    return out


def main():
    runs = runs_by_item()
    queues = {'ws1': [], 'ws2': []}
    slots = {'ws1': [0., 0.], 'ws2': [0., 0.]}
    timeline = []
    for tier, order in ((1, ORDER1), (2, ORDER2)):
        for item in order:
            for pack in packs_for(item, runs[item]):
                for r in pack:
                    r['tier'] = tier
                if item in PINNED:
                    ws = 'ws1'
                else:
                    ws = min(slots, key=lambda w: min(slots[w]))
                i = min(range(2), key=lambda j: slots[ws][j])
                start = slots[ws][i]; dur = minutes(pack); slots[ws][i] = start + dur
                queues[ws].append(pack)
                timeline.append((item, ws, start, start + dur, len(pack), dur))
    for ws, q in queues.items():
        (HERE / 'configs' / f'queue_{ws}.json').write_text(json.dumps(q, indent=1))
    print('item  runs  GPU-min  dollars  start   end  (minutes from launch)')
    total = 0
    for item in ORDER1 + ORDER2:
        t = [x for x in timeline if x[0] == item]
        gm = sum(x[5] for x in t); total += gm
        print(f"{item:4} {sum(x[4] for x in t):5} {gm:8.0f} {gm * GPU_PRICE:8.2f} {min(x[2] for x in t):6.0f} {max(x[3] for x in t):6.0f}")
    print(f'total GPU-min {total:.0f}, dollars {total * GPU_PRICE:.2f}; queues:', {w: len(q) for w, q in queues.items()})


if __name__ == '__main__':
    main()
