#!/usr/bin/env python3
"""Smart-vs-ramp replay-ratio trajectories, one PNG per benchmark.

  python3 experiments/ramp-suffices/plot.py [SUMMARIES_DIR]    # default: experiments/ramp-suffices/summaries

Writes trajectory_<benchmark>.png next to this script (next to SUMMARIES_DIR when a dir is given).
Cell: the base limited cell of each benchmark. Ratio = per-update replay count / 200, concatenated over
tasks 1..T-1 (task 0 has no memory, so it has no replay). Light lines are seeds, bold is the seed mean.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
BATCH = 200
CELLS = {'cifar100': 'cifar100-t5-lim-th0', 'tiny': 'tiny-t10-lim-th0', 'rmnist': 'rmnist-t5-lim-th0'}
TITLES = {'cifar100': 'CIFAR-100 (5 tasks)', 'tiny': 'Tiny-ImageNet (10 tasks)', 'rmnist': 'Rotated-MNIST (5 tasks)'}
COLOR = {'smart': '#c0392b', 'ramp': '#1f5fa8'}
LABEL = {'smart': 'Smart Replay', 'ramp': 'Linear ramp 0.2 to 0.8'}


def load(d, cell, arm):
    runs = []
    for p in sorted(Path(d).glob(f'{cell}-{arm}-s*.json')):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        if r.get('status') == 'PASS' and r['config']['cell'] == cell and r['config']['arm'] == arm:
            runs.append(r)
    return runs


def series(run):
    """Concatenated ratio per update over tasks with memory, plus the boundary x positions."""
    ys, bounds = [], []
    for t in run['trace']:
        if not t['pool']:
            continue
        bounds.append(len(ys))
        ys += [n / BATCH for n in t['replay']]
    return ys, bounds


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'summaries'
    out = HERE if len(sys.argv) <= 1 else d.parent
    for bench, cell in CELLS.items():
        fig, ax = plt.subplots(figsize=(9, 4))
        bounds, drawn = [], []
        for arm in ('smart', 'ramp'):
            runs = load(d, cell, arm)
            ss = [series(r) for r in runs]
            if not ss:
                continue
            n = min(len(y) for y, _ in ss)
            for y, b in ss:
                ax.plot(range(n), y[:n], color=COLOR[arm], alpha=.25, lw=.8)
            mean = [sum(y[i] for y, _ in ss) / len(ss) for i in range(n)]
            ax.plot(range(n), mean, color=COLOR[arm], lw=2, label=f'{LABEL[arm]} (mean of {len(ss)} seed{"s" * (len(ss) != 1)})')
            bounds = ss[0][1]
            drawn.append(arm)
        if not drawn:
            plt.close(fig)
            print(f'{bench}: no runs in {cell}, skipped')
            continue
        for x in bounds[1:]:
            ax.axvline(x, color='gray', ls=':', lw=1)
        ax.set_xlabel('Update (tasks with memory, concatenated; dotted lines mark task boundaries)')
        ax.set_ylabel('Replay ratio (replay examples / 200)')
        ax.set_ylim(0, 1)
        ax.set_title(f'{TITLES[bench]}: replay ratio per update, limited memory, base budget')
        ax.legend(loc='best', frameon=False)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        f = out / f'trajectory_{bench}.png'
        fig.savefig(f, dpi=150)
        plt.close(fig)
        print('wrote', f)


if __name__ == '__main__':
    main()
