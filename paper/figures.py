#!/usr/bin/env python3
"""Redraw Figures 1 and 2 from the data in this repository.

    python3 paper/figures.py [OUT_DIR]      # default: paper/figures/

Figure 1: replay ratio per update, CIFAR-100 (5 tasks), limited memory, base budget: Smart Replay and the
linear ramp, mean of 5 seeds (paper/data/fig1_replay_ratio.tsv.gz; task 1 has no memory and is omitted).
Figure 2: test accuracy after each task in the same setting, from the accuracy matrices A[i][j] recorded
at every task boundary (experiments/ramp-suffices/runs.tsv.gz): (a) mean accuracy over the tasks seen so
far, (b) accuracy on task 1. Mean over seeds with a 95% t band.
"""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'paper' / 'figures'
ARMS = [('ramp', 'Ramp', '#2b6cb0'), ('smart', 'Smart Replay', '#dd6b20'), ('frozen_s0', 'Frozen', '#2f855a'),
        ('fixed0.5', 'Constant 0.5', '#d69e2e')]


def figure1():
    with gzip.open(ROOT / 'paper/data/fig1_replay_ratio.tsv.gz', 'rt') as fh:
        rows = list(csv.DictReader(fh, delimiter='\t'))
    u = np.array([int(r['update']) for r in rows])
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for arm, label, color in (('smart', 'Smart Replay (mean of 5 seeds)', '#c53030'), ('ramp', 'Linear ramp 0.2 to 0.8 (mean of 5 seeds)', '#2b6cb0')):
        for k in rows[0]:
            if k.startswith(arm + '_s'):
                ax.plot(u, [float(r[k]) for r in rows], color=color, lw=.5, alpha=.25)
        ax.plot(u, [float(r[arm + '_mean']) for r in rows], color=color, lw=1.8, label=label)
    for b in (1000, 2000, 3000):
        ax.axvline(b, color='k', ls=':', lw=.8)
    ax.set_ylim(0, 1); ax.set_xlabel('Update (tasks with memory, concatenated; dotted lines mark task boundaries)')
    ax.set_ylabel('Replay ratio (replay examples / 200)')
    ax.set_title('CIFAR-100 (5 tasks): replay ratio per update, limited memory, base budget')
    ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(OUT / 'fig1_replay_ratio.png', dpi=200); plt.close(fig)


def band(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(0)
    h = student_t.ppf(.975, n - 1) * x.std(0, ddof=1) / math.sqrt(n)
    return m, m - h, m + h


def figure2():
    with gzip.open(ROOT / 'experiments/ramp-suffices/runs.tsv.gz', 'rt') as fh:
        rows = [r for r in csv.DictReader(fh, delimiter='\t') if r['cell'] == 'cifar100-t5-lim-th0']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    stats = {}
    for arm, label, color in ARMS:
        mats = [np.array(json.loads(r['accuracy_matrix']), float) for r in rows if r['arm'] == arm]
        seen = [[np.nanmean(A[i, :i + 1]) for i in range(5)] for A in mats]
        first = [[A[i, 0] for i in range(5)] for A in mats]
        stats[arm] = (len(mats), band(seen)[0].round(2).tolist(), band(first)[0].round(2).tolist())
        for ax, data in zip(axes, (seen, first)):
            m, lo, hi = band(data)
            ax.plot(range(1, 6), m, '--o', color=color, label=label, ms=4)
            ax.fill_between(range(1, 6), lo, hi, color=color, alpha=.15)
    axes[0].set_title('(a) Mean accuracy, seen tasks'); axes[1].set_title('(b) Task 1 accuracy')
    for ax in axes:
        ax.set_xlabel('Tasks learned'); ax.set_ylabel('Accuracy (%)'); ax.set_xticks(range(1, 6))
    axes[0].legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(OUT / 'fig2_accuracy_by_task.png', dpi=200); plt.close(fig)
    for arm, (n, seen, first) in stats.items():
        print(f'{arm:10s} n = {n}  seen-task mean {seen}  task 1 {first}')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    figure1(); figure2()
    print('wrote', OUT)
