"""Shared statistical analysis utilities shared by the experiment analyzers.

Unified sign convention throughout:
  Candidate minus Control (Static / Frozen / Late minus Live / Constant / Reversed).
  Positive = static/frozen/late schedule is ahead.
"""
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t


def load_results_dir(out_dir):
    """Load all PASS result.json files from out_dir/<run_id>/result.json."""
    out = {}
    for p in sorted(Path(out_dir).glob('*/result.json')):
        try:
            r = json.loads(p.read_text())
            if r.get('status') == 'PASS':
                out[r['config']['run_id']] = r
        except Exception:
            pass
    return out


def paired_contrast(a_by_seed, b_by_seed, metric='stage_average_accuracy', margin=-1.0):
    """Paired a - b over shared seeds.
    Returns dict with n, mean_a, mean_b, diff, lo, hi, sd, p_two, p_ni (H0: diff <= margin).
    """
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    n = len(seeds)
    if n < 2:
        return dict(n=n, diff=float('nan'), lo=float('nan'), hi=float('nan'), p_two=1.0, p_ni=1.0)
    va = np.array([float(a_by_seed[s][metric]) for s in seeds], dtype=np.float64)
    vb = np.array([float(b_by_seed[s][metric]) for s in seeds], dtype=np.float64)
    d = va - vb
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = float(student_t.ppf(0.975, n - 1))
    h = tcrit * se
    if se > 0:
        t_two = m / se
        p_two = float(2.0 * (1.0 - student_t.cdf(abs(t_two), n - 1)))
        t_ni = (m - margin) / se
        p_ni = float(1.0 - student_t.cdf(t_ni, n - 1))
    else:
        p_two = 0.0 if m != 0 else 1.0
        p_ni = 0.0 if m > margin else 1.0
    return dict(
        n=n, seeds=seeds, mean_a=float(va.mean()), mean_b=float(vb.mean()),
        diff=m, lo=m - h, hi=m + h, sd=sd, se=se,
        p_two=p_two, p_ni=p_ni,
        ni_1pp=(m - h) > -1.0,
        ni_05pp=(m - h) > -0.5,
        equiv_1pp=((m - h) > -1.0 and (m + h) < 1.0),
        excl_zero=((m - h) > 0.0 or (m + h) < 0.0),
    )


def holm_bonferroni(pvals):
    """Holm-Bonferroni step-down adjusted p-values for a list of raw p-values."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def mean_replay_ratio(res):
    B = res['config'].get('batch', 200)
    tot = sum(tr['replay_total'] for tr in res['trace'] if tr['pool'] > 0)
    upd = sum(tr['steps_run'] for tr in res['trace'] if tr['pool'] > 0)
    return tot / max(1, upd * B)


def last_forgetting(res):
    A = np.array(res['accuracy_matrix'], dtype=np.float64)
    T = A.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([A[i, i] - A[T - 1, i] for i in range(T - 1)]))


def mean_diag_acc(res):
    A = np.array(res['accuracy_matrix'], dtype=np.float64)
    return float(np.mean(np.diag(A)))


def fmt_ci(c):
    if c['n'] < 2:
        return f"n={c['n']}"
    return f"{c['diff']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}]"
