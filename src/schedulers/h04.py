"""Momentum-influence replay schedule (the `h04` arm): exact closure of its quantized profiles."""
from fractions import Fraction as F
from functools import lru_cache
import importlib.util
import math
from pathlib import Path

def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent/file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_original = _load('_h04_original_ramp', 'ramp.py')
_lr = _load('_h04_lr_schedules', 'lr_schedules.py')
CAP = F(3, 5)
SHARE = F(1, 5)
D = 10**9


def _weights(R, lr='cosine'):
    a = [math.floor(1e8 * _lr.SCHEDULES[lr](r, R) + 0.5) for r in range(R)]
    w = [0]*R
    nxt = 0
    for r in range(R-1, -1, -1):
        nxt = a[r] + _original._half_up(F(9*nxt, 10))
        w[r] = nxt
    return tuple(w)


def _kappa(w, share, cap):
    target = share*sum(w)
    caps = sorted(cap*x for x in w)
    accumulated = F(0)
    for i, cap in enumerate(caps):
        remaining = len(caps)-i
        k = (target-accumulated)/remaining
        if k <= cap:
            return k
        accumulated += cap
    raise AssertionError('unreachable influence target')


def _close(q, w, share, cap):
    # At -q each term gains slope w; at CAP-q it loses slope w.
    events = {}
    for x, weight in zip(q, w):
        events[-x] = events.get(-x, 0) + weight
        events[cap-x] = events.get(cap-x, 0) - weight
    wanted = share*sum(w)
    mass, slope, previous = F(0), 0, min(events)
    for point in sorted(events):
        next_mass = mass + slope*(point-previous)
        if slope and wanted <= next_mass:
            beta = previous + (wanted-mass)/slope
            break
        mass, previous = next_mass, point
        slope += events[point]
    else:
        raise AssertionError('unreachable closure target')
    return tuple(min(cap, max(F(0), x+beta)) for x in q)


@lru_cache(maxsize=128)
def _profile(R, B, lr='cosine', share=SHARE, cap=CAP):
    w = _weights(R, lr)
    k = _kappa(w, share, cap)
    q = tuple(F(_original._half_up(D*min(cap, k/x)), D) for x in w)
    ratios = _close(q, w, share, cap)
    counts = tuple(_original._cumulative_counts(B*x for x in ratios))
    budget = _original._half_up(B*sum(ratios, F(0)))
    assert sum(F(x)*y for x, y in zip(w, ratios)) == share*sum(w)
    assert sum(counts) == budget
    return ratios, counts, budget


def schedule(n_old, R, B, train_examples, buffer_fraction, lr='cosine', share=SHARE, cap=CAP):
    try:
        fraction = F(str(buffer_fraction))
    except (ValueError, ZeroDivisionError, TypeError):
        raise ValueError('inputs outside derived-schedule domain') from None
    if not (type(n_old) is int and n_old >= 0 and type(R) is int and R > 1
            and type(B) is int and B > 0 and type(train_examples) is int
            and train_examples > 0 and 0 < fraction <= 1):
        raise ValueError('inputs outside derived-schedule domain')
    if n_old == 0:
        ratios, counts, budget = (F(0),)*R, (0,)*R, 0
    else:
        ratios, counts, budget = _profile(R, B, lr, F(share), F(cap))
    return {'counts': list(counts), 'ratios': [str(x) for x in ratios], 'budget': budget,
            'metadata': {'hypothesis': 'H04', 'weighted_mean': '0' if n_old == 0 else f'{F(share)} exactly',
                         'lr_schedule': lr, 'influence_share': str(F(share)), 'cap': str(F(cap)),
                         'unweighted_mean': str(sum(ratios, F(0))/R),
                         'budget': 'half-up of B times sum of final ratios',
                         'constraint': 'quantized cosine/momentum weights; common-shift exact closure',
                         'count_method': 'original cumulative half-up'}}
