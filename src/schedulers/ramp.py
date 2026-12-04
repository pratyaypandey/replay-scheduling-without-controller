"""Back-loaded replay ramp: reference implementation (standard library only).

memory_counts(n_old, R, batch) returns, for each of the R updates of a task,
how many of the `batch` examples should come from the replay buffer.
"""
from fractions import Fraction


def _half_up(x: Fraction) -> int:
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def _cumulative_counts(desired):
    """Integer counts whose running total tracks the running total of `desired`."""
    total, previous, out = Fraction(0), 0, []
    for value in desired:
        total += value
        current = _half_up(total)
        out.append(current - previous)
        previous = current
    return out


def ramp_ratios(exposure, R, span=Fraction(3, 5)):
    """Per-update replay ratios: a linear ramp of width `span`, clipped to [0, 1],
    shifted so that its mean over the R updates is exactly `exposure`."""
    exposure, span = Fraction(exposure), Fraction(span)
    assert R > 1 and 0 <= exposure <= 1
    offsets = [span * (Fraction(r, R - 1) - Fraction(1, 2)) for r in range(R)]
    clip = lambda v: min(Fraction(1), max(Fraction(0), v))
    mass = lambda b: sum((clip(b + x) for x in offsets), Fraction(0))
    wanted = exposure * R
    # mass(b) is piecewise linear and non-decreasing in b; its kinks are below.
    kinks = sorted(set([-x for x in offsets] + [1 - x for x in offsets]))
    lo, hi = 0, len(kinks) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mass(kinks[mid]) <= wanted:
            lo = mid
        else:
            hi = mid
    left, right = kinks[lo], kinks[hi]
    ml, mr = mass(left), mass(right)
    b = left if ml == wanted else left + (right - left) * (wanted - ml) / (mr - ml)
    ratios = [clip(b + x) for x in offsets]
    assert sum(ratios) == wanted
    return ratios


def memory_counts(n_old, R, batch, span=Fraction(3, 5), exposure=None):
    """n_old = number of previously learned tasks (>= 1).
    exposure defaults to the task-count value n_old / (n_old + 1)."""
    if exposure is None:
        exposure = Fraction(n_old, n_old + 1)
    counts = _cumulative_counts(batch * x for x in ramp_ratios(exposure, R, span))
    assert all(0 <= c <= batch for c in counts)
    assert sum(counts) == _half_up(Fraction(exposure) * R * batch)
    return counts


def constant_counts(n_old, R, batch, exposure=None):
    """Matched-exposure constant comparator."""
    if exposure is None:
        exposure = Fraction(n_old, n_old + 1)
    target = _half_up(Fraction(exposure) * R * batch)
    return _cumulative_counts([Fraction(target, R)] * R)


if __name__ == "__main__":
    for d in (1, 2, 3, 4):
        c = memory_counts(d, 1200, 200)
        print(d, sum(c), c[0], c[300], c[600], c[900], c[-1])
