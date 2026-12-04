"""Frozen parameter-free replay policies. Pure Python; no model or data access."""
from fractions import Fraction
from functools import lru_cache
import math

FAMILIES = ('i', 'ii', 'iii')

def half_up(x):
    x = Fraction(x)
    assert x >= 0
    return (2*x.numerator+x.denominator)//(2*x.denominator)

def target_old(d, R=1200, batch=200):
    assert isinstance(d, int) and 1 <= d <= 9
    return half_up(Fraction(d, d+1)*R*batch)

def cumulative_counts(desired):
    cumulative = Fraction(0); previous = 0; result = []
    for value in desired:
        cumulative += value
        current = half_up(cumulative)
        result.append(current-previous); previous = current
    return result

def constant_counts(d, R=1200, batch=200):
    target = target_old(d, R, batch)
    return cumulative_counts([Fraction(target, R)]*R)

@lru_cache(maxsize=None)
def ramp_profile(d, R=1200, batch=200):
    """Solve the clipped mean exactly using rational piecewise-linear inversion."""
    assert R > 1
    exposure = Fraction(d, d+1); alpha = Fraction(3, 5)
    offsets = [alpha*(Fraction(r, R-1)-Fraction(1, 2)) for r in range(R)]
    points = sorted(set([-x for x in offsets]+[1-x for x in offsets]))
    wanted = exposure*R
    clip = lambda value: min(Fraction(1), max(Fraction(0), value))
    mass = lambda b: sum((clip(b+x) for x in offsets), Fraction(0))
    lo, hi = 0, len(points)-1
    while hi-lo > 1:
        middle = (lo+hi)//2
        if mass(points[middle]) <= wanted: lo = middle
        else: hi = middle
    left, right = points[lo], points[hi]
    ml, mr = mass(left), mass(right)
    intercept = left if ml == wanted else left+(right-left)*(wanted-ml)/(mr-ml)
    ratios = tuple(clip(intercept+x) for x in offsets)
    assert sum(ratios) == wanted
    counts = tuple(cumulative_counts(batch*x for x in ratios))
    assert sum(counts) == target_old(d, R, batch) and all(0 <= n <= batch for n in counts)
    return intercept, ratios, counts

def ramp_counts(d, R=1200, batch=200):
    return list(ramp_profile(d, R, batch)[2])

class ExposurePolicy:
    """Call step exactly once per pre-update state. Observe only while requested."""
    def __init__(self, family, d, R=1200, batch=200):
        assert family in FAMILIES+('task_count',)
        self.family, self.d, self.R, self.batch = family, d, R, batch
        self.target = target_old(d, R, batch)
        self.latest_switch = (R*batch-self.target)//batch
        self.r = 0; self.used = 0; self.previous = None
        self.switch = None; self.observations = []; self.counts = []
        self.remaining = None; self.intercept = None
        if family == 'i':
            self.intercept, self.ratios, self.static = ramp_profile(d, R, batch)
        elif family == 'task_count':
            self.static = constant_counts(d, R, batch)
            self.ratios = [Fraction(self.target, R*batch)]*R
        else: self.static = None

    @property
    def needs_observation(self):
        return self.family in ('ii', 'iii') and self.switch is None and self.r < self.R

    def step(self, r, new_ce=None, old_ces=None):
        assert r == self.r and 0 <= r < self.R
        observation = None
        if self.needs_observation:
            assert old_ces is not None and len(old_ces) == self.d
            assert all(math.isfinite(x) for x in [new_ce, *old_ces])
            old = math.fsum(old_ces)/self.d
            new_drop = self.previous[0]-new_ce if self.previous else None
            old_increase = old-self.previous[1] if self.previous else None
            natural = new_ce <= old if self.family == 'ii' else r >= 1 and new_drop < old_increase
            at_limit = r >= self.latest_switch
            observation = {'r':r, 'new_ce':new_ce, 'old_ces':list(old_ces), 'old_equal_weight_mean_ce':old,
                'new_ce_improvement':new_drop, 'old_ce_increase':old_increase,
                'natural_trigger':bool(natural), 'at_latest_feasible_step':at_limit,
                'budget_slack_presentations':(self.R-r)*self.batch-self.target,
                'next_step_without_replay_infeasible':(self.R-r-1)*self.batch < self.target}
            self.observations.append(observation)
            if natural or at_limit:
                self.switch = dict(observation, reason='natural' if natural else 'forced_budget',
                    forced=not natural, remaining_old=self.target, remaining_updates=self.R-r,
                    remaining_ratio_exact=str(Fraction(self.target, (self.R-r)*self.batch)))
                self.remaining = cumulative_counts([Fraction(self.target, self.R-r)]*(self.R-r))
                assert max(self.remaining) <= self.batch and sum(self.remaining) == self.target
            self.previous = (new_ce, old)
        else:
            assert new_ce is None and old_ces is None, 'No uncharged observations after switch'
        if self.static is not None:
            count = self.static[r]; ratio = self.ratios[r]
        elif self.switch is None:
            count = 0; ratio = Fraction(0)
        else:
            count = self.remaining[r-self.switch['r']]
            ratio = Fraction(self.target, (self.R-self.switch['r'])*self.batch)
        self.used += count; self.counts.append(count); self.r += 1
        assert 0 <= count <= self.batch and self.used <= self.target
        assert self.used+(self.R-self.r)*self.batch >= self.target
        if self.r == self.R: assert self.used == self.target
        return count, {'r':r, 'ratio_requested':float(ratio), 'ratio_requested_exact':str(ratio),
            'old_used':self.used, 'old_remaining':self.target-self.used, 'observation':observation,
            'switched':self.switch is not None, 'switch_now':bool(self.switch and self.switch['r'] == r)}

    def state(self):
        return {'family':self.family, 'domain':self.d, 'R':self.R, 'batch':self.batch,
            'requested_exposure_exact':str(Fraction(self.d, self.d+1)), 'target_old':self.target,
            'latest_feasible_switch':self.latest_switch, 'r':self.r, 'old_used':self.used,
            'budget_violation':self.used-self.target if self.r == self.R else None,
            'intercept_exact':str(self.intercept) if self.intercept is not None else None,
            'alpha_exact':'3/5' if self.family == 'i' else None,
            'switch':self.switch, 'observations':self.observations, 'counts':self.counts,
            'fitted_parameters':{}, 'threshold_tuning':False}
