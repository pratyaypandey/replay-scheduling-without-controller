"""Per-update learning rates within one task: start 0.01, floor 0.0001, r = 0..R-1.

cosine is the harness schedule (src/mlp/f4_base.py lr) term for term.
"""
import math

HI, LO = .01, .0001


def cosine(r, R):
    return LO + .5 * (HI - LO) * (1 + math.cos(math.pi * r / (R - 1)))


def constant(r, R):
    return HI


def step(r, R):
    return HI if r < R // 2 else HI / 10 if r < 3 * R // 4 else HI / 100


def warmup_cosine(r, R):
    warm = R // 10
    if r < warm:
        return LO + (HI - LO) * r / warm
    return LO + .5 * (HI - LO) * (1 + math.cos(math.pi * (r - warm) / (R - 1 - warm)))


def reversed_cosine(r, R):
    return cosine(R - 1 - r, R)


SCHEDULES = {f.__name__: f for f in (cosine, constant, step, warmup_cosine, reversed_cosine)}
