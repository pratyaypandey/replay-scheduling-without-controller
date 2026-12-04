# Q1: momentum and floor peak law — FAIL as registered

Registration: `registrations/section4/Q1.md`, commit b5e8ad3. Code: `theory/numerics/q1_peak.py`, `theory/numerics/kernel.py`.
Data: `theory/numerics/results/Q1/result.json` and `theory/numerics/results/Q1/grid.tsv.gz` (one row per grid setting).

## Prediction (quoted)

> |u_argmax - u*| <= 1/20 (half a window of 10) for every stable setting with kappa_eff >= 1.
> PASS if there are zero violations among judged settings (stable, kappa_eff >= 1) in both the grid
> and the random search. Otherwise FAIL.

## Implementation checks (asserted, passed)

| Check | Max relative error |
|---|---|
| Exact kernel vs Theorem 4.2(d), beta = 0 | 0.0 |
| Exact kernel vs brute-force simulation of (1) | 1.5e-12 |

At eps = 0, u* reproduces the paper's values for kappa = 10, 30, 100, 300, 1000:
0.570, 0.700, 0.799, 0.861, 0.907.

## Outcome

| | Settings | Skipped (unstable) | Judged | Violations | Pass rate | Max error |
|---|---|---|---|---|---|---|
| Grid | 4000 | 255 | 2945 | 770 | 73.9% | 0.859 |
| Random search | 100000 | 8459 | 71572 | 3224 | 95.5% | 0.675 |

**Worst case, grid:** beta = 0.99, eps = 0.01, R = 100, kappa_eff = 1e4.
- u_argmax = 0.141, u* = 1 (the equation has no root).
- Underdamped at t = 0, with 21 sign changes of G.

**Worst case, random search:** beta = 0.9895, eps = 0, R = 102, kappa_eff = 315.
- u_argmax = 0.188, u* = 0.863.
- Underdamped, with 3 sign changes.

**Violation rate by beta and R (grid, judged settings):**

| beta \ R | 100 | 500 | 1000 | 5000 |
|---|---|---|---|---|
| 0 | 0.01 | 0.01 | 0.01 | 0.01 |
| 0.5 | 0.00 | 0.01 | 0.01 | 0.01 |
| 0.9 | 0.94 | 0.02 | 0.00 | 0.01 |
| 0.95 | 0.96 | 0.06 | 0.02 | 0.01 |
| 0.99 | 1.00 | 0.96 | 0.90 | 0.02 |

Of the 770 grid violations:
- 716 are underdamped at t = 0;
- 554 have a kernel with at least one sign change;
- 124 have no root of the u* equation.

**Verdict: FAIL.** There are 770 grid and 3224 random violations against a rule that allows none.

## Two failure modes (descriptive; found after the run)

**1. Momentum time scale.** The law fails when beta/(1-beta) steps is a non-negligible share of R.
The kernel then oscillates and its argmax lands early.
- Restricted to settings with beta/(1-beta) <= 0.01 R (1530 judged grid settings), there are
  9 violations. None of them involves momentum.
- Subtracting the lag of beta/(1-beta) steps reported on the theory branch (D2(e)) lowers the violation share:

  | beta | Violation share after the lag correction |
  |---|---|
  | 0.9 | 0.018 |
  | 0.95 | 0.12 |
  | 0.99 | 0.39 |

  So the lag explains part of the effect, not all of it.

**2. Floor endpoint.** With eps = 0.1 and kappa_eff near 27 (all R, any beta), the smallest root
gives u* = 0.83, but the kernel's global maximum is at the end of the task (u = 1).
- For eps > 0 the left side of the equation rises and then falls.
- The smallest root is therefore a local maximum. When kappa_eff/pi is close to the left side's
  maximum, there is a second root (a local minimum), and K rises again to the end.
- The restated law needs "or the endpoint, whichever is larger".
- This is the only violation in the low-momentum region (9 settings, error 0.15–0.17).

## Label for REPORT.md

Conjecture verified with a hypothesis added, over the ranges:
- beta/(1-beta) <= 0.01 R, with kappa_eff in [1, 1e4], eps in [0, 1e-1] and R in [100, 5000];
- excluding the eps = 0.1, kappa_eff ≈ 27 endpoint band.

The conjecture fails as stated: counterexample beta = 0.99, eps = 0.01, R = 100, kappa_eff = 1e4.
The region and the endpoint caveat were found after the run, so they are descriptive and not a
registered result.
