# Q4: how tight is the feedback bound in 4.7 — PASS (17/17 certified settings; 7 uncertified)

Registration: `registrations/section4/Q4.md` (4e329e1), amendment 1 `registrations/section4/Q4-amendment-1.md` (1f4b544) after the first run
failed an assertion before producing any result (log in `failed-run-1/`). Code: `theory/numerics/q4_feedback.py`.
Data: `result.json`. 10^4 paths per setting, seed 1787707567.

## Prediction (quoted)

> gain = E[L_open-loop] - E[L_CE] <= N in every setting. A setting violates the prediction if the lower end of
> the paired 95% interval of the gain is above N. PASS if there are zero violations among the 24 settings.

Amendment 1 counts violations only among settings whose CE re-solves are certified to within 1% of N.

## Outcome

- Violations: **0 of 24**, and 0 of the 17 certified settings. **PASS.**
- The implementation checks all passed:
  - rho = 0 equivalence;
  - k = 1 closed form of N;
  - simulation identity;
  - Monte Carlo open-loop mean vs E(lam*) + T, |z| < 5.

gain/N with 95% interval. N/T was 0.997 (k = 1, beta 0), 0.9999 (k = 1, beta 0.9), 0.967 (k = 5, beta 0) and 0.960 (k = 5, beta 0.9).

| k | rho/b | beta | Reachable (w .5, B = R/2) | Box-binding (w .95, B = .2R) |
|---|---|---|---|---|
| 1 | 1e-3 | 0 | 1.004 [0.975, 1.032] † | 0.000 |
| 1 | 1e-3 | 0.9 | 0.992 [0.965, 1.020] | 0.000 |
| 1 | 1e-2 | 0 | 0.977 [0.950, 1.004] | 0.000 |
| 1 | 1e-2 | 0.9 | 1.004 [0.977, 1.032] | 0.000 |
| 1 | 1e-1 | 0 | 0.948 [0.921, 0.974] | 0.000 |
| 1 | 1e-1 | 0.9 | 0.997 [0.970, 1.025] | 0.007 [0.005, 0.009] |
| 5 | 1e-3 | 0 | 0.716 [0.704, 0.728] † | 0.001 [0.000, 0.001] |
| 5 | 1e-3 | 0.9 | 0.761 [0.749, 0.773] † | 0.024 [0.020, 0.027] |
| 5 | 1e-2 | 0 | 0.512 [0.500, 0.523] † | 0.004 [0.003, 0.005] |
| 5 | 1e-2 | 0.9 | 0.525 [0.513, 0.537] † | 0.027 [0.024, 0.031] |
| 5 | 1e-1 | 0 | 0.406 [0.396, 0.416] | 0.005 [0.003, 0.006] |
| 5 | 1e-1 | 0.9 | 0.452 [0.440, 0.463] † | 0.028 [0.025, 0.032] † |

† = uncertified: the worst CE re-solve's certificate exceeded 1% of N. The certificate/N values:

| Setting | Certificate/N |
|---|---|
| k = 1, 1e-3, beta 0, reachable | 0.023 |
| k = 5, 1e-3, beta 0, reachable | 0.089 |
| k = 5, 1e-3, beta 0.9, reachable | 0.076 |
| k = 5, 1e-2, beta 0, reachable | 0.020 |
| k = 5, 1e-2, beta 0.9, reachable | 0.156 |
| k = 5, 1e-1, beta 0.9, reachable | 0.419 |
| k = 5, 1e-1, beta 0.9, box-binding | 0.103 |

**Correction to the amendment's diagnosis.** The amendment attributed uncertified settings to a
double-precision floor at rho/b = 1e-3. The last two rows above are at rho/b = 1e-1, where N is large, so
some re-solves there are genuinely not optimal to 1% of N. In every uncertified setting the CE gain may be
underestimated, by at most the certificate per re-solve. Those passes are weak evidence.

## Reading

- **Reachable, one direction (k = 1):** the bound is tight. gain/N is 0.95–1.00, so a causal controller
  attains essentially all of N, as the box-free analysis predicts.
- **Reachable, five directions (k = 5):** the controller attains 0.4–0.76 of N, and less as noise grows,
  because more steps hit the box (bound-hit 0.09–0.41).
- **Box-binding:** gain/N is 0 to 0.03, so the bound is loose by a factor of 30 or more when the budget
  constraint binds. This is the regime the replay schedules are in (heavy late replay at the box).
- Across every setting, feedback gains at most N and usually much less. N scales as rho/b
  (it is 1/b times the noise level).

## Label for REPORT.md

Theorem 4.7 (gain <= N) holds as stated in every certified setting. The bound is tight for one
unconstrained direction and loose by 30x or more when the box binds.
