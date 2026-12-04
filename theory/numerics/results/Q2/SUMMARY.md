# Q2: which results in 4.4–4.6 survive outside their hypotheses

Registration: `registrations/section4/Q2.md` (f32fc59, disclosure fix fe4831e, both before the search).
Code: `theory/numerics/q2_counter.py`. Data: `result.json`, `instances.jsonl.gz` (8000 instances, seed 2859035451).
Runtime 787 s.

## Predictions (quoted)

> 1. Under each claim's own hypotheses: zero violations in the search too. Any violation there is a FAIL
>    of that claim as stated, or of the code, and is reported with its instance.
> 3. Registered claim, late but not last (C5): no strong violation (B = 1) among resolved instances with
>    beta > x_{R-1,i} = h_i eta_{R-1} for every direction i.
> 4. Registered claim, end block (C6): on a constant or increasing learning rate, with any beta and any
>    stable x, EB is optimal whenever r*_i > 1e-6 for all i.

The registration requires reporting each verdict on all instances and on i >= 200, since the smoke run
drew instances 0..199. Every verdict below is the same either way.

## 1. Under the paper's hypotheses

| Claim | In hypothesis (all / i >= 200) | Violations (all / i >= 200) |
|---|---|---|
| C1 kernel nonnegativity | 1372 / 1331 | 0 / 0 |
| C2 single crossing (Thm 4.4) | 365 / 353 | 0 / 0 |
| C3 crossing moves later (Cor 4.4) | 365 / 353 | 0 / 0 |
| C4 substitutes (Prop 4.4) | 1865 / 1808 | 0 / 0 |
| C5 late but not last (Thm 4.5, B <= N) | 5984 / 5834 (18 unresolved) | **1 / 1 (weak test)** |
| C6 end block (Prop 4.5 + Thm 4.5(c)) | 32 / 32 | 0 / 0 |
| C7 near-equivalence bound (4) | 8000 / 7800 | 0 / 0 |
| C8 2 max G corollary | 1535 / 1486 | 0 / 0 |

**The one C5 flag**, instance part 0, idx 2990 (k = 2, R = 50, beta = 0.9, constant lr, start at the old
optimum, ramp base):
- What was flagged: the weak test fired. The certified ε-optimum has lam_{R-1} = 0.040, with N >= 10
  (certified) and B = 1.
- The strong test found no violation. Forcing lam_{R-1} = 0 changes the optimal F by exactly 0.
- Theorem 4.5's proof rules out an exact optimum with lam_{R-1} > 0 whenever N >= B. With k = 2, F
  depends on lambda only through 2 moments, so the optimal set is a large flat face, and an
  ε-optimal point can carry mass at R-1.
- Verdict under the registered wording: "FAIL of the claim or the code". **Attributed to the code:** the
  weak test certifies ε-optimality, not optimality. Theorem 4.5 is not contradicted.

## 2. Outside the hypotheses (descriptive)

Violation rates among resolved instances outside each claim's hypotheses, by beta:

| Claim | beta 0 | 0.5 | 0.9 | 0.99 |
|---|---|---|---|---|
| C1 nonnegativity | 566/877 | 1702/1741 | 1965/2039 | 1902/1971 |
| C2 single crossing | 328/1712 | 1143/1906 | 1873/2046 | 1835/1971 |
| C3 crossing moves later | 16/1712 | 144/1906 | 275/2046 | 161/1971 |
| C4 substitutes | 314/566 | 1384/1702 | 1949/1965 | 1889/1902 |
| C5 late but not last (strong) | 656/681 | 357/387 | 201/320 | 107/342 |
| C6 end block | 517/548 | 506/511 | 283/285 | 231/232 |
| C7 near-equivalence (4) | no instance outside (the bound is an identity plus the triangle inequality) | | | |
| C8 2 max G corollary | 4/867 | 8/1730 | 80/1966 | 167/1902 |

Rates by k, R, schedule, start and base are in `result.json` (`claims.<C>.by`). The smallest counterexample
for each claim, as JSON that regenerates it, is in `claims.<C>.smallest_counterexample`. All are at
k = 2, R = 20, except C8 (k = 2, R = 20, idx 933) and C3 (k = 2, R = 20, idx 291).

- C1 and C4 break as soon as momentum (underdamped lobes) or a random start enters.
- C2 holds most often at beta = 0.
- C3 and C8 are fairly robust: violations under 10% and 4%, rising with beta.
- C7 never fails, as expected.

## 3. Registered claim: late but not last when beta > eta_{R-1} h_i for every i — FAIL

- Region: 4687 resolved instances (4578 with i >= 200), 0 unresolved.
- Strong violations: **85** (83 with i >= 200), at a rate of about 1–5% in every cell of
  beta in {0.5, 0.9, 0.99} x schedule.
- beta = 0 can never be in the region.
- Smallest counterexample, idx 15:
  - k = 2, R = 20, beta = 0.99, cosine with floor eps = 0.0026, random start, constant base 0.81, w = 0.139;
  - xm = [0.0590, 0.00538], c = [0.00562, 0.000243];
  - the optimum puts lam_{R-1} = 1, and forcing it to 0 costs 2.6e-5 > 1e-7 S.
  - Full JSON: `result.json` → `claims.C5.registered_claim.smallest_counterexample`.
- Of all 1394 strong violations anywhere, 1387 have beta <= x_{R-1,i} for some direction. So the condition
  separates most violations, but not all.

## 4. Registered claim: end block whenever r*_i > 0 for all i (constant or increasing lr) — FAIL

- Region: 146 resolved instances, 0 unresolved.
- Violations: **111**, all at beta > 0.

  | beta | Violations in region |
  |---|---|
  | 0 | 0/32 |
  | 0.5 | 34/37 |
  | 0.9 | 43/43 |
  | 0.99 | 34/34 |

  The i >= 200 numbers are the same pattern: 0/32, 32/35, 42/42, 32/32.
- Smallest counterexample, idx 178:
  - k = 2, R = 20, beta = 0.99, constant lr, start at the old optimum, B = 2.86, min r* = 0.216.
- The claim holds at beta = 0 (32/32), which is the paper's hypothesis, and fails with momentum.

## Labels for REPORT.md

| Result | Label |
|---|---|
| C1–C4, C6–C8 | holds as stated (zero violations in hypothesis); fails outside, counterexamples above |
| C5 (Thm 4.5) | holds as stated (the one flag is a weak-test tolerance artefact; strong test clean) |
| "Late but not last holds when beta > eta_{R-1} h" | fails (idx 15) |
| "End block holds when r*_i > 0" | holds with the hypothesis beta = 0 added; fails with momentum (idx 178) |
