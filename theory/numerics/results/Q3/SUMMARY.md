# Q3: recomputed constants — partial match

Registration: `registrations/section4/Q3.md` (4e329e1). Code: `theory/numerics/q3_constants.py`. Data: `result.json`.

## What the constants mean (stated, as the spec asks)

- **Threshold:** eta_0 h_c = max_s (eta_0/eta_{s+1} - eta_0/eta_s) (Prop 4.5, beta = 0). It is the smallest
  eta_0 h for which every step satisfies G(s+1) >= G(s).
- **No-replay loss:** E(0) = 1/2 (y_R(0) - w)^2 = F(0) - 1/2 w(1 - w), the excess loss at lam = 0.
- **Gap:** (E(ramp 0.2→0.8) - E*) / E(0), with E* exact by knapsack, at B = R/2, for one direction with
  c = 1, y0 = 1, u0 = 0.
- **kappa:** kappa_eff = h eta_0 R / (1 - beta).

## Threshold (paper: 0.845)

| Setting | R | Cosine to the repo floor | Cosine to zero |
|---|---|---|---|
| Rot-5 (eta_0 0.01, eps 0.01) | 1200 | **0.8452 — matches** | infinite (eta_{R-1} = 0) |
| CIFAR-100 repo (eta_0 0.1, eps 1e-3) | 1000 | **32.26 — does not match** | infinite |
| Theory branch's CIFAR | 500 | 64.35 | infinite |

- The paper's "at our settings" is the Rot-5 MLP setting.
- At the CIFAR-100 floor the threshold is above the stability limit of 2. So under cosine decay no stable
  beta = 0 direction has a non-decreasing kernel in that setting.
- With beta = 0.9, no stable eta_0 h gives a non-decreasing kernel in any setting.

## Ramp gap at kappa = 1000, w = 1/2 (paper: 23–28% of the no-replay loss)

A constant schedule is optimal here (E* = 0).

| Setting | beta 0.9 | beta 0 |
|---|---|---|
| Rot-5, R = 1200 | 27.7% | 28.0% |
| CIFAR-100, R = 1000 | 23.8% | 24.2% |
| CIFAR-100, R = 500 | 23.5% | 24.2% |

**Matches** (all within [23%, 28%]).

## Maximum ramp gap over the stated regime (paper: 3.5–4%)

| Setting, beta 0.9 | Literal regime | Theory branch's kappa grid [50, 1000] |
|---|---|---|
| Rot-5, R = 1200 | **3.51%** | 3.45% |
| CIFAR-100, R = 1000 | **3.51%** | 3.93% |
| CIFAR-100, R = 500 | **3.48%** | 4.02% |

The literal regime is kernel centroid in [0.75, 0.94] and w in [2/3, 4/5], swept on a fine grid.

- The literal statement gives about 3.5% in every setting. That matches the lower end of the paper's range.
- The 4.0% upper end comes from kappa = 50, w = 0.8, where the CIFAR kernel centroid is 0.736. That is
  **outside** the stated [0.75, 0.94]: the kappa range was taken from MNIST and reused for CIFAR.
- The paper's statement should read "at most 3.5%" for the stated centroid range.

## Verdict

| Constant | Result |
|---|---|
| 0.845 | matches, but only for the Rot-5 MLP setting; at the repo's CIFAR-100 setting the value is 32.3 |
| 23–28% | matches |
| 3.5–4% | matches as 3.5%; the 4% end is outside the stated regime |
