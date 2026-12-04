# H: curvature and the shared-Hessian assumption — descriptive

Registration: `registrations/section4/H.md` (b9f73a9). Code: `src/scale/hessian.py`, `experiments/section4/c_predict.py`. Data: `experiments/section4/H/hessian/*.json`
(eigenvalues, overlaps, residuals; eigenvectors stay local or on the Modal volume). Checkpoint runs:
- CIFAR-100: Modal A100, 3 PASS;
- Rot-5: local, `experiments/section4/H/runs/`, 3 PASS.

Every top eigenpair has relative residual <= 4e-7.

## Per run and boundary

h is the top-20 eigenvalues of L_mix (0.3 old + 0.7 new) plus wd 5e-4. The boundaries are t0 (1→2) and t2 (3→4).
"Stable at eta_0" means eta_0 h < 2(1 + beta) = 3.8.

| Run, boundary | Overlap old/new | Median h_new/h_old | Top h_mix | 20th h_mix | kappa_eff range | eta_0 h range | Stable at eta_0 | Underdamped at t=0 | beta > eta_{R-1} h |
|---|---|---|---|---|---|---|---|---|---|
| cifar100-s1474464330-t0_r1000 | 0.520 | 3.35 | 642.1 | 89.4 | 89376–642133 | 8.94–64.21 | 0/20 | 0/20 | 20/20 |
| cifar100-s1474464330-t2_r1000 | 0.819 | 1.65 | 427.6 | 64.0 | 64037–427571 | 6.40–42.76 | 0/20 | 0/20 | 20/20 |
| cifar100-s2942184268-t0_r1000 | 0.514 | 3.08 | 362.1 | 83.3 | 83324–362081 | 8.33–36.21 | 0/20 | 0/20 | 20/20 |
| cifar100-s2942184268-t2_r1000 | 0.788 | 1.75 | 401.2 | 58.8 | 58820–401168 | 5.88–40.12 | 0/20 | 0/20 | 20/20 |
| cifar100-s3138557988-t0_r1000 | 0.515 | 3.09 | 502.4 | 78.9 | 78939–502399 | 7.89–50.24 | 0/20 | 0/20 | 20/20 |
| cifar100-s3138557988-t2_r1000 | 0.799 | 1.76 | 466.6 | 66.2 | 66212–466595 | 6.62–46.66 | 0/20 | 0/20 | 20/20 |
| rot5-s3419696150-t0_r1200 | 0.557 | 3.69 | 35.3 | 2.5 | 295–4232 | 0.02–0.35 | 20/20 | 20/20 | 20/20 |
| rot5-s3419696150-t2_r1200 | 0.393 | 2.05 | 44.7 | 4.0 | 486–5359 | 0.04–0.45 | 20/20 | 20/20 | 20/20 |
| rot5-s3523642741-t0_r1200 | 0.542 | 3.39 | 34.0 | 2.3 | 281–4079 | 0.02–0.34 | 20/20 | 20/20 | 20/20 |
| rot5-s3523642741-t2_r1200 | 0.384 | 2.15 | 44.2 | 4.2 | 501–5299 | 0.04–0.44 | 20/20 | 20/20 | 20/20 |
| rot5-s4037137433-t0_r1200 | 0.550 | 3.57 | 34.3 | 2.3 | 270–4121 | 0.02–0.34 | 20/20 | 20/20 | 20/20 |
| rot5-s4037137433-t2_r1200 | 0.399 | 1.91 | 42.9 | 4.1 | 498–5151 | 0.04–0.43 | 20/20 | 20/20 | 20/20 |

## Findings

1. **The shared-Hessian assumption holds only partly.**
   - The old/new top-20 subspace overlap is 0.51–0.52 (CIFAR-100) and 0.54–0.56 (Rot-5) at boundary 1→2.
   - At 3→4 it is 0.79–0.82 (CIFAR-100) and 0.38–0.40 (Rot-5).
   - New-task curvature exceeds old-task curvature by a median factor of 1.7–3.7 in matched rank.
2. **Rot-5 fits the model's assumptions.** Every direction is stable at the peak lr and underdamped at t = 0.
   kappa_eff ranges over 270–5400, much larger than the kappa ≈ 50–150 calibrated from response curves.
3. **CIFAR-100 violates the model's stability condition everywhere.**
   - All 120 measured directions have eta_0 h = 5.9–64 at the next task's peak lr, against the
     heavy-ball limit of 3.8.
   - These directions are sharp at the end of a task, where the lr is 1e-4. Edge-of-stability dynamics
     presumably flatten them early in the next task. The linear model has no mechanism for that.
4. **beta > eta_{R-1} h holds in every direction in both settings**, because eta_{R-1} = 1e-4.

## Uncalibrated C prediction (registered in registrations/section4/C.md)

`experiments/section4/c_predict.py` combines the exact kernels at the measured curvatures with weight h_i, over all
120 CIFAR-100 directions. The kernel is computed in log scale, because the unstable phase overflows
float64. Result (`experiments/section4/C/prediction_from_H.json`):
- windows 1–9 negative, with magnitudes 10^4 to 10^1209;
- window 10 positive;
- predicted peak: window 10.

The magnitudes have no physical meaning. Only the signs and the peak location are used as the prediction.
